import os
import sqlite3
import threading
import time
from datetime import datetime
from urllib.parse import urlparse

from flask import Flask, render_template, jsonify, request
import pandas as pd

# ------------------ Config ------------------
DB_NAME = os.environ.get("PT_DB", "productivity_tracker.db")
ZS_MODEL = os.environ.get("PT_ZS_MODEL", "typeform/distilbert-base-uncased-mnli")
BATCH_SIZE = int(os.environ.get("PT_BERT_BATCH", "64"))   # classify up to N rows per cycle
CYCLE_SECS = int(os.environ.get("PT_BERT_CYCLE", "30"))   # run every N seconds

app = Flask(__name__, template_folder="templates")

# Global holder for the HF pipeline; lazily created
_classifier = None
_classifier_lock = threading.Lock()


# ------------------ DB Helpers ------------------
def _connect(db_path='productivity_tracker.db'):
    # short-lived connections are safest with threads
    return sqlite3.connect('productivity_tracker.db')


def _ensure_columns():
    """Make sure the minimal columns exist; add if missing so nothing crashes."""
    if not os.path.exists('productivity_tracker.db'):
        return
    conn = _connect()
    cur = conn.cursor()
    try:
        cur.execute("PRAGMA table_info(browsing_history)")
        cols = {row[1] for row in cur.fetchall()}
        to_add = []
        if "timestamp" not in cols:
            to_add.append("ALTER TABLE browsing_history ADD COLUMN timestamp TEXT")
        if "url" not in cols:
            to_add.append("ALTER TABLE browsing_history ADD COLUMN url TEXT")
        if "title" not in cols:
            to_add.append("ALTER TABLE browsing_history ADD COLUMN title TEXT")
        if "domain" not in cols:
            to_add.append("ALTER TABLE browsing_history ADD COLUMN domain TEXT")
        if "category" not in cols:
            to_add.append("ALTER TABLE browsing_history ADD COLUMN category TEXT")
        if "category_source" not in cols:
            to_add.append("ALTER TABLE browsing_history ADD COLUMN category_source TEXT")
        if "duration" not in cols:
            to_add.append("ALTER TABLE browsing_history ADD COLUMN duration REAL")
        for stmt in to_add:
            try:
                cur.execute(stmt)
            except Exception:
                pass
        conn.commit()
    finally:
        conn.close()


def _extract_domain(u: str) -> str:
    try:
        netloc = urlparse(u).netloc
        return netloc.lower()
    except Exception:
        return ""


def _load_df() -> pd.DataFrame:
    """Load and normalize DataFrame from DB."""
    if not os.path.exists('productivity_tracker.db'):
        return pd.DataFrame(columns=["timestamp","url","title","domain","category","duration","category_source"])

    conn = _connect()
    try:
        df = pd.read_sql_query("SELECT * FROM browsing_history", conn)
    except Exception:
        df = pd.DataFrame(columns=["timestamp","url","title","domain","category","duration","category_source"])
    finally:
        conn.close()

    if df.empty:
        return df

    # Normalize / ensure columns
    for col, default in [
        ("timestamp", None), ("url", ""), ("title", ""), ("domain", ""),
        ("category", ""), ("duration", 0.0), ("category_source", "")
    ]:
        if col not in df.columns:
            df[col] = default

    # Parse/clean
    out = pd.DataFrame({
        "timestamp": pd.to_datetime(df["timestamp"], errors="coerce"),
        "url": df["url"].astype(str),
        "title": df["title"].astype(str),
        "domain": df["domain"].astype(str),
        "category": df["category"].astype(str).str.lower().replace({"": "neutral", "none": "neutral"}),
        "duration": pd.to_numeric(df["duration"], errors="coerce").fillna(0.0),
        "category_source": df["category_source"].astype(str) if "category_source" in df.columns else "unknown"
    })

    # Fill domain if missing using URL
    missing_dom = out["domain"].isna() | (out["domain"].str.strip() == "")
    if missing_dom.any():
        out.loc[missing_dom, "domain"] = out.loc[missing_dom, "url"].apply(_extract_domain)

    # Keep only 3 buckets for UI
    valid = {"productive", "unproductive", "neutral"}
    out.loc[~out["category"].isin(valid), "category"] = "neutral"

    # Drop rows with no timestamp
    out = out.dropna(subset=["timestamp"])

    return out


# ------------------ Simple rule fallback ------------------
def _rule_category(domain_or_text: str) -> str:
    txt = (domain_or_text or "").lower()
    unprod = [
        "youtube.com","instagram.com","facebook.com","tiktok.com","twitter.com","x.com",
        "reddit.com","netflix.com","primevideo.com","hotstar.com","discord.com","twitch.tv",
        "spotify.com","gaana.com","soundcloud.com","mxplayer.in"
    ]
    prod = [
        "stackoverflow.com","github.com","docs.python.org","developer.mozilla.org",
        "docs.google.com","khanacademy.org","coursera.org","udemy.com","notion.so",
        "geeksforgeeks.org","w3schools.com","medium.com","arxiv.org","researchgate.net"
    ]
    if any(s in txt for s in unprod):
        return "unproductive"
    if any(s in txt for s in prod):
        return "productive"
    return "neutral"


# ------------------ HF Zero-shot Classifier ------------------
def _get_classifier():
    global _classifier
    with _classifier_lock:
        if _classifier is not None:
            return _classifier
        try:
            from transformers import pipeline
            _classifier = pipeline("zero-shot-classification", model=ZS_MODEL, device=-1)  # CPU
            print(f"[bert] Loaded zero-shot model: {ZS_MODEL}")
        except Exception as e:
            print("[bert] Could not load model, will use rule-based fallback. Error:", e)
            _classifier = None
        return _classifier


def _classify_texts(texts):
    """Classify a list of texts into 'productive'/'unproductive'/'neutral'."""
    clf = _get_classifier()
    labels = ["productive", "unproductive", "neutral"]

    results = []
    if clf is None:
        for t in texts:
            results.append(_rule_category(t))
        return results

    try:
        outs = clf(texts, candidate_labels=labels, multi_label=False)
        if isinstance(outs, dict):
            outs = [outs]
        for o in outs:
            results.append(o["labels"][0].lower())
    except Exception as e:
        print("[bert] Classification failed, falling back to rules. Error:", e)
        for t in texts:
            results.append(_rule_category(t))
    return results


def _background_bert_worker():
    """Periodically classify new/neutral rows and write back to DB."""
    _ensure_columns()
    while True:
        try:
            conn = _connect()
            cur = conn.cursor()
            cur.execute("""
                SELECT id, title, url, domain
                FROM browsing_history
                WHERE (category IS NULL OR category='' OR lower(category)='neutral')
                ORDER BY id DESC
                LIMIT ?
            """, (BATCH_SIZE,))
            batch = cur.fetchall()
            conn.close()

            if not batch:
                time.sleep(CYCLE_SECS)
                continue

            texts, ids = [], []
            for _id, title, url, domain in batch:
                ids.append(_id)
                txt = " ".join([str(title or ""), str(domain or ""), str(url or "")]).strip()
                texts.append((txt if txt else (url or ""))[:256])

            preds = _classify_texts(texts)

            conn = _connect()
            cur = conn.cursor()
            for _id, label in zip(ids, preds):
                cur.execute("""
                    UPDATE browsing_history
                    SET category=?, category_source='bert'
                    WHERE id=?
                """, (label, _id))
            conn.commit()
            conn.close()
            print(f"[bert] Classified {len(ids)} rows.")
        except Exception as e:
            print("[bert] Worker error:", e)
        finally:
            time.sleep(CYCLE_SECS)


# ------------------ Aggregation helpers ------------------
def _compute_dashboard():
    """
    Returns dict for Jinja template:
      productive_time, unproductive_time, neutral_time
      daily_labels, daily_values
      top_sites, top_values
    """
    _ensure_columns()
    df = _load_df()
    if df.empty:
        return {
            "productive_time": 0.0,
            "unproductive_time": 0.0,
            "neutral_time": 0.0,
            "daily_labels": [],
            "daily_values": [],
            "top_sites": [],
            "top_values": []
        }

    # Sum durations by category
    prod_time  = float(df.loc[df["category"] == "productive", "duration"].sum())
    unprod_time= float(df.loc[df["category"] == "unproductive", "duration"].sum())
    neutral_time = float(df.loc[df["category"] == "neutral", "duration"].sum())

    # Daily total duration (all categories)
    g = df.groupby(df["timestamp"].dt.date)["duration"].sum().reset_index()
    g = g.sort_values("timestamp")  # chronological
    daily_labels = [str(d) for d in g["timestamp"].tolist()]
    daily_values = [float(x) for x in g["duration"].tolist()]

    # Top sites by domain (duration)
    top = (df.groupby("domain")["duration"]
             .sum()
             .sort_values(ascending=False)
             .head(10)
             .reset_index())
    top_sites = top["domain"].replace("", "(unknown)").tolist()
    top_values = [float(x) for x in top["duration"].tolist()]

    return {
        "productive_time": prod_time,
        "unproductive_time": unprod_time,
        "neutral_time": neutral_time,
        "daily_labels": daily_labels,
        "daily_values": daily_values,
        "top_sites": top_sites,
        "top_values": top_values
    }


# ------------------ Flask Routes ------------------
@app.route("/")
def dashboard():
    data = _compute_dashboard()
    return render_template(
        "dashboard.html",
        productive_time=data["productive_time"],
        unproductive_time=data["unproductive_time"],
        daily_labels=data["daily_labels"],
        daily_values=data["daily_values"],
        top_sites=data["top_sites"],
        top_values=data["top_values"]
    )

# Optional JSON APIs (handy if you later switch to AJAX)
@app.route("/api/overall_pie")
def api_overall_pie():
    data = _compute_dashboard()
    return jsonify({
        "labels": ["Productive", "Unproductive"],
        "values": [data["productive_time"], data["unproductive_time"]]
    })

@app.route("/api/daily_trend")
def api_daily_trend():
    data = _compute_dashboard()
    return jsonify({"labels": data["daily_labels"], "values": data["daily_values"]})

@app.route("/api/top_sites")
def api_top_sites():
    data = _compute_dashboard()
    return jsonify({"labels": data["top_sites"], "values": data["top_values"]})

@app.route("/health")
def health():
    """Counts of total / pending / bert-labeled rows."""
    _ensure_columns()
    if not os.path.exists(DB_NAME):
        return jsonify({"error": "database not found", "path": DB_NAME}), 200
    conn = _connect()
    cur = conn.cursor()
    try:
        cur.execute("SELECT COUNT(*) FROM browsing_history")
        total = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM browsing_history WHERE category IS NULL OR category='' OR lower(category)='neutral'")
        unlabeled = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM browsing_history WHERE lower(category_source)='bert'")
        berted = cur.fetchone()[0]
    except Exception as e:
        conn.close()
        return jsonify({"error": str(e)}), 200
    conn.close()
    return jsonify({"total_rows": total, "pending_classification": unlabeled, "bert_labeled": berted})


# ------------------ Main ------------------
if __name__ == "__main__":
    pd.set_option("display.max_columns", 50)
    _ensure_columns()

    # Start the background BERT worker (daemon) — safe if transformers not installed; it will fall back.
    t = threading.Thread(target=_background_bert_worker, daemon=True)
    t.start()

    app.run(debug=True)
