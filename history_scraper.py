import os
import sqlite3
import datetime as dt
import platform
import shutil
import tempfile
from transformers import pipeline

# Initialize Zero-Shot classifier (BERT-based)
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

def classify_site(title_or_url):
    labels = ["Productive", "Unproductive"]
    result = classifier(title_or_url, labels)
    return result['labels'][0]  # Top predicted label

def ensure_schema():
    """Ensure browsing_history table exists with correct columns."""
    conn = sqlite3.connect("productivity_tracker.db")
    cursor = conn.cursor()
    cursor.execute(
        """CREATE TABLE IF NOT EXISTS browsing_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            url TEXT,
            title TEXT,
            category TEXT,
            visit_time TIMESTAMP
        )"""
    )
    conn.commit()
    conn.close()

def get_latest_timestamp():
    """Get the most recent visit_time already stored in DB."""
    conn = sqlite3.connect("productivity_tracker.db")
    cursor = conn.cursor()
    cursor.execute("SELECT MAX(visit_time) FROM browsing_history;")
    latest = cursor.fetchone()[0]
    conn.close()
    return dt.datetime.fromisoformat(latest) if latest else None

def get_history(latest_time=None):
    """Extract browsing history from Edge/Chrome."""
    system = platform.system()

    if system == "Windows":
        history_path = os.path.expanduser(
            r"~\AppData\Local\Microsoft\Edge\User Data\Default\History"
        )
    elif system == "Linux":
        history_path = os.path.expanduser("~/.config/microsoft-edge/Default/History")
    elif system == "Darwin":
        history_path = os.path.expanduser("~/Library/Application Support/Microsoft Edge/Default/History")
    else:
        raise Exception("Unsupported OS")

    # Copy locked file to temp
    temp_path = tempfile.NamedTemporaryFile(delete=False).name
    shutil.copy2(history_path, temp_path)

    conn = sqlite3.connect(temp_path)
    cursor = conn.cursor()
    cursor.execute("SELECT url, title, last_visit_time FROM urls ORDER BY last_visit_time DESC;")
    rows = cursor.fetchall()
    conn.close()

    visits = []
    for url, title, last_visit_time in rows:
        ts = dt.datetime(1601, 1, 1) + dt.timedelta(microseconds=last_visit_time)
        if latest_time and ts <= latest_time:
            break  # stop when we reach already-seen data
        text_to_classify = title if title else url
        category = classify_site(text_to_classify)
        visits.append((url, title, category, ts.isoformat()))

    return visits

def save_to_db(visits):
    conn = sqlite3.connect("productivity_tracker.db")
    cursor = conn.cursor()
    cursor.executemany(
        "INSERT INTO browsing_history (url, title, category, visit_time) VALUES (?, ?, ?, ?)", 
        visits
    )
    conn.commit()
    conn.close()

if __name__ == "__main__":
    ensure_schema()
    latest_time = get_latest_timestamp()
    visits = get_history(latest_time)
    if visits:
        save_to_db(visits)
        print(f"✅ Added {len(visits)} new visits (latest {visits[0][3]})")
    else:
        print("⚡ No new visits found")
