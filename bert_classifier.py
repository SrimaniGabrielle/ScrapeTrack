# bert_classifier.py
import os
import torch
from transformers import BertTokenizer, BertForSequenceClassification

# Labels
IDX_TO_LABEL = {0: "unproductive", 1: "productive"}
LABEL_TO_IDX = {"unproductive": 0, "productive": 1}

# Try to load model + optional fine-tuned head
_device = "cuda" if torch.cuda.is_available() else "cpu"

# Base model
_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
_model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)
_model.to(_device)
_model.eval()

# Try to load a fine-tuned classifier head if present
_head_path = os.path.join("models", "bert_productivity_head.pt")
_loaded_head = False
if os.path.exists(_head_path):
    try:
        state = torch.load(_head_path, map_location=_device)
        _model.load_state_dict(state, strict=False)
        _loaded_head = True
        print("[BERT] Loaded fine-tuned head from models/bert_productivity_head.pt")
    except Exception as e:
        print("[BERT] Could not load fine-tuned head; using base head:", e)

# Lightweight keyword priors to bias predictions (helps before fine-tuning)
_KEYWORD_PRIORS = {
    "productive": [
        "tutorial","docs","documentation","guide","stack overflow","stackoverflow","leetcode","github",
        "khan academy","course","udemy","coursera","w3schools","mdn","python","java","react","flask","api",
        "notion","confluence","jira","design","architecture","research","paper","arxiv","wikipedia"
    ],
    "unproductive": [
        "youtube","video","netflix","primevideo","hotstar","tiktok","instagram","facebook","reddit","twitter","x.com",
        "meme","shorts","reels","funny","music","movie","series","stream","gaming","twitch"
    ]
}

def _keyword_bias(text: str) -> float:
    """
    Returns a small bias in logit space: positive -> productive, negative -> unproductive.
    """
    txt = (text or "").lower()
    pos = sum(k in txt for k in _KEYWORD_PRIORS["productive"])
    neg = sum(k in txt for k in _KEYWORD_PRIORS["unproductive"])
    return float(pos - neg) * 0.25  # tweakable

def classify_productivity(text: str, domain: str = ""):
    """
    Returns (category, source): e.g., ("productive", "bert") or ("unproductive", "rule")
    Uses BERT logits + tiny keyword prior. If confidence < threshold, caller may fallback to rules.
    """
    try:
        encoded = _tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
        for k in encoded:
            encoded[k] = encoded[k].to(_device)

        with torch.no_grad():
            out = _model(**encoded)
            logits = out.logits.squeeze(0)  # [2]
            # add small keyword prior
            bias = _keyword_bias(text)
            logits = torch.tensor([logits[0] - bias, logits[1] + bias], device=_device)

            probs = torch.softmax(logits, dim=-1)
            conf, idx = torch.max(probs, dim=-1)
            label = IDX_TO_LABEL[int(idx.item())]
            confidence = float(conf.item())

        # If head is not fine-tuned and confidence is tiny, call it neutral; history_scraper will fallback to rules.
        if not _loaded_head and confidence < 0.60:
            return "neutral", "bert-lowconf"
        return label, "bert"

    except Exception as e:
        # If anything goes wrong, signal neutral; caller will rule-fallback
        print("BERT classify error:", e)
        return "neutral", "bert-error"
