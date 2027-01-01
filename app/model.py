"""
model.py - sentiment prediction (owner: Role 2, Harith)

Contract:
    predict(text) -> (label, confidence)
    label       one of "positive", "neutral", "negative"
    confidence  float between 0 and 1
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_ID = "Hugginharredd/reviewsense-distilbert"
LABELS = ["positive", "neutral", "negative"]

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
_model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).to(_device)
_model.eval()


def predict(text: str) -> tuple[str, float]:
    """Return (label, confidence) for one customer review."""
    text = str(text).strip()
    if not text:
        return "neutral", 0.0

    inputs = _tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
    ).to(_device)

    with torch.no_grad():
        logits = _model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]

    pred_id = int(torch.argmax(probs).item())
    label = _model.config.id2label[pred_id]
    confidence = round(float(probs[pred_id].item()), 4)
    return label, confidence
