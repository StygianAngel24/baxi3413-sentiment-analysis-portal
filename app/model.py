"""
model.py - sentiment prediction (owner: Role 2, Harith)

This file holds the "contract" between the model and the portal:

    predict(text) -> (label, confidence)

    label       one of "positive", "neutral", "negative"
    confidence  float between 0 and 1

The version below is a PLACEHOLDER that guesses from a small word list, so the
portal can be built and tested before the real model is ready. To plug in the
real model, Harith replaces the body of predict() (for example, load the saved
TF-IDF + Logistic Regression pipeline with joblib, or a DistilBERT pipeline),
keeping the same input and output format. Nothing else in the portal changes.

Important for the TF-IDF model: the review must be cleaned with the SAME
clean_and_tokenize() function Kavi used on the training data (copy it into this
file) before it goes into the vectorizer. Otherwise the words the model sees at
prediction time will not match the words it learned from. DistilBERT takes the
raw review text, so it needs no cleaning.
"""

LABELS = ["positive", "neutral", "negative"]

_POSITIVE = {"good", "great", "love", "delicious", "tasty", "best", "excellent",
             "fresh", "recommend", "perfect", "amazing", "happy", "yummy"}
_NEGATIVE = {"bad", "terrible", "awful", "stale", "worst", "disgusting", "broken",
             "expensive", "disappointed", "horrible", "waste", "late", "rotten"}


def predict(text):
    """Return (label, confidence) for one review.

    PLACEHOLDER: counts positive and negative words. A "not" right before a
    word flips it, so "not good" counts as negative.
    """
    words = str(text).lower().replace("n't", " not").split()
    score = 0
    for i, w in enumerate(words):
        w = w.strip(".,!?;:\"'()")
        sign = -1 if i > 0 and words[i - 1] in {"not", "no", "never"} else 1
        if w in _POSITIVE:
            score += sign
        elif w in _NEGATIVE:
            score -= sign
    if score > 0:
        return "positive", min(0.95, 0.6 + 0.1 * score)
    if score < 0:
        return "negative", min(0.95, 0.6 + 0.1 * -score)
    return "neutral", 0.5
