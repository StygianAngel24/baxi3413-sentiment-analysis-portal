import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# 1. Load datasets
TRAIN_PATH = "data/train_reviews.csv"
TEST_PATH = "data/test_reviews.csv"
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

print("Loading datasets...")
train_df = pd.read_csv(TRAIN_PATH).dropna(subset=["cleaned_text", "sentiment"])
test_df = pd.read_csv(TEST_PATH).dropna(subset=["cleaned_text", "sentiment"])

X_train = train_df["cleaned_text"].astype(str)
y_train = train_df["sentiment"].astype(str)
X_test = test_df["cleaned_text"].astype(str)
y_test = test_df["sentiment"].astype(str)

LABELS = ["negative", "neutral", "positive"]

# 2. Define baseline pipelines
models = {
    "tfidf_logreg": Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ]),
    "tfidf_linearsvc": Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2))),
        ("clf", CalibratedClassifierCV(
            LinearSVC(class_weight="balanced", random_state=42), cv=3
        )),
    ]),
}

results = []
best_model_name = None
best_macro_f1 = -1.0
best_pipeline = None

# 3. Train, evaluate, and save confusion matrices
for name, pipe in models.items():
    print(f"\n{'='*50}\nTraining: {name}\n{'='*50}")
    t0 = time.time()
    pipe.fit(X_train, y_train)
    train_time = time.time() - t0

    t1 = time.time()
    y_pred = pipe.predict(X_test)
    infer_time = time.time() - t1

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")
    ms_per_review = (infer_time / len(X_test)) * 1000

    print(f"Train time      : {train_time:.2f}s")
    print(f"Inference speed : {ms_per_review:.4f} ms/review")
    print(f"Accuracy        : {acc:.4f}")
    print(f"Macro F1        : {macro_f1:.4f}")
    print(f"Weighted F1     : {weighted_f1:.4f}\n")
    print(classification_report(y_test, y_pred, labels=LABELS, digits=4))

    # Save confusion matrix PNG for slides
    cm = confusion_matrix(y_test, y_pred, labels=LABELS)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABELS)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(f"Confusion Matrix — {name}")
    plt.tight_layout()
    cm_path = os.path.join(MODELS_DIR, f"cm_{name}.png")
    plt.savefig(cm_path, dpi=150)
    plt.close(fig)
    print(f"Saved confusion matrix to {cm_path}")

    results.append({
        "model": name,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "ms_per_review": round(ms_per_review, 4),
    })

    if macro_f1 > best_macro_f1:
        best_macro_f1 = macro_f1
        best_model_name = name
        best_pipeline = pipe

# 4. Save summary and best baseline model
summary_df = pd.DataFrame(results)
print("\n=== Baseline Comparison Summary ===")
print(summary_df.to_string(index=False))
summary_df.to_csv(os.path.join(MODELS_DIR, "baseline_metrics.csv"), index=False)

best_path = os.path.join(MODELS_DIR, "baseline_best.joblib")
joblib.dump(best_pipeline, best_path)
print(f"\nBest baseline model: {best_model_name} (Macro F1 = {best_macro_f1:.4f})")
print(f"Saved to: {best_path}")
