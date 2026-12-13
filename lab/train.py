"""Clean the sentences, fit a model on the train split, and score the test split.

The vectorizer is fit on the training sentences only. The test wording is held out.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from lab.corpus import TEST, TRAIN

LABELS = ["access", "billing", "outage", "how_to"]


def clean(text: str) -> str:
    text = text.lower().replace("'s", "")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def scores(y_true: list[str], y_pred: list[str]) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average="macro", zero_division=0
    )
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 3),
        "precision": round(float(precision), 3),
        "recall": round(float(recall), 3),
        "f1": round(float(f1), 3),
    }


def main() -> None:
    train_text = [clean(text) for text, _ in TRAIN]
    train_y = [label for _, label in TRAIN]
    test_text = [clean(text) for text, _ in TEST]
    test_y = [label for _, label in TEST]

    majority = Counter(train_y).most_common(1)[0][0]
    baseline_pred = [majority] * len(test_y)

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    x_train = vectorizer.fit_transform(train_text)
    x_test = vectorizer.transform(test_text)
    model = LogisticRegression(max_iter=1000)
    model.fit(x_train, train_y)
    model_pred = model.predict(x_test).tolist()

    terms = vectorizer.get_feature_names_out()
    top_terms = {}
    for index, label in enumerate(model.classes_):
        order = model.coef_[index].argsort()[::-1][:6]
        top_terms[label] = [terms[i] for i in order]

    misses = []
    for text, truth, pred in zip((raw for raw, _ in TEST), test_y, model_pred):
        if truth != pred:
            misses.append({"text": text, "expected": truth, "predicted": pred})

    matrix = confusion_matrix(test_y, model_pred, labels=LABELS).tolist()
    result = {
        "train_rows": len(TRAIN),
        "test_rows": len(TEST),
        "labels": LABELS,
        "train_counts": dict(Counter(train_y)),
        "baseline": {"name": f"Always predict {majority}", **scores(test_y, baseline_pred)},
        "model": {"name": "TF-IDF + logistic regression", **scores(test_y, model_pred)},
        "confusion": matrix,
        "top_terms": top_terms,
        "misses": misses,
        "cleaning": "Lower case, drop punctuation, collapse spaces. The vectorizer is fit on the train split only.",
    }
    out = Path(__file__).resolve().parents[1] / "public" / "results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"baseline": result["baseline"], "model": result["model"], "misses": len(misses)}, indent=2))


if __name__ == "__main__":
    main()
