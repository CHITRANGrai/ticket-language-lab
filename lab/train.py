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

    examples = [
        {"text": text, "expected": truth, "predicted": pred}
        for text, truth, pred in zip((raw for raw, _ in TEST), test_y, model_pred)
    ]
    misses = [row for row in examples if row["expected"] != row["predicted"]]

    analyze = vectorizer.build_analyzer()
    vocab = vectorizer.vocabulary_
    idf = vectorizer.idf_
    classes = model.classes_.tolist()

    def replay(text: str) -> str:
        counts: dict[int, float] = {}
        for gram in analyze(clean(text)):
            index = vocab.get(gram)
            if index is None:
                continue
            counts[index] = counts.get(index, 0) + float(idf[index])
        if not counts:
            return classes[int(model.intercept_.argmax())]
        norm = sum(value * value for value in counts.values()) ** 0.5
        best_label = classes[0]
        best_score = float("-inf")
        for row, label in enumerate(classes):
            total = float(model.intercept_[row])
            for index, value in counts.items():
                total += float(model.coef_[row][index]) * (value / norm)
            if total > best_score:
                best_score = total
                best_label = label
        return best_label

    replay_misses = [row["text"] for row in examples if replay(row["text"]) != row["predicted"]]
    if replay_misses:
        raise SystemExit(f"browser scorer mismatch: {replay_misses[:3]}")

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
        "examples": examples,
        "scorer": {
            "classes": classes,
            "idf": [round(float(value), 6) for value in idf],
            "intercept": [round(float(value), 6) for value in model.intercept_],
            "coef": [[round(float(value), 6) for value in row] for row in model.coef_],
            "vocabulary": vocab,
        },
        "cleaning": "Lower case, drop punctuation, collapse spaces. The vectorizer is fit on the train split only.",
    }
    out = Path(__file__).resolve().parents[1] / "public" / "results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"baseline": result["baseline"], "model": result["model"], "misses": len(misses)}, indent=2))


if __name__ == "__main__":
    main()
