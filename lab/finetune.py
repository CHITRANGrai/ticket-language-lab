"""Fine-tune a pretrained tiny BERT on the same train split as the logistic regression.

The starting weights are prajjwal1/bert-tiny from Hugging Face. Training runs on CPU.
The test sentences stay held out.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

from lab.corpus import TEST, TRAIN

MODEL_NAME = "prajjwal1/bert-tiny"
LABELS = ["access", "billing", "outage", "how_to"]
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}


def encode(tokenizer, texts: list[str]):
    return tokenizer(texts, truncation=True, padding=True, max_length=64, return_tensors="pt")


def predict(model, tokenizer, texts: list[str]) -> list[str]:
    model.eval()
    with torch.no_grad():
        batch = encode(tokenizer, texts)
        logits = model(**batch).logits
    ids = logits.argmax(dim=1).tolist()
    return [LABELS[i] for i in ids]


def scores(y_true: list[str], y_pred: list[str]) -> dict:
    correct = sum(truth == pred for truth, pred in zip(y_true, y_pred))
    per_label = {}
    for label in LABELS:
        gold = [index for index, truth in enumerate(y_true) if truth == label]
        if not gold:
            per_label[label] = {"precision": 0, "recall": 0}
            continue
        hits = sum(y_pred[index] == label for index in gold)
        predicted = [index for index, pred in enumerate(y_pred) if pred == label]
        precision = hits / len(predicted) if predicted else 0
        recall = hits / len(gold)
        per_label[label] = {"precision": precision, "recall": recall}
    precision = sum(item["precision"] for item in per_label.values()) / len(LABELS)
    recall = sum(item["recall"] for item in per_label.values()) / len(LABELS)
    f1 = 0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {
        "accuracy": round(correct / len(y_true), 3),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
    }


def main() -> None:
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    config = BertConfig.from_pretrained(MODEL_NAME, num_labels=len(LABELS))
    model = BertForSequenceClassification.from_pretrained(
        MODEL_NAME,
        config=config,
        ignore_mismatched_sizes=True,
    )
    train_text = [text for text, _ in TRAIN]
    train_y = torch.tensor([LABEL_TO_ID[label] for _, label in TRAIN])
    batch = encode(tokenizer, train_text)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    model.train()
    epochs = 25
    for _epoch in range(epochs):
        optimizer.zero_grad()
        loss = model(**batch, labels=train_y).loss
        loss.backward()
        optimizer.step()
    test_text = [text for text, _ in TEST]
    test_y = [label for _, label in TEST]
    predicted = predict(model, tokenizer, test_text)
    result = {
        "name": f"Fine-tuned {MODEL_NAME}",
        "epochs": epochs,
        "train_loss": round(float(loss.detach()), 4),
        **scores(test_y, predicted),
        "misses": [
            {"text": text, "expected": truth, "predicted": pred}
            for text, truth, pred in zip(test_text, test_y, predicted)
            if truth != pred
        ],
    }
    out = Path(__file__).resolve().parents[1] / "public" / "finetune.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("name", "accuracy", "precision", "recall", "f1", "train_loss")}, indent=2))
    print("misses", len(result["misses"]))


if __name__ == "__main__":
    main()
