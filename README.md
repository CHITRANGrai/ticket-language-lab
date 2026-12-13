# Ticket Language Lab

Live: https://ticket-language-lab.vercel.app

A small text classifier for support intents: access, billing, outage, and how-to.

The training sentences and the test sentences are written out in `lab/corpus.py`. Cleaning, the majority-class baseline, and a TF-IDF logistic regression live in `lab/train.py`. The vectorizer is fit on the training text only.

On the held-out sentences the baseline scores 0.25 accuracy. The logistic regression scores 0.80 accuracy and 0.80 macro F1. `lab/finetune.py` then fine-tunes `prajjwal1/bert-tiny` from its pretrained Hugging Face weights for 25 epochs on the same train split. That run ends at train loss 0.40, with 0.75 accuracy and 0.76 macro F1 on the test sentences, a bit under the logistic regression. The four logistic-regression misses are paraphrases that do not reuse words such as "password" or "how do I". These scores are for this synthetic set only.

## Run

```bash
pip install -r requirements.txt
pip install -r requirements-train.txt
python -m lab.train
python -m lab.finetune
npm install
npm run dev
```

See `docs/process.md` for the split, the metrics, and why this is not a production accuracy number.
