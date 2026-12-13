# Ticket Language Lab

Live: https://ticket-language-lab.vercel.app

A small text classifier for support intents: access, billing, outage, and how-to.

The training sentences and the test sentences are written out in `lab/corpus.py`. Cleaning, the majority-class baseline, and a TF-IDF logistic regression live in `lab/train.py`. The vectorizer is fit on the training text only.

On the held-out sentences the baseline scores 0.25 accuracy. The logistic regression scores 0.80 accuracy and 0.80 macro F1. The four misses are paraphrases that do not reuse words such as "password" or "how do I". That score is for this synthetic set only.

## Run

```bash
pip install -r requirements.txt
python -m lab.train
npm install
npm run dev
```

See `docs/process.md` for the split, the metrics, and why this is not a production accuracy number.
