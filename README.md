# Review Sense

Sentiment classification API built on a multinomial Naive Bayes model
written from scratch in Python - no scikit-learn, no numpy. Django
REST-style endpoints, SQLite storage for predictions, and a small
dashboard.

Built as a machine learning project sample. Training data is a synthetic
corpus of labelled review snippets (`classifier/data.py`), so the model
demonstrates the maths rather than any real customer's data.

## Model (`classifier/nb.py`)

- Tokenizer: lowercase word tokens, stopword removal
- Multinomial Naive Bayes with Laplace smoothing (alpha = 1.0)
- Log-probability scoring, normalized per-class probabilities
- Deterministic train/test split with held-out accuracy reporting
- Top-token inspection per label

## Endpoints

- `POST /api/classify` - body `{"text": "..."}`; returns the label,
  confidence, per-class probabilities, and stores the prediction.
- `GET /api/predictions` - recent predictions and per-label counts.
- `GET /api/model` - corpus size, vocabulary size, held-out accuracy,
  top tokens per label.
- `GET /api/health` - liveness.
- `GET /` - dashboard that exercises the API.

## Tests

14 tests covering the tokenizer, the NB maths (probability sums,
smoothing with unseen words, held-out accuracy), and every endpoint:

```
python manage.py test
```

## Deploy

Vercel's Python/Django runtime serves `config/wsgi.py:application`
directly; it migrates the SQLite demo database into `/tmp` at cold
start, and `vercel.json` is intentionally empty (auto-detection).
