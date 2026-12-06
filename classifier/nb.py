"""Multinomial Naive Bayes text classifier, from scratch, no dependencies.

The model is trained on a small synthetic review corpus (data.py). Every
design choice is pinned by tests: tokenization, Laplace smoothing, the
log-probability maths and held-out accuracy.
"""

import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z][a-z']+")

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "is", "it", "i",
    "this", "that", "was", "for", "on", "with", "my", "me", "so", "very",
}


def tokenize(text):
    """Lowercase word tokens, stopwords removed."""
    return [t for t in TOKEN_RE.findall((text or "").lower()) if t not in STOPWORDS]


class NaiveBayesSentiment:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.class_doc_counts = Counter()
        self.token_counts = {}
        self.class_token_totals = Counter()
        self.vocabulary = set()
        self.trained = False

    def train(self, examples):
        """examples: iterable of (text, label)."""
        self.class_doc_counts = Counter()
        self.token_counts = {}
        self.class_token_totals = Counter()
        self.vocabulary = set()
        for text, label in examples:
            self.class_doc_counts[label] += 1
            counts = self.token_counts.setdefault(label, Counter())
            tokens = tokenize(text)
            counts.update(tokens)
            self.class_token_totals[label] += len(tokens)
            self.vocabulary.update(tokens)
        self.trained = True
        return self

    @property
    def labels(self):
        return sorted(self.class_doc_counts)

    def _log_prior(self, label):
        total_docs = sum(self.class_doc_counts.values())
        return math.log(self.class_doc_counts[label] / total_docs)

    def _log_likelihood(self, tokens, label):
        counts = self.token_counts[label]
        vocab_size = max(len(self.vocabulary), 1)
        denominator = self.class_token_totals[label] + self.alpha * vocab_size
        total = 0.0
        for token in tokens:
            total += math.log((counts.get(token, 0) + self.alpha) / denominator)
        return total

    def predict_proba(self, text):
        """Return {label: probability} for one text."""
        if not self.trained:
            raise RuntimeError("model is not trained")
        tokens = tokenize(text)
        log_scores = {
            label: self._log_prior(label) + self._log_likelihood(tokens, label)
            for label in self.labels
        }
        peak = max(log_scores.values())
        exps = {label: math.exp(score - peak) for label, score in log_scores.items()}
        norm = sum(exps.values())
        return {label: value / norm for label, value in exps.items()}

    def predict(self, text):
        probs = self.predict_proba(text)
        label = max(probs, key=probs.get)
        return label, probs[label]

    def top_tokens(self, label, n=10):
        """Most characteristic tokens for a label (by smoothed rate)."""
        counts = self.token_counts.get(label, Counter())
        vocab_size = max(len(self.vocabulary), 1)
        denominator = self.class_token_totals[label] + self.alpha * vocab_size
        scored = sorted(
            counts.items(), key=lambda kv: kv[1], reverse=True
        )[:n]
        return [
            {"token": token, "count": count, "rate": round((count + self.alpha) / denominator, 5)}
            for token, count in scored
        ]


def train_test_split(examples, holdout_every=4):
    """Deterministic stratified split: every `holdout_every`-th example
    within each label goes to test, so both labels stay represented."""
    train, test = [], []
    per_label = {}
    for example in examples:
        per_label.setdefault(example[1], []).append(example)
    for label_examples in per_label.values():
        for i, example in enumerate(label_examples):
            (test if i % holdout_every == 0 else train).append(example)
    return train, test


def accuracy(model, test_examples):
    if not test_examples:
        return 0.0
    correct = sum(1 for text, label in test_examples if model.predict(text)[0] == label)
    return correct / len(test_examples)
