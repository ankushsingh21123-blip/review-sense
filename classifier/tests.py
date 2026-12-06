import json

from django.test import Client, TestCase

from classifier.data import EXAMPLES
from classifier.nb import (
    NaiveBayesSentiment,
    accuracy,
    tokenize,
    train_test_split,
)


class TokenizerTests(TestCase):
    def test_lowercase_and_stopwords_removed(self):
        self.assertEqual(tokenize("This IS the BEST"), ["best"])

    def test_empty_text_gives_no_tokens(self):
        self.assertEqual(tokenize("the and of"), [])


class NaiveBayesTests(TestCase):
    def setUp(self):
        self.model = NaiveBayesSentiment().train(EXAMPLES)

    def test_probabilities_sum_to_one(self):
        probs = self.model.predict_proba("great battery and smooth app")
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)

    def test_obvious_positive_review(self):
        label, confidence = self.model.predict("excellent quality superb battery love it")
        self.assertEqual(label, "positive")
        self.assertGreater(confidence, 0.7)

    def test_obvious_negative_review(self):
        label, confidence = self.model.predict("terrible useless broke immediately worst")
        self.assertEqual(label, "negative")
        self.assertGreater(confidence, 0.7)

    def test_unseen_words_do_not_zero_out(self):
        # Laplace smoothing: a completely novel word keeps probabilities finite.
        probs = self.model.predict_proba("zxqwv plorfid great")
        self.assertGreater(probs["positive"], 0)
        self.assertGreater(probs["negative"], 0)

    def test_held_out_accuracy_is_decent(self):
        train, test = train_test_split(EXAMPLES)
        model = NaiveBayesSentiment().train(train)
        self.assertGreaterEqual(accuracy(model, test), 0.7)

    def test_top_tokens_are_label_words(self):
        tokens = [t["token"] for t in self.model.top_tokens("positive", 20)]
        self.assertIn("battery", tokens)


class ApiTests(TestCase):
    def setUp(self):
        self.client = Client()

    def test_classify_returns_label_and_stores(self):
        resp = self.client.post(
            "/api/classify",
            data=json.dumps({"text": "amazing build quality and fast delivery"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 201)
        body = resp.json()
        self.assertEqual(body["label"], "positive")
        self.assertIn("probabilities", body)

    def test_classify_negative(self):
        resp = self.client.post(
            "/api/classify",
            data=json.dumps({"text": "worst purchase broke within days awful"}),
            content_type="application/json",
        )
        self.assertEqual(resp.json()["label"], "negative")

    def test_empty_text_is_400(self):
        resp = self.client.post(
            "/api/classify", data=json.dumps({"text": "  "}), content_type="application/json"
        )
        self.assertEqual(resp.status_code, 400)

    def test_stopword_only_text_is_400(self):
        resp = self.client.post(
            "/api/classify", data=json.dumps({"text": "the and of"}), content_type="application/json"
        )
        self.assertEqual(resp.status_code, 400)

    def test_invalid_json_is_400(self):
        resp = self.client.post("/api/classify", data="{bad", content_type="application/json")
        self.assertEqual(resp.status_code, 400)

    def test_model_info_reports_corpus(self):
        info = self.client.get("/api/model").json()
        self.assertEqual(info["training_examples"], len(EXAMPLES))
        self.assertIn("positive", info["top_tokens"])
        self.assertGreater(info["vocabulary_size"], 30)

    def test_predictions_feed_counts(self):
        self.client.post(
            "/api/classify",
            data=json.dumps({"text": "great value premium feel"}),
            content_type="application/json",
        )
        feed = self.client.get("/api/predictions").json()
        self.assertEqual(feed["total"], 1)
        self.assertEqual(feed["by_label"]["positive"], 1)

    def test_health(self):
        self.assertEqual(self.client.get("/api/health").json()["status"], "ok")
