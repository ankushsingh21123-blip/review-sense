import json
from pathlib import Path

from django.http import HttpResponse, JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_POST

from classifier.data import EXAMPLES
from classifier.middleware import bad_request
from classifier.models import Prediction
from classifier.nb import NaiveBayesSentiment, accuracy, tokenize, train_test_split

INDEX_HTML = Path(__file__).resolve().parent.parent / "index.html"

# Trained once per process on the synthetic corpus.
_MODEL = NaiveBayesSentiment().train(EXAMPLES)
_TRAIN, _TEST = train_test_split(EXAMPLES)
_ACCURACY = accuracy(NaiveBayesSentiment().train(_TRAIN), _TEST)


def health(request):
    return JsonResponse({"status": "ok"})


@require_GET
def dashboard(request):
    return HttpResponse(INDEX_HTML.read_text(), content_type="text/html")


@require_GET
def model_info(request):
    return JsonResponse(
        {
            "algorithm": "multinomial naive bayes (from scratch, no dependencies)",
            "labels": _MODEL.labels,
            "vocabulary_size": len(_MODEL.vocabulary),
            "training_examples": len(EXAMPLES),
            "held_out_accuracy": round(_ACCURACY, 4),
            "data": "synthetic review snippets",
            "top_tokens": {label: _MODEL.top_tokens(label, 8) for label in _MODEL.labels},
        }
    )


@csrf_exempt
@require_POST
def classify(request):
    try:
        payload = json.loads(request.body or "{}")
    except json.JSONDecodeError:
        return bad_request("body must be valid JSON")
    text = str(payload.get("text", "")).strip()
    if not text:
        return bad_request("text is required")
    if len(text) > 2000:
        return bad_request("text must be at most 2000 characters")
    if not tokenize(text):
        return bad_request("text has no usable words after tokenization")

    probs = _MODEL.predict_proba(text)
    label = max(probs, key=probs.get)
    record = Prediction.objects.create(
        text=text,
        label=label,
        confidence=probs[label],
        probabilities=json.dumps({k: round(v, 4) for k, v in probs.items()}),
    )
    return JsonResponse(record.as_dict(), status=201)


@require_GET
def predictions(request):
    recent = Prediction.objects.all()[:20]
    total = Prediction.objects.count()
    by_label = {"positive": 0, "negative": 0}
    for row in Prediction.objects.all():
        if row.label in by_label:
            by_label[row.label] += 1
    return JsonResponse(
        {"total": total, "by_label": by_label, "recent": [p.as_dict() for p in recent]}
    )
