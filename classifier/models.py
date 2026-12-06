import json

from django.db import models


class Prediction(models.Model):
    text = models.TextField()
    label = models.CharField(max_length=16)
    confidence = models.FloatField()
    probabilities = models.TextField(default="{}")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def as_dict(self):
        return {
            "id": self.id,
            "text": self.text[:200],
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "probabilities": json.loads(self.probabilities),
            "created_at": self.created_at.isoformat(),
        }
