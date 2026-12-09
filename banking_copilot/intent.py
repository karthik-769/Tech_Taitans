from __future__ import annotations

from pathlib import Path

import joblib

class IntentClassifier:
    def __init__(self, artifact: Path):
        self.artifact = artifact
        self.encoder = None
        self.classifier = None
        self.labels: list[str] = []
        if artifact.exists():
            saved = joblib.load(artifact)
            self.classifier, self.labels = saved["classifier"], saved["labels"]
            from sentence_transformers import SentenceTransformer

            self.encoder = SentenceTransformer(saved["encoder_name"], device="cpu")

    @property
    def trained(self) -> bool:
        return self.classifier is not None

    def predict(self, text: str) -> tuple[str, float]:
        if not self.trained:
            return "training_required", 0.0
        vector = self.encoder.encode([text], normalize_embeddings=True, show_progress_bar=False)
        probabilities = self.classifier.predict_proba(vector)[0]
        index = int(probabilities.argmax())
        return self.labels[index], float(probabilities[index])
