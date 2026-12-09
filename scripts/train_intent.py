from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    print("Loading the public Banking77 train/test splits…")
    dataset = load_dataset("PolyAI/banking77")
    train, test = dataset["train"], dataset["test"]
    encoder = SentenceTransformer(ENCODER_NAME, device="cpu")
    print("Encoding training utterances on CPU (the first run downloads the encoder)…")
    x_train = encoder.encode(train["text"], normalize_embeddings=True, show_progress_bar=True, batch_size=64)
    x_test = encoder.encode(test["text"], normalize_embeddings=True, show_progress_bar=True, batch_size=64)
    label_ids = sorted(set(train["label"]))
    label_names = dataset["train"].features["label"].names
    classifier = LogisticRegression(max_iter=1200, C=8.0, solver="lbfgs", n_jobs=-1)
    classifier.fit(np.asarray(x_train), np.asarray(train["label"]))
    predicted = classifier.predict(np.asarray(x_test))
    accuracy = float(accuracy_score(test["label"], predicted))
    report = classification_report(
        test["label"], predicted, labels=label_ids,
        target_names=[label_names[i] for i in label_ids], output_dict=True, zero_division=0,
    )
    labels = [label_names[i] for i in label_ids]
    joblib.dump({"classifier": classifier, "labels": labels, "encoder_name": ENCODER_NAME}, ARTIFACTS / "intent_model.joblib")
    metrics = {"accuracy": accuracy, "correct": int((predicted == np.asarray(test["label"])).sum()), "total": len(test), "encoder_name": ENCODER_NAME, "classification_report": report}
    (ARTIFACTS / "intent_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Held-out Banking77 accuracy: {accuracy:.2%} ({metrics['correct']}/{metrics['total']})")
    print("Target: at least 90% accuracy.")


if __name__ == "__main__":
    main()
