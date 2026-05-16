"""
model.py — Load the trained TensorFlow model and run inference.
"""

import os
import time
import numpy as np
import tensorflow as tf
from app.features import extract_mfcc_from_bytes, extract_mfcc_from_file

# ── Labels (index → class name) ─────────────────────────────────────────────
LABELS = ["normal", "scream"]

# ── Singleton model loader ───────────────────────────────────────────────────
_model = None


def get_model() -> tf.keras.Model:
    """Load model once and cache in memory."""
    global _model
    if _model is None:
        model_path = os.getenv("MODEL_PATH", "models/scream_model.h5")
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at '{model_path}'. "
                "Run scripts/train.py first to train and save the model."
            )
        print(f"[model] Loading model from {model_path} ...")
        _model = tf.keras.models.load_model(model_path)
        print("[model] Model loaded.")
    return _model


def predict_from_bytes(audio_bytes: bytes) -> dict:
    """
    Classify audio from raw bytes.
    Returns: {"label": str, "confidence": float, "inference_ms": int}
    """
    model = get_model()
    mfcc = extract_mfcc_from_bytes(audio_bytes)   # (1, 40, frames, 1)

    t0 = time.time()
    preds = model.predict(mfcc, verbose=0)[0]      # shape: (num_classes,)
    inference_ms = int((time.time() - t0) * 1000)

    idx = int(np.argmax(preds))
    label = LABELS[idx]
    confidence = float(preds[idx])

    return {
        "label": label,
        "confidence": round(confidence, 4),
        "inference_ms": inference_ms,
        "all_scores": {LABELS[i]: round(float(p), 4) for i, p in enumerate(preds)},
    }


def predict_from_file(filepath: str) -> dict:
    """Classify audio from a file path."""
    model = get_model()
    mfcc = extract_mfcc_from_file(filepath)

    t0 = time.time()
    preds = model.predict(mfcc, verbose=0)[0]
    inference_ms = int((time.time() - t0) * 1000)

    idx = int(np.argmax(preds))
    label = LABELS[idx]
    confidence = float(preds[idx])

    return {
        "label": label,
        "confidence": round(confidence, 4),
        "inference_ms": inference_ms,
        "all_scores": {LABELS[i]: round(float(p), 4) for i, p in enumerate(preds)},
    }
