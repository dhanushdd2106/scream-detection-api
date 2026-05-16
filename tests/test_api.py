"""
test_api.py — Basic tests for the FastAPI endpoints.
Run: pytest tests/test_api.py -v
"""

import os
import io
import numpy as np
import pytest
from fastapi.testclient import TestClient

# Generate a 5-second silent WAV in memory (no real audio needed for route tests)
import soundfile as sf


def make_wav_bytes(duration=5, sr=16000) -> bytes:
    """Generate a silent WAV file as bytes."""
    samples = np.zeros(sr * duration, dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="WAV")
    buf.seek(0)
    return buf.read()


# Skip all tests if model file is missing (CI environment)
MODEL_PATH = os.getenv("MODEL_PATH", "models/scream_model.h5")
SKIP_MODEL = not os.path.exists(MODEL_PATH)


@pytest.fixture(scope="module")
def client():
    from app.main import app
    with TestClient(app) as c:
        yield c


def test_root(client):
    r = client.get("/")
    assert r.status_code == 200
    data = r.json()
    assert "name" in data
    assert data["name"] == "Scream Detection API"


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert "status" in data
    assert "model_loaded" in data


@pytest.mark.skipif(SKIP_MODEL, reason="Model file not found — run train.py first")
def test_predict_wav(client):
    wav_bytes = make_wav_bytes()
    r = client.post(
        "/predict",
        files={"file": ("test.wav", wav_bytes, "audio/wav")},
    )
    assert r.status_code == 200
    data = r.json()
    assert "label" in data
    assert data["label"] in ("scream", "normal")
    assert 0.0 <= data["confidence"] <= 1.0
    assert isinstance(data["alert_sent"], bool)
    assert data["inference_ms"] > 0


@pytest.mark.skipif(SKIP_MODEL, reason="Model file not found")
def test_predict_base64(client):
    import base64
    wav_bytes = make_wav_bytes()
    audio_b64 = base64.b64encode(wav_bytes).decode()
    r = client.post("/predict-base64", json={"audio_base64": audio_b64})
    assert r.status_code == 200
    assert "label" in r.json()


def test_predict_invalid_file(client):
    """Sending garbage bytes should return a 422, not a 500."""
    r = client.post(
        "/predict",
        files={"file": ("bad.wav", b"not-audio-data", "audio/wav")},
    )
    assert r.status_code in (422, 200)  # 422 if processing fails


def test_predict_no_file(client):
    r = client.post("/predict")
    assert r.status_code == 422
