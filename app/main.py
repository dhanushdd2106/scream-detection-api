"""
main.py — FastAPI inference server for scream detection.
"""

import os
import base64
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from app.model import get_model, predict_from_bytes
from app.alert import send_alert

CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.85"))


# ── Lifespan: pre-load model on startup ─────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        get_model()  # warm up
    except FileNotFoundError as e:
        print(f"[startup] Warning: {e}")
    yield


# ── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Scream Detection API",
    description="Real-time hazardous scream detection with emergency SMS alert.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ──────────────────────────────────────────────────────────────────
class PredictResponse(BaseModel):
    label: str
    confidence: float
    alert_sent: bool
    inference_ms: int
    all_scores: dict


class Base64Request(BaseModel):
    audio_base64: str
    location: str = "Unknown"


# ── Routes ───────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "name": "Scream Detection API",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    model_loaded = True
    try:
        get_model()
    except Exception:
        model_loaded = False
    return {
        "status": "ok" if model_loaded else "degraded",
        "model_loaded": model_loaded,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(
    file: UploadFile = File(..., description="WAV audio file (max 10MB)"),
    location: str = "Unknown",
):
    """
    Upload a .wav audio file and get a scream/normal classification.
    If a scream is detected above the confidence threshold, an SMS alert is sent.
    """
    # Validate file type
    if file.content_type not in ("audio/wav", "audio/wave", "audio/x-wav", "application/octet-stream"):
        # Be lenient — some clients don't set content_type correctly
        pass

    audio_bytes = await file.read()
    if len(audio_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Audio file too large. Max 10MB.")

    try:
        result = predict_from_bytes(audio_bytes)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Audio processing failed: {str(e)}")

    # Trigger alert if scream detected above threshold
    alert_sent = False
    if result["label"] == "scream" and result["confidence"] >= CONFIDENCE_THRESHOLD:
        alert_sent = send_alert(result["confidence"], location)

    return PredictResponse(
        label=result["label"],
        confidence=result["confidence"],
        alert_sent=alert_sent,
        inference_ms=result["inference_ms"],
        all_scores=result["all_scores"],
    )


@app.post("/predict-base64", response_model=PredictResponse)
async def predict_base64(body: Base64Request):
    """
    Alternative endpoint: send audio as base64-encoded string.
    Useful for mobile apps or JavaScript clients.
    """
    try:
        audio_bytes = base64.b64decode(body.audio_base64)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 audio data.")

    try:
        result = predict_from_bytes(audio_bytes)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Audio processing failed: {str(e)}")

    alert_sent = False
    if result["label"] == "scream" and result["confidence"] >= CONFIDENCE_THRESHOLD:
        alert_sent = send_alert(result["confidence"], body.location)

    return PredictResponse(
        label=result["label"],
        confidence=result["confidence"],
        alert_sent=alert_sent,
        inference_ms=result["inference_ms"],
        all_scores=result["all_scores"],
    )
