"""
features.py — Audio preprocessing and MFCC feature extraction.
All audio is resampled to 16kHz mono and padded/truncated to AUDIO_DURATION seconds.
"""

import io
import numpy as np
import librosa

# ── Constants (must match training) ─────────────────────────────────────────
SAMPLE_RATE   = 16000   # Hz
AUDIO_DURATION = 5      # seconds
N_MFCC        = 40      # number of MFCC coefficients
HOP_LENGTH    = 512
N_FFT         = 2048
# Expected shape after extraction: (N_MFCC, frames, 1)
# frames = ceil(SAMPLE_RATE * AUDIO_DURATION / HOP_LENGTH) = ~157


def load_audio_bytes(audio_bytes: bytes) -> np.ndarray:
    """Load audio from raw bytes, resample to 16kHz mono."""
    y, sr = librosa.load(io.BytesIO(audio_bytes), sr=SAMPLE_RATE, mono=True)
    return y


def load_audio_file(filepath: str) -> np.ndarray:
    """Load audio from a file path."""
    y, _ = librosa.load(filepath, sr=SAMPLE_RATE, mono=True)
    return y


def pad_or_truncate(y: np.ndarray) -> np.ndarray:
    """Ensure fixed-length audio: pad with zeros or truncate."""
    target_len = SAMPLE_RATE * AUDIO_DURATION
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)), mode="constant")
    else:
        y = y[:target_len]
    return y


def extract_mfcc(y: np.ndarray) -> np.ndarray:
    """
    Extract MFCC features from a waveform.
    Returns shape: (N_MFCC, frames, 1) — ready for CNN input.
    """
    y = pad_or_truncate(y)
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        hop_length=HOP_LENGTH,
        n_fft=N_FFT,
    )
    # Normalize per feature
    mfcc = (mfcc - np.mean(mfcc, axis=1, keepdims=True)) / (
        np.std(mfcc, axis=1, keepdims=True) + 1e-8
    )
    # Add channel dim → (N_MFCC, frames, 1)
    mfcc = mfcc[..., np.newaxis]
    return mfcc


def extract_mfcc_from_bytes(audio_bytes: bytes) -> np.ndarray:
    """Pipeline: bytes → load → MFCC. Returns (1, N_MFCC, frames, 1) batch."""
    y = load_audio_bytes(audio_bytes)
    mfcc = extract_mfcc(y)
    return np.expand_dims(mfcc, axis=0)  # add batch dim


def extract_mfcc_from_file(filepath: str) -> np.ndarray:
    """Pipeline: file path → load → MFCC. Returns (1, N_MFCC, frames, 1) batch."""
    y = load_audio_file(filepath)
    mfcc = extract_mfcc(y)
    return np.expand_dims(mfcc, axis=0)
