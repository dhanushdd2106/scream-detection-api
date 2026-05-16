"""
streamlit_app.py — Demo UI for the Scream Detection API.
Deploy this separately to streamlit.io/cloud.
"""

import io
import time
import base64
import requests
import streamlit as st

# ── Config ───────────────────────────────────────────────────────────────────
API_URL = "https://scream-detection-api.onrender.com"

st.set_page_config(
    page_title="Scream Detection System",
    page_icon="🚨",
    layout="centered",
)

# ── Header ───────────────────────────────────────────────────────────────────
st.title("🚨 Hazardous Scream Detection")
st.caption("Upload a `.wav` audio file to classify it in real-time.")

st.divider()

# ── Check API health ─────────────────────────────────────────────────────────
with st.sidebar:
    st.subheader("API Status")
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        data = r.json()
        if data.get("model_loaded"):
            st.success("API online — model loaded")
        else:
            st.warning("API online — model not loaded yet")
    except Exception:
        st.error("API offline or cold-starting (may take ~30s on free tier)")

    st.divider()
    st.caption(f"**API:** `{API_URL}`")
    st.caption("Confidence threshold: 85%")
    st.caption("Input: WAV, 16kHz, mono, ≤5s")

# ── File uploader ─────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload audio file",
    type=["wav"],
    help="Best results with 16kHz mono WAV files under 5 seconds.",
)

location = st.text_input(
    "Location (optional)",
    placeholder="e.g. Room 204, Building A",
    help="Included in the SMS alert if a scream is detected.",
)

if uploaded:
    st.audio(uploaded, format="audio/wav")

    if st.button("Classify Audio", type="primary", use_container_width=True):
        with st.spinner("Sending to API..."):
            try:
                t0 = time.time()
                uploaded.seek(0)
                response = requests.post(
                    f"{API_URL}/predict",
                    files={"file": (uploaded.name, uploaded.read(), "audio/wav")},
                    params={"location": location or "Unknown"},
                    timeout=30,
                )
                elapsed = int((time.time() - t0) * 1000)

                if response.status_code == 200:
                    result = response.json()

                    # ── Result display ─────────────────────────────────────
                    label      = result["label"]
                    confidence = result["confidence"]
                    alert_sent = result["alert_sent"]
                    inf_ms     = result["inference_ms"]

                    st.divider()

                    if label == "scream":
                        st.error(f"## 🚨 SCREAM DETECTED")
                        st.metric("Confidence", f"{confidence:.1%}")
                        if alert_sent:
                            st.success("✅ SMS alert sent to emergency contact")
                        else:
                            st.warning("⚠️ Alert not sent — Twilio not configured or below threshold")
                    else:
                        st.success(f"## ✅ Normal Audio")
                        st.metric("Confidence", f"{confidence:.1%}")

                    # Score breakdown
                    st.divider()
                    st.subheader("Score breakdown")
                    for cls, score in result["all_scores"].items():
                        st.progress(score, text=f"{cls}: {score:.1%}")

                    st.caption(f"Inference: {inf_ms}ms | Total round-trip: {elapsed}ms")

                else:
                    st.error(f"API error {response.status_code}: {response.text}")

            except requests.exceptions.ConnectionError:
                st.error("Cannot reach API. It may be cold-starting — wait 30s and try again.")
            except requests.exceptions.Timeout:
                st.error("Request timed out. Try again.")
            except Exception as e:
                st.error(f"Unexpected error: {e}")

# ── How it works ─────────────────────────────────────────────────────────────
st.divider()
with st.expander("How it works"):
    st.markdown("""
**Pipeline:**

1. Audio file is uploaded to the FastAPI server
2. Librosa resamples to 16kHz mono and extracts 40 MFCC features
3. CNN model classifies: `scream` or `normal`
4. If confidence ≥ 85%, Twilio SMS alert is sent with GPS location

**Model:**
- Architecture: 3-block CNN with BatchNorm + GlobalAveragePooling
- Training data: Kaggle Human Screaming Dataset + ESC-50 background sounds
- Input: 40 MFCCs × frames, normalized per coefficient
- Classes: `normal`, `scream`

**Stack:** TensorFlow · FastAPI · Librosa · Twilio · Render · Streamlit
""")
