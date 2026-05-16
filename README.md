# Hazardous Scream Detection & Alert System

Real-time audio classification API that detects human screams and triggers emergency SMS alerts with GPS coordinates. Built with TensorFlow, FastAPI, and deployed on Render.

**Live API:** `https://scream-detection-api.onrender.com`  
**Demo App:** `https://scream-detection.streamlit.app`

---

## Architecture

```
Audio Input → MFCC Features → CNN Model → FastAPI → Twilio SMS Alert
                                               ↓
                                        Streamlit Demo UI
```

## Project Structure

```
scream-detection/
├── app/
│   ├── main.py          # FastAPI server
│   ├── model.py         # Model loading + inference
│   ├── features.py      # MFCC feature extraction
│   └── alert.py         # Twilio SMS + GPS alert
├── models/              # Saved .h5 model (git-ignored)
├── notebooks/
│   └── train.ipynb      # Full training notebook
├── scripts/
│   ├── download_data.py # Download + prepare dataset
│   └── train.py         # Training script (CLI)
├── tests/
│   └── test_api.py      # API endpoint tests
├── streamlit_app.py     # Demo UI
├── Dockerfile
├── render.yaml
├── requirements.txt
└── .env.example
```

## Quickstart (local)

### 1. Clone and set up environment
```bash
git clone https://github.com/dhanushdd2106/scream-detection-api.git
cd scream-detection-api
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download dataset and train model
```bash
# Set your Kaggle API credentials first (see below)
python scripts/download_data.py
python scripts/train.py
# Model saved to models/scream_model.h5
```

### 3. Set up environment variables
```bash
cp .env.example .env
# Edit .env with your Twilio credentials
```

### 4. Run the API
```bash
uvicorn app.main:app --reload --port 8000
# API running at http://localhost:8000
# Docs at http://localhost:8000/docs
```

### 5. Run the Streamlit demo
```bash
streamlit run streamlit_app.py
```

## Kaggle API Setup

1. Go to kaggle.com → Account → Create New API Token → download `kaggle.json`
2. Place it at `~/.kaggle/kaggle.json`
3. Run `chmod 600 ~/.kaggle/kaggle.json`

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| GET | `/health` | Detailed status |
| POST | `/predict` | Classify audio file |
| POST | `/predict-base64` | Classify base64-encoded audio |

### Example Request
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "accept: application/json" \
  -F "file=@test_audio.wav"
```

### Example Response
```json
{
  "label": "scream",
  "confidence": 0.943,
  "alert_sent": true,
  "inference_ms": 187
}
```

## Environment Variables

| Variable | Description |
|----------|-------------|
| `TWILIO_ACCOUNT_SID` | Twilio account SID |
| `TWILIO_AUTH_TOKEN` | Twilio auth token |
| `TWILIO_FROM_NUMBER` | Your Twilio phone number |
| `ALERT_TO_NUMBER` | Emergency contact number |
| `CONFIDENCE_THRESHOLD` | Min confidence to trigger alert (default: 0.85) |
| `MODEL_PATH` | Path to .h5 model file |

## Deployment (Render)

1. Push this repo to GitHub
2. Go to render.com → New → Web Service
3. Connect your GitHub repo
4. Render auto-detects `render.yaml`
5. Add env vars in Render dashboard
6. Deploy — live in ~5 minutes

## Model Performance

| Metric | Value |
|--------|-------|
| Validation Accuracy | ~94% |
| Inference Time | <200ms |
| Classes | scream, normal |
| Input | WAV, 16kHz, mono, 5s |
| Features | 40 MFCC coefficients |
