"""
download_data.py — Download and prepare the scream detection dataset.

Datasets used:
  1. Kaggle: whats2000/human-screaming-detection-dataset
     → scream + non-scream audio clips
  2. GitHub: karolpiczak/ESC-50
     → additional "normal" background sounds

Run: python scripts/download_data.py
Requires: kaggle API credentials at ~/.kaggle/kaggle.json
"""

import os
import shutil
import zipfile
import subprocess
import urllib.request
from pathlib import Path

DATA_DIR    = Path("data")
RAW_DIR     = DATA_DIR / "raw"
SCREAM_DIR  = DATA_DIR / "processed" / "scream"
NORMAL_DIR  = DATA_DIR / "processed" / "normal"


def check_kaggle():
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print("""
[ERROR] Kaggle credentials not found.

Steps to fix:
  1. Go to https://www.kaggle.com/account
  2. Click 'Create New API Token'
  3. Move kaggle.json to ~/.kaggle/kaggle.json
  4. Run: chmod 600 ~/.kaggle/kaggle.json
""")
        raise SystemExit(1)


def create_dirs():
    for d in [RAW_DIR, SCREAM_DIR, NORMAL_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    print("[data] Directories created.")


def download_kaggle_dataset():
    print("[data] Downloading Human Screaming Detection Dataset from Kaggle...")
    subprocess.run(
        [
            "kaggle", "datasets", "download",
            "-d", "whats2000/human-screaming-detection-dataset",
            "-p", str(RAW_DIR),
            "--unzip",
        ],
        check=True,
    )
    print("[data] Kaggle dataset downloaded.")


def download_esc50():
    """Download ESC-50 for normal/background audio samples."""
    esc50_url = "https://github.com/karoldvl/ESC-50/archive/master.zip"
    esc50_zip = RAW_DIR / "ESC-50-master.zip"

    if esc50_zip.exists():
        print("[data] ESC-50 already downloaded, skipping.")
    else:
        print("[data] Downloading ESC-50 dataset...")
        urllib.request.urlretrieve(esc50_url, esc50_zip)
        print("[data] ESC-50 downloaded.")

    # Extract
    esc50_dir = RAW_DIR / "ESC-50-master"
    if not esc50_dir.exists():
        with zipfile.ZipFile(esc50_zip, "r") as z:
            z.extractall(RAW_DIR)
        print("[data] ESC-50 extracted.")

    return esc50_dir


def organize_dataset():
    """
    Organize raw audio files into:
      data/processed/scream/   → scream samples
      data/processed/normal/   → normal/non-scream samples
    """
    print("[data] Organizing dataset...")

    # ── Copy scream clips from Kaggle dataset ──────────────────────────────
    # The Kaggle dataset structure may vary — we look for any folder named 'scream'
    scream_count = 0
    for wav in RAW_DIR.rglob("*.wav"):
        parts = str(wav).lower()
        if "scream" in parts and "non_scream" not in parts and "nonscream" not in parts:
            dest = SCREAM_DIR / wav.name
            if not dest.exists():
                shutil.copy2(wav, dest)
                scream_count += 1

    # ── Copy non-scream clips from Kaggle dataset ──────────────────────────
    normal_count = 0
    for wav in RAW_DIR.rglob("*.wav"):
        parts = str(wav).lower()
        if "non_scream" in parts or "nonscream" in parts or "normal" in parts:
            dest = NORMAL_DIR / wav.name
            if not dest.exists():
                shutil.copy2(wav, dest)
                normal_count += 1

    # ── Add ESC-50 background sounds as additional "normal" audio ──────────
    esc50_dir = download_esc50()
    esc50_audio = esc50_dir / "audio"

    # Use only non-human classes for normal audio
    # ESC-50 file naming: {fold}-{clip_id}-{take}-{target}.wav
    # Normal classes: rain, sea_waves, wind, crackling_fire, crickets etc.
    # Exclude: crying_baby (class 40), sneezing, coughing — keep ambient sounds
    non_human_classes = {
        "rain", "sea_waves", "crackling_fire", "crickets", "chirping_birds",
        "water_drops", "wind", "pouring_water", "thunderstorm",
        "clock_alarm", "clock_tick", "washing_machine",
    }

    if esc50_audio.exists():
        # ESC-50 has a meta/esc50.csv mapping — use filename pattern (fold-id-take-target)
        import csv
        meta_file = esc50_dir / "meta" / "esc50.csv"
        if meta_file.exists():
            with open(meta_file) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row["category"].lower().replace(" ", "_") in non_human_classes:
                        src = esc50_audio / row["filename"]
                        if src.exists():
                            dest = NORMAL_DIR / f"esc50_{row['filename']}"
                            if not dest.exists():
                                shutil.copy2(src, dest)
                                normal_count += 1

    print(f"[data] Scream samples: {scream_count}")
    print(f"[data] Normal samples: {normal_count}")

    if scream_count == 0:
        print("""
[WARNING] No scream clips found in expected directories.
The Kaggle dataset folder structure may differ from expected.
Check what's inside data/raw/ and update the path in organize_dataset().

Expected structure from Kaggle dataset:
  data/raw/.../scream/*.wav
  data/raw/.../non_scream/*.wav
""")

    return scream_count, normal_count


if __name__ == "__main__":
    check_kaggle()
    create_dirs()
    download_kaggle_dataset()
    scream_n, normal_n = organize_dataset()

    print(f"""
[data] Dataset ready!
  Scream : {scream_n} clips  → data/processed/scream/
  Normal : {normal_n} clips  → data/processed/normal/

Next step: python scripts/train.py
""")
