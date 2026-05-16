"""
train.py — Train a CNN on MFCC features for scream detection.

Model: 3-block CNN → GlobalAveragePooling → Dense → Softmax
Input: (batch, 40, frames, 1) — MFCC with channel dim
Output: (batch, 2) — [normal, scream]

Run: python scripts/train.py
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from app.features import extract_mfcc, load_audio_file

# ── Config ───────────────────────────────────────────────────────────────────
DATA_DIR     = Path("data/processed")
MODEL_DIR    = Path("models")
MODEL_PATH   = MODEL_DIR / "scream_model.h5"
PLOTS_DIR    = Path("notebooks/plots")

LABELS       = {"normal": 0, "scream": 1}
BATCH_SIZE   = 32
EPOCHS       = 30
LEARNING_RATE = 1e-3
TEST_SIZE    = 0.15
VAL_SIZE     = 0.15
RANDOM_STATE = 42


def load_dataset():
    """Load all audio files and extract MFCC features."""
    print("[train] Loading dataset...")
    X, y = [], []
    errors = 0

    for label_name, label_idx in LABELS.items():
        class_dir = DATA_DIR / label_name
        if not class_dir.exists():
            print(f"[train] WARNING: {class_dir} not found — skipping.")
            continue

        files = list(class_dir.glob("*.wav"))
        print(f"[train]   {label_name}: {len(files)} files")

        for wav_path in tqdm(files, desc=f"  {label_name}", leave=False):
            try:
                audio = load_audio_file(str(wav_path))
                mfcc  = extract_mfcc(audio)   # (40, frames, 1)
                X.append(mfcc)
                y.append(label_idx)
            except Exception as e:
                errors += 1
                if errors <= 5:
                    print(f"[train] Error loading {wav_path.name}: {e}")

    if errors > 0:
        print(f"[train] Skipped {errors} files due to errors.")

    if len(X) == 0:
        raise ValueError(
            "No audio files loaded. Run scripts/download_data.py first."
        )

    X = np.array(X)   # (N, 40, frames, 1)
    y = np.array(y)   # (N,)
    print(f"[train] Dataset: {X.shape}, labels: {np.bincount(y)}")
    return X, y


def build_model(input_shape):
    """
    CNN architecture:
    3 conv blocks with BatchNorm + MaxPool + Dropout
    → GlobalAveragePooling → Dense → Softmax
    """
    inputs = keras.Input(shape=input_shape)

    # Block 1
    x = layers.Conv2D(32, (3, 3), padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # Block 2
    x = layers.Conv2D(64, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # Block 3
    x = layers.Conv2D(128, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)

    # Classifier head
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(len(LABELS), activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="scream_cnn")
    return model


def plot_history(history):
    """Save training curves."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["accuracy"],     label="Train")
    axes[0].plot(history.history["val_accuracy"], label="Val")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history["loss"],     label="Train")
    axes[1].plot(history.history["val_loss"], label="Val")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "training_curves.png", dpi=150)
    plt.close()
    print(f"[train] Saved training curves → {PLOTS_DIR}/training_curves.png")


def plot_confusion_matrix(y_true, y_pred):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    label_names = list(LABELS.keys())
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=label_names, yticklabels=label_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close()
    print(f"[train] Saved confusion matrix → {PLOTS_DIR}/confusion_matrix.png")


def train():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    X, y = load_dataset()

    # Split: train / val / test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    val_frac = VAL_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_frac, random_state=RANDOM_STATE, stratify=y_temp
    )
    print(f"[train] Split — train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}")

    # Build model
    input_shape = X_train.shape[1:]   # (40, frames, 1)
    model = build_model(input_shape)
    model.summary()

    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=6, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            str(MODEL_PATH), monitor="val_accuracy",
            save_best_only=True, verbose=1
        ),
    ]

    # Class weights for imbalanced data
    class_counts = np.bincount(y_train)
    total = len(y_train)
    class_weight = {i: total / (len(LABELS) * count) for i, count in enumerate(class_counts)}
    print(f"[train] Class weights: {class_weight}")

    # Train
    print("[train] Starting training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weight,
        callbacks=callbacks,
    )

    # Evaluate on test set
    print("\n[train] Evaluating on test set...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"[train] Test accuracy: {test_acc:.4f}")

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    label_names = list(LABELS.keys())
    print("\n" + classification_report(y_test, y_pred, target_names=label_names))

    # Save plots
    plot_history(history)
    plot_confusion_matrix(y_test, y_pred)

    print(f"\n[train] Model saved → {MODEL_PATH}")
    print(f"[train] Test accuracy: {test_acc * 100:.2f}%")

    return test_acc


if __name__ == "__main__":
    # Set seeds for reproducibility
    tf.random.set_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    train()
