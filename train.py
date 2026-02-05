"""
Training pipeline for Human vs AI Voice Detection.
- Loads audio from data/human and data/ai
- Converts to 16kHz mono WAV format
- Extracts MFCC + optional spectrogram features, normalizes
- Handles class imbalance (balanced class_weight)
- Train-test split, trains classical (RandomForest) and optionally CNN
- Prints accuracy, precision, recall, confusion matrix
- Saves trained model and scaler to disk
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    HUMAN_DIR,
    AI_DIR,
    TARGET_SAMPLE_RATE,
    TEST_SIZE,
    RANDOM_STATE,
    CLASSICAL_MODEL_PATH,
    CNN_MODEL_PATH,
    SCALER_PATH,
    LABEL_NAMES,
)
from preprocessing.audio_loader import load_audio_dataset
from features.mfcc_spectrogram import (
    extract_features_for_clf,
    extract_spectrogram_for_cnn,
)
from models.classical import ClassicalVoiceClassifier
from utils.logging_utils import get_logger

logger = get_logger(__name__)


def handle_imbalance_weights(y: np.ndarray) -> dict:
    """Compute class weights for imbalanced data (for optional use in DL)."""
    from sklearn.utils.class_weight import compute_class_weight
    from sklearn.preprocessing import LabelEncoder

    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    classes = np.unique(y_enc)
    weights = compute_class_weight(
        "balanced", classes=classes, y=y_enc
    )
    return dict(zip(classes, weights))


def train_classical(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_type: str = "random_forest",
) -> ClassicalVoiceClassifier:
    """Train classical model and evaluate."""
    clf = ClassicalVoiceClassifier(
        model_type=model_type,
        class_weight="balanced",
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    _print_metrics(y_test, y_pred, "Classical (test set)")
    clf.save(CLASSICAL_MODEL_PATH, SCALER_PATH)
    logger.info("Saved classical model to %s", CLASSICAL_MODEL_PATH)
    return clf


def _print_metrics(y_true: np.ndarray, y_pred: np.ndarray, title: str) -> None:
    """Print accuracy, precision, recall, confusion matrix."""
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="binary", zero_division=0)
    rec = recall_score(y_true, y_pred, average="binary", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="binary", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    print(f"\n--- {title} ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1:        {f1:.4f}")
    print("Confusion matrix:")
    print(f"             Predicted")
    print(f"             Human  AI")
    print(f"Actual Human  {cm[0,0]:5d}  {cm[0,1]:5d}")
    print(f"Actual AI     {cm[1,0]:5d}  {cm[1,1]:5d}")
    print(classification_report(y_true, y_pred, target_names=["Human", "AI"]))


def train_cnn_optional(
    audios_train: list,
    audios_test: list,
    y_train: np.ndarray,
    y_test: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    epochs: int = 25,
) -> None:
    """Optionally train CNN on spectrograms."""
    try:
        from models.cnn_model import train_cnn, cnn_predict_with_confidence
    except ImportError:
        logger.warning("TensorFlow not available; skipping CNN training.")
        return
    X_spec_train = extract_spectrogram_for_cnn(
        audios_train, sr, target_shape=(64, 128)
    )
    X_spec_test = extract_spectrogram_for_cnn(
        audios_test, sr, target_shape=(64, 128)
    )
    class_weight = handle_imbalance_weights(y_train)
    model = train_cnn(
        X_spec_train,
        y_train,
        X_val=X_spec_test,
        y_val=y_test,
        epochs=epochs,
        batch_size=32,
        class_weight=class_weight,
        save_path=CNN_MODEL_PATH,
    )
    preds, _ = cnn_predict_with_confidence(model, X_spec_test)
    _print_metrics(y_test, preds, "CNN (test set)")
    logger.info("CNN model saved to %s", CNN_MODEL_PATH)


def main():
    """Full training pipeline."""
    logger.info("Loading dataset from %s and %s", HUMAN_DIR, AI_DIR)
    audios, labels, paths = load_audio_dataset(HUMAN_DIR, AI_DIR)
    if len(audios) < 10:
        logger.error(
            "Too few samples. Add WAV/MP3 files to data/human/ and data/ai/"
        )
        return

    sr = TARGET_SAMPLE_RATE
    logger.info("Extracting MFCC + spectrogram summary features...")
    X = extract_features_for_clf(
        audios, sr, include_spectrogram_summary=True
    )
    y = labels

    indices = np.arange(len(X))
    (
        idx_train,
        idx_test,
        y_train,
        y_test,
    ) = train_test_split(
        indices,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    X_train, X_test = X[idx_train], X[idx_test]
    audios_train = [audios[i] for i in idx_train]
    audios_test = [audios[i] for i in idx_test]
    logger.info("Train size: %d, Test size: %d", len(X_train), len(X_test))

    # Classical model (primary)
    train_classical(X_train, y_train, X_test, y_test, model_type="random_forest")

    # Optional CNN (requires TensorFlow)
    train_cnn_optional(audios_train, audios_test, y_train, y_test, sr=sr)

    logger.info("Training complete.")


if __name__ == "__main__":
    main()
