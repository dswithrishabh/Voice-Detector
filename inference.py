"""
Inference script: load a trained model and predict Human vs AI for a single audio file.
Usage: python inference.py [path/to/test_call.wav]
Outputs: Prediction (Human / AI) and confidence score.
"""
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    TARGET_SAMPLE_RATE,
    CLASSICAL_MODEL_PATH,
    SCALER_PATH,
)
from preprocessing.audio_loader import load_and_convert_audio
from features.mfcc_spectrogram import extract_mfcc_and_spectrogram
from models.classical import ClassicalVoiceClassifier


def predict_audio(
    audio_path: Path,
    model_path: Path = CLASSICAL_MODEL_PATH,
    scaler_path: Path = SCALER_PATH,
    include_spectrogram_summary: bool = True,
) -> tuple:
    """
    Run prediction on a single audio file.

    Args:
        audio_path: Path to WAV (or other supported) file.
        model_path: Path to saved classical model.
        scaler_path: Path to saved scaler.
        include_spectrogram_summary: Must match training (True if trained with spectrogram).

    Returns:
        (prediction_name: str, confidence: float, explanation: str)
    """
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. Run train.py first."
        )

    audio, sr = load_and_convert_audio(
        audio_path, target_sr=TARGET_SAMPLE_RATE, mono=True
    )
    features = extract_mfcc_and_spectrogram(
        audio, sr, include_spectrogram_summary=include_spectrogram_summary
    )
    X = features.reshape(1, -1)

    clf = ClassicalVoiceClassifier.load(model_path, scaler_path)
    pred_label, confidence = clf.predict_with_confidence(X)
    pred_label = int(pred_label[0])
    confidence = float(confidence[0])
    pred_name = ClassicalVoiceClassifier.label_to_name(pred_label)

    explanation = _explain_prediction(pred_name, confidence, pred_label)
    return pred_name, confidence, explanation


def _explain_prediction(
    pred_name: str, confidence: float, label: int
) -> str:
    """Simple explanation of why the model predicted Human or AI."""
    if confidence >= 0.8:
        strength = "high"
    elif confidence >= 0.6:
        strength = "moderate"
    else:
        strength = "low"
    explanation = (
        f"The model predicted {pred_name} with {strength} confidence "
        f"({confidence:.2%}). "
    )
    if pred_name == "AI":
        explanation += (
            "AI-generated speech often has more uniform prosody, "
            "less natural variation in pitch and timing, and characteristic "
            "artifacts in high frequencies that MFCCs can capture."
        )
    else:
        explanation += (
            "Human speech typically shows more natural variation in "
            "mel-frequency features and prosody that the model associates "
            "with the human class."
        )
    return explanation


def main():
    default_audio = PROJECT_ROOT / "test_call.wav"
    audio_path = Path(sys.argv[1]) if len(sys.argv) > 1 else default_audio

    try:
        pred_name, confidence, explanation = predict_audio(audio_path)
        print("Prediction:", pred_name)
        print("Confidence:", f"{confidence:.2%}")
        print("Explanation:", explanation)
    except FileNotFoundError as e:
        print("Error:", e)
        sys.exit(1)
    except Exception as e:
        print("Error during inference:", e)
        raise


if __name__ == "__main__":
    main()
