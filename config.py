"""
Configuration constants for Human vs AI Voice Detection system.
"""
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
HUMAN_DIR = DATA_DIR / "human"
AI_DIR = DATA_DIR / "ai"
MODELS_DIR = PROJECT_ROOT / "saved_models"
MODELS_DIR.mkdir(exist_ok=True)

# Audio settings (Mozilla Common Voice / Google TTS compatible)
TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
TARGET_FORMAT = "wav"

# Feature extraction
MFCC_N_COEFFS = 13
MFCC_N_MELS = 40
MFCC_N_FFT = 2048
MFCC_HOP_LENGTH = 512
SPECTROGRAM_N_FFT = 2048
SPECTROGRAM_HOP_LENGTH = 512

# Model
RANDOM_STATE = 42
TEST_SIZE = 0.2
CLASSICAL_MODEL_PATH = MODELS_DIR / "classical_model.joblib"
CNN_MODEL_PATH = MODELS_DIR / "cnn_model.keras"
SCALER_PATH = MODELS_DIR / "feature_scaler.joblib"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.joblib"

# Labels
LABEL_HUMAN = 0
LABEL_AI = 1
LABEL_NAMES = {LABEL_HUMAN: "Human", LABEL_AI: "AI"}
