"""
Create minimal placeholder WAV files so train.py can run once without external data.
Use only for testing the pipeline; replace with real Mozilla Common Voice and TTS data.
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import HUMAN_DIR, AI_DIR, TARGET_SAMPLE_RATE

HUMAN_DIR.mkdir(parents=True, exist_ok=True)
AI_DIR.mkdir(parents=True, exist_ok=True)

# 1 second of 16 kHz mono
duration_sec = 1.0
n_samples = int(TARGET_SAMPLE_RATE * duration_sec)
t = np.linspace(0, duration_sec, n_samples, dtype=np.float32)

# Simple tones + noise so they're different (human-like vs more uniform)
np.random.seed(42)
for i in range(5):
    # "Human": more variation
    freq = 200 + np.random.rand() * 200
    audio = 0.3 * np.sin(2 * np.pi * freq * t) + 0.05 * np.random.randn(n_samples).astype(np.float32)
    sf.write(HUMAN_DIR / f"human_{i}.wav", audio, TARGET_SAMPLE_RATE, subtype="PCM_16")
for i in range(5):
    # "AI": more uniform
    audio = 0.3 * np.sin(2 * np.pi * 250 * t) + 0.02 * np.random.randn(n_samples).astype(np.float32)
    sf.write(AI_DIR / f"ai_{i}.wav", audio, TARGET_SAMPLE_RATE, subtype="PCM_16")

print("Created 5 human and 5 AI placeholder WAVs. Run: python train.py")
