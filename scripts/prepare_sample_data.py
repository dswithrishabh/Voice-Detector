"""
Optional: Generate minimal sample AI data using gTTS for quick testing.
Install: pip install gtts
Then run: python scripts/prepare_sample_data.py
Creates a few WAV files in data/ai/ so you can test the pipeline.
For human data, add Mozilla Common Voice files to data/human/.
"""
import io
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import AI_DIR, TARGET_SAMPLE_RATE

AI_DIR.mkdir(parents=True, exist_ok=True)


def generate_tts_samples():
    """Generate a few TTS WAV files using gTTS + pydub for WAV conversion."""
    try:
        from gtts import gTTS
    except ImportError:
        print("Install gtts: pip install gtts")
        return
    try:
        from pydub import AudioSegment
    except ImportError:
        print("pydub already in requirements; ensure it is installed.")
        return

    import librosa
    import soundfile as sf

    sentences = [
        "Hello, this is a sample of synthetic speech.",
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning can detect AI generated voice.",
    ]
    for i, text in enumerate(sentences):
        tts = gTTS(text=text, lang="en", slow=False)
        fp = io.BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        # gTTS outputs MP3; load and convert to 16kHz mono WAV
        audio = AudioSegment.from_mp3(fp)
        samples = np.array(audio.get_array_of_samples())
        if audio.channels == 2:
            samples = samples.reshape(-1, 2).mean(axis=1)
        samples = samples.astype(np.float32) / 2**15
        sr_orig = audio.frame_rate
        if sr_orig != TARGET_SAMPLE_RATE:
            samples = librosa.resample(
                samples, orig_sr=sr_orig, target_sr=TARGET_SAMPLE_RATE
            )
        out_path = AI_DIR / f"sample_ai_{i}.wav"
        sf.write(str(out_path), samples, TARGET_SAMPLE_RATE, subtype="PCM_16")
        print("Created", out_path)

    print("Done. Add human voice files to data/human/ and run train.py.")


if __name__ == "__main__":
    generate_tts_samples()
