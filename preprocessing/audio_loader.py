"""
Audio loading and conversion to standard format (WAV, 16kHz, mono).
Compatible with Mozilla Common Voice (human) and Google TTS (AI) data.
"""
import sys
from pathlib import Path
from typing import List, Tuple

import librosa
import numpy as np
import soundfile as sf

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import TARGET_SAMPLE_RATE, TARGET_CHANNELS, TARGET_FORMAT
from utils.logging_utils import get_logger

logger = get_logger(__name__)

# Supported input formats
SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".webm"}


def load_and_convert_audio(
    file_path: Path,
    target_sr: int = TARGET_SAMPLE_RATE,
    mono: bool = True,
) -> Tuple[np.ndarray, int]:
    """
    Load an audio file and convert to target sample rate and channels.

    Args:
        file_path: Path to audio file.
        target_sr: Target sample rate (default 16000).
        mono: If True, convert to mono.

    Returns:
        Tuple of (audio array, sample_rate).
    """
    try:
        # librosa loads and resamples in one step
        y, sr = librosa.load(
            str(file_path),
            sr=target_sr,
            mono=mono,
            res_type="kaiser_best",
        )
        return y, sr
    except Exception as e:
        logger.warning("Failed to load %s: %s", file_path, e)
        raise


def ensure_wav_format(
    audio: np.ndarray,
    sample_rate: int,
    output_path: Path,
) -> None:
    """
    Save audio as WAV at the given path.

    Args:
        audio: Audio signal (float or int).
        sample_rate: Sample rate.
        output_path: Path to save WAV file.
    """
    # soundfile expects float in [-1, 1] or int16
    if audio.dtype != np.float32 and audio.dtype != np.float64:
        audio = audio.astype(np.float32) / np.iinfo(audio.dtype).max
    sf.write(str(output_path), audio, sample_rate, subtype="PCM_16")


def collect_audio_paths(
    human_dir: Path,
    ai_dir: Path,
) -> Tuple[List[Path], List[int]]:
    """
    Collect paths to audio files and their labels.

    Args:
        human_dir: Directory containing human voice files.
        ai_dir: Directory containing AI-generated voice files.

    Returns:
        Tuple of (list of file paths, list of labels: 0=human, 1=AI).
    """
    paths = []
    labels = []

    for directory, label in [(human_dir, 0), (ai_dir, 1)]:
        if not directory.exists():
            logger.warning("Directory does not exist: %s", directory)
            continue
        for ext in SUPPORTED_EXTENSIONS:
            for f in directory.rglob(f"*{ext}"):
                if f.is_file():
                    paths.append(f)
                    labels.append(label)

    return paths, labels


def load_audio_dataset(
    human_dir: Path,
    ai_dir: Path,
    target_sr: int = TARGET_SAMPLE_RATE,
    mono: bool = True,
) -> Tuple[List[np.ndarray], np.ndarray, List[Path]]:
    """
    Load full dataset: all audio files from human and AI directories,
    converted to target format.

    Args:
        human_dir: Path to human voice directory.
        ai_dir: Path to AI voice directory.
        target_sr: Target sample rate.
        mono: Convert to mono.

    Returns:
        Tuple of (list of audio arrays, label array, list of source paths).
    """
    paths, labels = collect_audio_paths(human_dir, ai_dir)
    if not paths:
        raise FileNotFoundError(
            f"No audio files found in {human_dir} or {ai_dir}. "
            f"Supported extensions: {SUPPORTED_EXTENSIONS}"
        )

    audios = []
    valid_paths = []
    valid_labels = []

    for path, label in zip(paths, labels):
        try:
            y, sr = load_and_convert_audio(path, target_sr=target_sr, mono=mono)
            audios.append(y)
            valid_paths.append(path)
            valid_labels.append(label)
        except Exception as e:
            logger.warning("Skipping %s: %s", path, e)

    logger.info(
        "Loaded %d samples (%d human, %d AI)",
        len(audios),
        sum(1 for l in valid_labels if l == 0),
        sum(1 for l in valid_labels if l == 1),
    )
    return audios, np.array(valid_labels), valid_paths
