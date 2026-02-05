"""
MFCC and spectrogram feature extraction for voice classification.
"""
import sys
from pathlib import Path
from typing import Optional, Tuple, Union

import librosa
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    MFCC_N_COEFFS,
    MFCC_N_MELS,
    MFCC_N_FFT,
    MFCC_HOP_LENGTH,
    SPECTROGRAM_N_FFT,
    SPECTROGRAM_HOP_LENGTH,
)


def extract_mfcc_features(
    audio: np.ndarray,
    sr: int,
    n_mfcc: int = MFCC_N_COEFFS,
    n_mels: int = MFCC_N_MELS,
    n_fft: int = MFCC_N_FFT,
    hop_length: int = MFCC_HOP_LENGTH,
) -> np.ndarray:
    """
    Extract MFCC features from audio (13 coefficients by default).

    Args:
        audio: Audio signal (1D).
        sr: Sample rate.
        n_mfcc: Number of MFCC coefficients.
        n_mels: Number of mel bands.
        n_fft: FFT window size.
        hop_length: Hop length for framing.

    Returns:
        MFCC matrix of shape (n_mfcc, time_frames). Returns flattened
        summary stats (mean, std per coefficient) for use with classical ML.
    """
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=n_mfcc,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    # For classical ML: use summary statistics across time (mean, std per coeff)
    mean_mfcc = np.mean(mfcc, axis=1)
    std_mfcc = np.std(mfcc, axis=1)
    return np.concatenate([mean_mfcc, std_mfcc])


def extract_spectrogram(
    audio: np.ndarray,
    sr: int,
    n_fft: int = SPECTROGRAM_N_FFT,
    hop_length: int = SPECTROGRAM_HOP_LENGTH,
) -> np.ndarray:
    """
    Extract mel spectrogram (log-mel) for CNN or extra features.

    Args:
        audio: Audio signal.
        sr: Sample rate.
        n_fft: FFT size.
        hop_length: Hop length.

    Returns:
        Log-mel spectrogram of shape (n_mels, time).
    """
    mel_spec = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=64,
    )
    log_mel = librosa.power_to_db(mel_spec, ref=np.max)
    return log_mel


def extract_spectrogram_summary_features(
    audio: np.ndarray,
    sr: int,
) -> np.ndarray:
    """
    Extract summary statistics from spectrogram for classical ML
    (optional spectrogram-based features).

    Returns:
        1D vector of summary stats (mean, std of mel bands, etc.).
    """
    log_mel = extract_spectrogram(audio, sr)
    mean_per_band = np.mean(log_mel, axis=1)
    std_per_band = np.std(log_mel, axis=1)
    return np.concatenate([mean_per_band, std_per_band])


def extract_mfcc_and_spectrogram(
    audio: np.ndarray,
    sr: int,
    include_spectrogram_summary: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Extract MFCC (and optionally spectrogram summary) for classical ML.

    Args:
        audio: Audio signal.
        sr: Sample rate.
        include_spectrogram_summary: If True, also return spectrogram summary
            and concatenate with MFCC.

    Returns:
        If include_spectrogram_summary is False: 1D MFCC feature vector.
        If True: 1D vector = MFCC stats + spectrogram stats.
    """
    mfcc_vec = extract_mfcc_features(audio, sr)
    if not include_spectrogram_summary:
        return mfcc_vec
    spec_vec = extract_spectrogram_summary_features(audio, sr)
    return np.concatenate([mfcc_vec, spec_vec])


def extract_features_for_clf(
    list_of_audio: list,
    sr: int,
    include_spectrogram_summary: bool = True,
) -> np.ndarray:
    """
    Extract feature matrix for classical ML from a list of audio arrays.

    Args:
        list_of_audio: List of 1D audio arrays.
        sr: Sample rate (same for all).
        include_spectrogram_summary: Include spectrogram summary features.

    Returns:
        2D array of shape (n_samples, n_features).
    """
    rows = []
    for audio in list_of_audio:
        vec = extract_mfcc_and_spectrogram(
            audio, sr, include_spectrogram_summary=include_spectrogram_summary
        )
        rows.append(vec)
    return np.vstack(rows)


def extract_spectrogram_for_cnn(
    list_of_audio: list,
    sr: int,
    target_shape: Tuple[int, int] = (64, 128),
) -> np.ndarray:
    """
    Extract fixed-size spectrograms for CNN input.

    Args:
        list_of_audio: List of audio arrays.
        sr: Sample rate.
        target_shape: (height, width) for resizing spectrograms.

    Returns:
        Array of shape (n_samples, height, width, 1) for CNN.
    """
    from scipy.ndimage import zoom

    out = []
    for audio in list_of_audio:
        log_mel = extract_spectrogram(audio, sr)
        # Resize to target_shape
        h, w = log_mel.shape
        zh = target_shape[0] / h
        zw = target_shape[1] / w
        resized = zoom(log_mel, (zh, zw), order=1)
        # Ensure exact shape (crop or pad)
        resized = resized[: target_shape[0], : target_shape[1]]
        if resized.shape != target_shape:
            pad_h = target_shape[0] - resized.shape[0]
            pad_w = target_shape[1] - resized.shape[1]
            resized = np.pad(
                resized,
                ((0, max(0, pad_h)), (0, max(0, pad_w))),
                mode="constant",
                constant_values=resized.min(),
            )
        out.append(resized)
    X = np.stack(out)
    # Add channel dimension for CNN: (N, H, W, 1)
    X = X[..., np.newaxis]
    return X
