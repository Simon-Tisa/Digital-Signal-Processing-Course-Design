"""FFT, STFT, MFCC, and 52-dimensional statistical feature extraction."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

from config import (
    FEATURE_DIR,
    FEATURE_NAMES_PATH,
    HOP_LENGTH,
    INPUT_DIM,
    N_FFT,
    N_MELS,
    N_MFCC,
    SAMPLE_RATE,
    STATISTICS,
    TABLE_DIR,
    WIN_LENGTH,
    WINDOW,
)
from src.preprocessing import preprocess_audio


def compute_fft(audio: np.ndarray, sr: int = SAMPLE_RATE):
    """Compute the positive-frequency FFT magnitude spectrum for one audio signal."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    frequencies = np.fft.rfftfreq(len(audio), d=1.0 / sr)
    magnitude = np.abs(np.fft.rfft(audio))
    max_mag = np.max(magnitude) if magnitude.size > 0 else 0.0
    if max_mag > 0:
        magnitude = magnitude / max_mag
    return frequencies, magnitude


def compute_stft_spectrogram(audio: np.ndarray, sr: int = SAMPLE_RATE):
    """Compute an STFT magnitude spectrogram in dB."""
    stft_matrix = librosa.stft(
        y=audio,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=WINDOW,
    )
    magnitude = np.abs(stft_matrix)
    spectrogram_db = librosa.amplitude_to_db(magnitude, ref=np.max)
    frequencies = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    times = librosa.frames_to_time(np.arange(spectrogram_db.shape[1]), sr=sr, hop_length=HOP_LENGTH)
    return spectrogram_db, frequencies, times


def compute_mfcc(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Compute a [13, T] MFCC matrix for one preprocessed audio signal."""
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=N_MFCC,
        n_mels=N_MELS,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=WINDOW,
    )
    return mfcc.astype(np.float32)


def mfcc_to_statistical_features(mfcc: np.ndarray) -> np.ndarray:
    """Convert a [13, T] MFCC matrix to 52 statistics ordered by mean, std, max, min."""
    mfcc = np.asarray(mfcc, dtype=np.float32)
    if mfcc.ndim != 2 or mfcc.shape[0] != N_MFCC:
        raise ValueError(f"Expected MFCC shape [{N_MFCC}, T], got {mfcc.shape}")

    feature_vector = np.concatenate(
        [
            np.mean(mfcc, axis=1),
            np.std(mfcc, axis=1),
            np.max(mfcc, axis=1),
            np.min(mfcc, axis=1),
        ]
    ).astype(np.float32)

    if feature_vector.shape[0] != INPUT_DIM:
        raise ValueError(f"Expected feature dimension {INPUT_DIM}, got {feature_vector.shape[0]}")
    return feature_vector


def extract_features_from_file(file_path) -> np.ndarray:
    """Extract one 52-dimensional MFCC statistical feature vector from a WAV file."""
    audio = preprocess_audio(file_path)
    mfcc = compute_mfcc(audio, sr=SAMPLE_RATE)
    return mfcc_to_statistical_features(mfcc)


def _cache_path(cache_name: str) -> Path:
    suffix = "" if cache_name.endswith(".npz") else ".npz"
    return FEATURE_DIR / f"{cache_name}{suffix}"


def build_feature_dataset(file_paths, labels, cache_name=None):
    """Build a feature matrix X and label vector y, optionally using an .npz cache."""
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    if cache_name is not None:
        cache_file = _cache_path(cache_name)
        if cache_file.exists():
            data = np.load(cache_file)
            print(f"Loaded cached features from: {cache_file}")
            return data["X"].astype(np.float32), data["y"].astype(np.int64)

    features = []
    valid_labels = []
    iterator = tqdm(list(zip(file_paths, labels)), desc="Extracting MFCC statistical features")
    for file_path, label in iterator:
        try:
            feature_vector = extract_features_from_file(file_path)
            features.append(feature_vector)
            valid_labels.append(int(label))
        except Exception as exc:
            print(f"Warning: skipped file {file_path}: {exc}")

    if features:
        X = np.vstack(features).astype(np.float32)
        y = np.asarray(valid_labels, dtype=np.int64)
    else:
        X = np.empty((0, INPUT_DIM), dtype=np.float32)
        y = np.empty((0,), dtype=np.int64)

    if cache_name is not None:
        cache_file = _cache_path(cache_name)
        np.savez_compressed(cache_file, X=X, y=y)
        print(f"Saved feature cache to: {cache_file}")

    return X, y


def save_feature_names() -> None:
    """Save the 52 MFCC statistical feature names to outputs/tables/feature_names.csv."""
    names = []
    for statistic in STATISTICS:
        for mfcc_index in range(1, N_MFCC + 1):
            names.append(f"mfcc{mfcc_index}_{statistic}")

    if len(names) != INPUT_DIM:
        raise ValueError(f"Expected {INPUT_DIM} feature names, got {len(names)}")

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"feature_name": names}).to_csv(FEATURE_NAMES_PATH, index=False)
    print(f"Saved feature names to: {FEATURE_NAMES_PATH}")


if __name__ == "__main__":
    save_feature_names()
