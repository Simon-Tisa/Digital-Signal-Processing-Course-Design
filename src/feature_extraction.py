"""FFT, STFT, MFCC, and 52-dimensional statistical feature extraction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import BadZipFile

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
    TARGET_LENGTH,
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


def _feature_key(paths, labels):
    """Bind a cache to every ordered input, label and relevant extraction setting."""
    settings = (
        "mfcc-v1", SAMPLE_RATE, TARGET_LENGTH, N_FFT, WIN_LENGTH, HOP_LENGTH,
        WINDOW, N_MELS, N_MFCC, STATISTICS, INPUT_DIM, librosa.__version__, np.__version__,
    )
    digest = hashlib.sha256(json.dumps(settings).encode())
    for path, label in zip(paths, labels):
        digest.update(json.dumps([str(path.resolve()), int(label)]).encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def build_feature_dataset(file_paths, labels, cache_name=None):
    """Load only matching features. Any failed extraction aborts the run."""
    paths = [Path(p) for p in file_paths]
    y = np.asarray(list(labels), dtype=np.int64)
    if y.shape != (len(paths),):
        raise ValueError("Each audio path must have exactly one label")

    if cache_name is not None:
        # Keep historical, unkeyed .npz files intact in the parent directory.
        cache_dir = FEATURE_DIR / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / (Path(cache_name).stem + ".npz")
        key = _feature_key(paths, y)
        if cache_file.exists():
            try:
                with np.load(cache_file, allow_pickle=False) as data:
                    if data["key"].item() == key and np.array_equal(data["y"], y):
                        X = data["X"]
                        if X.shape == (len(paths), INPUT_DIM):
                            print(f"Loaded cached features from: {cache_file}")
                            return X.astype(np.float32), y
            except (OSError, ValueError, KeyError, EOFError, BadZipFile):
                print(f"Rebuilding unreadable feature cache: {cache_file}")

    X = np.empty((len(paths), INPUT_DIM), dtype=np.float32)
    for i, path in enumerate(tqdm(paths, desc="Extracting MFCC statistical features")):
        X[i] = extract_features_from_file(path)

    if cache_name is not None:
        np.savez_compressed(cache_file, key=key, X=X, y=y)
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
