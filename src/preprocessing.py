"""Audio loading and preprocessing utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import librosa
import numpy as np

from config import SAMPLE_RATE, TARGET_LENGTH


def load_audio_file(file_path, sr: int = SAMPLE_RATE):
    """Load a WAV file as mono audio and resample it to the configured sample rate."""
    try:
        audio, loaded_sr = librosa.load(Path(file_path), sr=sr, mono=True)
    except Exception as exc:
        raise RuntimeError(f"Failed to load audio file {file_path}: {exc}") from exc
    return audio.astype(np.float32), loaded_sr


def pad_or_truncate(audio: np.ndarray, target_length: int = TARGET_LENGTH) -> np.ndarray:
    """Pad audio with zeros or truncate it to a fixed target length."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(audio) < target_length:
        padded = np.zeros(target_length, dtype=np.float32)
        padded[: len(audio)] = audio
        return padded
    return audio[:target_length].astype(np.float32)


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Normalize audio amplitude by the maximum absolute value."""
    audio = np.asarray(audio, dtype=np.float32)
    max_abs = np.max(np.abs(audio)) if audio.size > 0 else 0.0
    if max_abs == 0:
        return audio
    return (audio / max_abs).astype(np.float32)


def preprocess_audio(file_path) -> np.ndarray:
    """Load, pad or truncate, and amplitude-normalize one audio file."""
    audio, _ = load_audio_file(file_path, sr=SAMPLE_RATE)
    audio = pad_or_truncate(audio, target_length=TARGET_LENGTH)
    audio = normalize_audio(audio)
    return audio


def batch_preprocess_files(file_paths: Iterable) -> np.ndarray:
    """Preprocess multiple audio files and return an array shaped [num_samples, 16000]."""
    processed = []
    for file_path in file_paths:
        try:
            processed.append(preprocess_audio(file_path))
        except Exception as exc:
            print(f"Warning: skipped bad file {file_path}: {exc}")

    if not processed:
        return np.empty((0, TARGET_LENGTH), dtype=np.float32)
    return np.stack(processed).astype(np.float32)
