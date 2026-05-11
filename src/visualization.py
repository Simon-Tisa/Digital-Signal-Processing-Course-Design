"""Matplotlib visualizations for waveform, FFT, STFT, MFCC, training, and evaluation."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from config import CLASS_NAMES, FIGURE_DIR, RAW_DATA_DIR, SAMPLE_RATE
from src.feature_extraction import compute_fft, compute_mfcc, compute_stft_spectrogram
from src.preprocessing import preprocess_audio


def _save_current_figure(save_path) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved figure: {save_path}")


def plot_waveforms_by_class(samples_dict, sr: int, save_path) -> None:
    """Plot six preprocessed speech waveforms in a 2x3 grid."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    time_axis = None
    for ax, class_name in zip(axes.ravel(), CLASS_NAMES):
        audio = samples_dict[class_name]
        if time_axis is None or len(time_axis) != len(audio):
            time_axis = np.arange(len(audio)) / sr
        ax.plot(time_axis, audio, linewidth=0.8)
        ax.set_title(class_name)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.set_xlim(0, time_axis[-1] if len(time_axis) else 1.0)
    _save_current_figure(save_path)


def plot_fft_comparison(samples_dict, sr: int, save_path) -> None:
    """Plot 0-4000 Hz FFT magnitude spectra for six classes."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for ax, class_name in zip(axes.ravel(), CLASS_NAMES):
        frequencies, magnitude = compute_fft(samples_dict[class_name], sr)
        mask = frequencies <= 4000
        ax.plot(frequencies[mask], magnitude[mask], linewidth=0.8)
        ax.set_title(class_name)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Normalized Magnitude")
        ax.set_xlim(0, 4000)
    _save_current_figure(save_path)


def plot_stft_spectrogram(audio: np.ndarray, sr: int, class_name: str, save_path) -> None:
    """Plot one STFT spectrogram example."""
    spectrogram_db, frequencies, times = compute_stft_spectrogram(audio, sr)
    plt.figure(figsize=(8, 5))
    extent = [times[0], times[-1], frequencies[0], frequencies[-1]]
    image = plt.imshow(spectrogram_db, origin="lower", aspect="auto", extent=extent, cmap="magma")
    plt.colorbar(image, label="Magnitude (dB)")
    plt.title(f"STFT Spectrogram: {class_name}")
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (Hz)")
    _save_current_figure(save_path)


def plot_mfcc(mfcc: np.ndarray, class_name: str, save_path) -> None:
    """Plot one MFCC feature map example."""
    plt.figure(figsize=(8, 5))
    image = plt.imshow(mfcc, origin="lower", aspect="auto", cmap="viridis")
    plt.colorbar(image, label="MFCC Value")
    plt.title(f"MFCC: {class_name}")
    plt.xlabel("Frame Index")
    plt.ylabel("MFCC Coefficient Index")
    _save_current_figure(save_path)


def plot_training_curves(history_df, save_dir) -> None:
    """Plot training/validation accuracy and loss curves from a history DataFrame."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(history_df["epoch"], history_df["train_accuracy"], label="Train Accuracy")
    plt.plot(history_df["epoch"], history_df["val_accuracy"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    _save_current_figure(save_dir / "training_accuracy.png")

    plt.figure(figsize=(8, 5))
    plt.plot(history_df["epoch"], history_df["train_loss"], label="Train Loss")
    plt.plot(history_df["epoch"], history_df["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    _save_current_figure(save_dir / "training_loss.png")


def plot_confusion_matrix(y_true, y_pred, class_names, save_path) -> None:
    """Plot a confusion matrix with counts in each cell."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    plt.figure(figsize=(7, 6))
    image = plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(image, label="Count")
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")

    threshold = cm.max() / 2.0 if cm.size and cm.max() > 0 else 0.0
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            color = "white" if cm[row, col] > threshold else "black"
            plt.text(col, row, str(cm[row, col]), ha="center", va="center", color=color)

    _save_current_figure(save_path)


def create_analysis_figures() -> None:
    """Create waveform, FFT, STFT, and MFCC figures from one sample per class."""
    if not RAW_DATA_DIR.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {RAW_DATA_DIR}")

    samples = {}
    sample_paths = {}
    for class_name in CLASS_NAMES:
        class_dir = RAW_DATA_DIR / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")
        wav_files = sorted(class_dir.glob("*.wav"), key=lambda path: path.name)
        if not wav_files:
            raise FileNotFoundError(f"No WAV files found in class folder: {class_dir}")
        sample_paths[class_name] = wav_files[0]
        samples[class_name] = preprocess_audio(wav_files[0])

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot_waveforms_by_class(samples, SAMPLE_RATE, FIGURE_DIR / "waveforms_6_classes.png")
    plot_fft_comparison(samples, SAMPLE_RATE, FIGURE_DIR / "fft_6_classes.png")

    example_class = CLASS_NAMES[0]
    example_audio = samples[example_class]
    plot_stft_spectrogram(example_audio, SAMPLE_RATE, example_class, FIGURE_DIR / "stft_spectrogram_example.png")
    plot_mfcc(compute_mfcc(example_audio, SAMPLE_RATE), example_class, FIGURE_DIR / "mfcc_example.png")


if __name__ == "__main__":
    create_analysis_figures()
