"""Run the complete MFCC statistical features + PyTorch MLP experiment."""

from __future__ import annotations

import traceback
from pathlib import Path

import config


def run_step(step_name: str, func) -> None:
    """Run one pipeline step and raise a clear error if it fails."""
    print(f"\n========== {step_name} ==========")
    try:
        func()
    except Exception as exc:
        print(f"[ERROR] Step failed: {step_name}")
        print(f"[ERROR] {exc}")
        traceback.print_exc()
        raise


def print_key_outputs() -> None:
    """Print paths of the main experiment outputs."""
    outputs = [
        config.FIGURE_DIR / "waveforms_6_classes.png",
        config.FIGURE_DIR / "fft_6_classes.png",
        config.FIGURE_DIR / "stft_spectrogram_example.png",
        config.FIGURE_DIR / "mfcc_example.png",
        config.FIGURE_DIR / "training_accuracy.png",
        config.FIGURE_DIR / "training_loss.png",
        config.FIGURE_DIR / "confusion_matrix.png",
        config.TRAINING_HISTORY_PATH,
        config.CLASSIFICATION_REPORT_PATH,
        config.METRICS_SUMMARY_PATH,
        config.MODEL_PATH,
        config.SCALER_PATH,
        config.LABEL_MAP_PATH,
    ]

    print("\n========== Key Output Files ==========")
    for path in outputs:
        status = "OK" if Path(path).exists() else "MISSING"
        print(f"[{status}] {path}")


def main() -> None:
    """Run data preparation, visualization, training, and independent evaluation."""
    run_step("Create required directories", config.create_directories)

    from src import download_data
    from src.visualization import create_analysis_figures
    from src.train import train_main
    from src.evaluate import evaluate_model

    run_step("Check or download dataset", download_data.main)
    run_step("Create waveform, FFT, STFT, and MFCC figures", create_analysis_figures)
    run_step("Train PyTorch MFCC + MLP classifier", train_main)
    run_step("Run independent evaluation", evaluate_model)
    print_key_outputs()
    print("\nExperiment finished.")


if __name__ == "__main__":
    main()
