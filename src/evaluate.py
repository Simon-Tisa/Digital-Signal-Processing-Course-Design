"""Independent evaluation script for a trained MFCC MLP model."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report

from config import (
    BATCH_SIZE,
    CLASS_NAMES,
    DATA_SPLIT_PATH,
    FIGURE_DIR,
    LABEL_MAP_PATH,
    MODEL_PATH,
    NUM_CLASSES,
    SCALER_PATH,
    TABLE_DIR,
    create_directories,
)
from src.dataset import create_data_loader
from src.feature_extraction import build_feature_dataset
from src.model import build_model
from src.split_paths import resolve_clip_path
from src.train import get_device, predict
from src.visualization import plot_confusion_matrix


def _torch_load(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def load_checkpoint(model_path=MODEL_PATH, device=None):
    """Load a trained model checkpoint."""
    if device is None:
        device = get_device()
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found. Please run first: python -m src.train")
    return _torch_load(model_path, device)


def load_label_maps(label_map_path=LABEL_MAP_PATH):
    """Load saved label mappings."""
    if not label_map_path.exists():
        raise FileNotFoundError(f"Label map file not found. Please run first: python -m src.train")
    with open(label_map_path, "r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def load_test_split(split_csv_path=DATA_SPLIT_PATH):
    """Load the test split from the saved data_split.csv file."""
    if not split_csv_path.exists():
        raise FileNotFoundError(f"Data split CSV not found. Please run first: python -m src.train")

    df = pd.read_csv(split_csv_path)
    required_columns = {"split", "file_path", "label"}
    if not required_columns.issubset(df.columns):
        raise ValueError(f"Invalid split CSV columns in {split_csv_path}: {df.columns.tolist()}")

    test_df = df[df["split"] == "test"]
    if test_df.empty:
        raise ValueError(f"No test rows found in split CSV: {split_csv_path}")

    test_paths = test_df["file_path"].map(resolve_clip_path).tolist()
    test_labels = test_df["label"].astype(int).tolist()
    return test_paths, test_labels


def evaluate_model() -> float:
    """Load the trained model, re-extract test features, and evaluate it."""
    create_directories()
    device = get_device()

    if not SCALER_PATH.exists():
        raise FileNotFoundError(f"Scaler file not found. Please run first: python -m src.train")

    checkpoint = load_checkpoint(MODEL_PATH, device)
    label_maps = load_label_maps(LABEL_MAP_PATH)
    class_names = [label_maps["index_to_label"].get(str(i), CLASS_NAMES[i]) for i in range(NUM_CLASSES)]

    test_paths, test_labels = load_test_split(DATA_SPLIT_PATH)
    X_test, y_test = build_feature_dataset(test_paths, test_labels, cache_name=None)
    if len(X_test) == 0:
        raise ValueError("Test feature extraction produced an empty dataset.")

    scaler = joblib.load(SCALER_PATH)
    X_test = scaler.transform(X_test).astype(np.float32)
    test_loader = create_data_loader(X_test, y_test, BATCH_SIZE, shuffle=False)

    model = build_model().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    y_true, y_pred = predict(model, test_loader, device)
    test_accuracy = accuracy_score(y_true, y_pred)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    eval_report_path = TABLE_DIR / "eval_classification_report.csv"
    eval_metrics_path = TABLE_DIR / "eval_metrics_summary.csv"
    eval_confusion_path = FIGURE_DIR / "confusion_matrix_eval.png"

    pd.DataFrame(report).transpose().to_csv(eval_report_path)
    pd.DataFrame([{"metric": "test_accuracy", "value": test_accuracy}]).to_csv(eval_metrics_path, index=False)
    plot_confusion_matrix(y_true, y_pred, class_names, eval_confusion_path)

    print(f"Saved evaluation classification report to: {eval_report_path}")
    print(f"Saved evaluation metrics summary to: {eval_metrics_path}")
    print(f"Independent evaluation test accuracy: {test_accuracy:.4f}")
    return float(test_accuracy)


def main() -> None:
    """CLI entry point."""
    evaluate_model()


if __name__ == "__main__":
    main()
