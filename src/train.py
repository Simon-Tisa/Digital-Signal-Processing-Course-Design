"""Complete PyTorch training pipeline for MFCC statistical features + MLP."""

from __future__ import annotations

import copy
import json
import random

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

from config import (
    BATCH_SIZE,
    CLASSIFICATION_REPORT_PATH,
    CLASS_NAMES,
    DATA_SPLIT_PATH,
    DROPOUT_RATE,
    EPOCHS,
    FEATURE_DIR,
    FIGURE_DIR,
    HIDDEN_DIM_1,
    HIDDEN_DIM_2,
    INPUT_DIM,
    LABEL_MAP_PATH,
    LEARNING_RATE,
    METRICS_SUMMARY_PATH,
    MODEL_DIR,
    MODEL_PATH,
    N_FFT,
    N_MELS,
    N_MFCC,
    NUM_CLASSES,
    RANDOM_SEED,
    SAMPLE_RATE,
    SCALER_PATH,
    TABLE_DIR,
    TRAINING_HISTORY_PATH,
    create_directories,
)
from src.data_loader import load_or_create_splits
from src.dataset import create_data_loader
from src.feature_extraction import build_feature_dataset, save_feature_names
from src.model import build_model, count_parameters
from src.visualization import plot_confusion_matrix, plot_training_curves


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Use CUDA if available, otherwise CPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    return device


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """Train the model for one epoch and return loss and accuracy."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for features, labels in dataloader:
        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(features)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        predictions = torch.argmax(logits, dim=1)
        correct += (predictions == labels).sum().item()
        total += batch_size

    return total_loss / total, correct / total


def evaluate_one_epoch(model, dataloader, criterion, device):
    """Evaluate the model for one epoch and return loss and accuracy."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for features, labels in dataloader:
            features = features.to(device)
            labels = labels.to(device)
            logits = model(features)
            loss = criterion(logits, labels)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            predictions = torch.argmax(logits, dim=1)
            correct += (predictions == labels).sum().item()
            total += batch_size

    return total_loss / total, correct / total


def predict(model, dataloader, device):
    """Return true labels and argmax predictions from model logits."""
    model.eval()
    all_true = []
    all_pred = []

    with torch.no_grad():
        for features, labels in dataloader:
            features = features.to(device)
            logits = model(features)
            predictions = torch.argmax(logits, dim=1)
            all_true.extend(labels.cpu().numpy().tolist())
            all_pred.extend(predictions.cpu().numpy().tolist())

    return np.asarray(all_true, dtype=np.int64), np.asarray(all_pred, dtype=np.int64)


def save_label_maps(label_to_index, index_to_label) -> None:
    """Save label maps as JSON."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(LABEL_MAP_PATH, "w", encoding="utf-8") as file_obj:
        json.dump(
            {"label_to_index": label_to_index, "index_to_label": index_to_label},
            file_obj,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Saved label maps to: {LABEL_MAP_PATH}")


def _checkpoint_config(best_val_accuracy: float) -> dict:
    return {
        "sample_rate": SAMPLE_RATE,
        "n_fft": N_FFT,
        "n_mfcc": N_MFCC,
        "n_mels": N_MELS,
        "input_dim": INPUT_DIM,
        "num_classes": NUM_CLASSES,
        "hidden_dim_1": HIDDEN_DIM_1,
        "hidden_dim_2": HIDDEN_DIM_2,
        "dropout_rate": DROPOUT_RATE,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "best_val_accuracy": best_val_accuracy,
    }


def train_main() -> float:
    """Run the complete training and test evaluation workflow."""
    set_seed(RANDOM_SEED)
    device = get_device()
    create_directories()
    save_feature_names()

    label_to_index = {class_name: index for index, class_name in enumerate(CLASS_NAMES)}
    index_to_label = {str(index): class_name for class_name, index in label_to_index.items()}
    save_label_maps(label_to_index, index_to_label)

    train_paths, val_paths, test_paths, train_labels, val_labels, test_labels = load_or_create_splits()

    X_train, y_train = build_feature_dataset(train_paths, train_labels, cache_name="train_features")
    X_val, y_val = build_feature_dataset(val_paths, val_labels, cache_name="val_features")
    X_test, y_test = build_feature_dataset(test_paths, test_labels, cache_name="test_features")

    if len(X_train) == 0 or len(X_val) == 0 or len(X_test) == 0:
        raise ValueError("Feature extraction produced an empty train, validation, or test split.")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)
    joblib.dump(scaler, SCALER_PATH)
    print(f"Saved scaler to: {SCALER_PATH}")

    train_loader = create_data_loader(X_train, y_train, BATCH_SIZE, shuffle=True)
    val_loader = create_data_loader(X_val, y_val, BATCH_SIZE, shuffle=False)
    test_loader = create_data_loader(X_test, y_test, BATCH_SIZE, shuffle=False)

    model = build_model().to(device)
    print(model)
    print(f"Trainable parameters: {count_parameters(model)}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = []
    best_val_accuracy = -1.0
    best_state_dict = None

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_accuracy = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_accuracy = evaluate_one_epoch(model, val_loader, criterion, device)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
            }
        )

        print(
            f"Epoch [{epoch:02d}/{EPOCHS}] "
            f"train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_accuracy:.4f}"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_state_dict = copy.deepcopy(model.state_dict())
            checkpoint = {
                "model_state_dict": best_state_dict,
                "input_dim": INPUT_DIM,
                "num_classes": NUM_CLASSES,
                "class_names": CLASS_NAMES,
                "best_val_accuracy": best_val_accuracy,
                "config": _checkpoint_config(best_val_accuracy),
            }
            torch.save(checkpoint, MODEL_PATH)
            print(f"Saved best model to: {MODEL_PATH}")

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    history_df = pd.DataFrame(history)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    history_df.to_csv(TRAINING_HISTORY_PATH, index=False)
    print(f"Saved training history to: {TRAINING_HISTORY_PATH}")
    plot_training_curves(history_df, FIGURE_DIR)

    y_true, y_pred = predict(model, test_loader, device)
    test_accuracy = accuracy_score(y_true, y_pred)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(CLASSIFICATION_REPORT_PATH)
    print(f"Saved classification report to: {CLASSIFICATION_REPORT_PATH}")

    metrics_df = pd.DataFrame(
        [
            {"metric": "test_accuracy", "value": test_accuracy},
            {"metric": "best_val_accuracy", "value": best_val_accuracy},
            {"metric": "num_train_samples", "value": len(X_train)},
            {"metric": "num_val_samples", "value": len(X_val)},
            {"metric": "num_test_samples", "value": len(X_test)},
        ]
    )
    metrics_df.to_csv(METRICS_SUMMARY_PATH, index=False)
    print(f"Saved metrics summary to: {METRICS_SUMMARY_PATH}")

    plot_confusion_matrix(y_true, y_pred, CLASS_NAMES, FIGURE_DIR / "confusion_matrix.png")
    print(f"Final test accuracy: {test_accuracy:.4f}")
    print(f"Data split CSV: {DATA_SPLIT_PATH}")
    print(f"Feature cache directory: {FEATURE_DIR}")
    return float(test_accuracy)


def main() -> None:
    """CLI entry point."""
    train_main()


if __name__ == "__main__":
    main()
