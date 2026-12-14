"""Dataset scanning and stratified train/validation/test splitting."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    CLASS_NAMES,
    DATA_SPLIT_PATH,
    MAX_SAMPLES_PER_CLASS,
    RANDOM_SEED,
    RAW_DATA_DIR,
    SPLIT_PROTOCOL,
    TABLE_DIR,
)
from src.split_paths import portable_clip_path, resolve_clip_path


def scan_dataset(data_dir=RAW_DATA_DIR, class_names=CLASS_NAMES, max_samples_per_class=MAX_SAMPLES_PER_CLASS):
    """Scan target class folders and return file paths, labels, and label maps."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")

    missing_dirs = [name for name in class_names if not (data_dir / name).is_dir()]
    if missing_dirs:
        raise FileNotFoundError(f"Missing class folders in {data_dir}: {missing_dirs}")

    label_to_index = {class_name: index for index, class_name in enumerate(class_names)}
    index_to_label = {str(index): class_name for class_name, index in label_to_index.items()}
    file_paths = []
    labels = []

    for class_name in class_names:
        class_dir = data_dir / class_name
        wav_files = sorted(class_dir.glob("*.wav"), key=lambda path: path.name)
        if len(wav_files) < max_samples_per_class:
            print(
                f"Warning: class '{class_name}' has only {len(wav_files)} samples, "
                f"less than requested {max_samples_per_class}."
            )
        selected_files = wav_files[:max_samples_per_class]
        file_paths.extend(str(path) for path in selected_files)
        labels.extend([label_to_index[class_name]] * len(selected_files))

    if not file_paths:
        raise ValueError(f"No WAV files found in dataset directory: {data_dir}")

    return file_paths, labels, label_to_index, index_to_label


def split_dataset(file_paths, labels):
    """Create stratified 70% train, 15% validation, and 15% test splits."""
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        file_paths,
        labels,
        test_size=0.30,
        random_state=RANDOM_SEED,
        stratify=labels,
    )

    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=temp_labels,
    )

    return train_paths, val_paths, test_paths, train_labels, val_labels, test_labels


def print_split_statistics(labels, class_names=CLASS_NAMES, split_name="split") -> None:
    """Print per-class sample counts for one data split."""
    counts = Counter(labels)
    print(f"\n{split_name} split statistics:")
    for index, class_name in enumerate(class_names):
        print(f"  {class_name}: {counts.get(index, 0)}")


def save_split_info(
    train_paths,
    val_paths,
    test_paths,
    train_labels,
    val_labels,
    test_labels,
    save_path=DATA_SPLIT_PATH,
) -> None:
    """Save split assignments to a CSV file for reproducible evaluation."""
    rows = []
    for split_name, paths, labels in [
        ("train", train_paths, train_labels),
        ("validation", val_paths, val_labels),
        ("test", test_paths, test_labels),
    ]:
        rows.extend(
            {"split": split_name, "file_path": portable_clip_path(file_path), "label": int(label)}
            for file_path, label in zip(paths, labels)
        )

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(save_path, index=False)
    print(f"Saved data split information to: {save_path}")


def load_or_create_splits():
    """Load an existing split CSV, or scan and create a new stratified split."""
    if SPLIT_PROTOCOL == "speaker":
        from src.speaker_audit import save_holdout

        save_holdout(DATA_SPLIT_PATH)
    if DATA_SPLIT_PATH.exists():
        df = pd.read_csv(DATA_SPLIT_PATH)
        required_columns = {"split", "file_path", "label"}
        if not required_columns.issubset(df.columns):
            raise ValueError(f"Invalid split CSV columns in {DATA_SPLIT_PATH}: {df.columns.tolist()}")

        train_df = df[df["split"] == "train"]
        val_df = df[df["split"] == "validation"]
        test_df = df[df["split"] == "test"]

        train_paths = train_df["file_path"].map(resolve_clip_path).tolist()
        val_paths = val_df["file_path"].map(resolve_clip_path).tolist()
        test_paths = test_df["file_path"].map(resolve_clip_path).tolist()
        train_labels = train_df["label"].astype(int).tolist()
        val_labels = val_df["label"].astype(int).tolist()
        test_labels = test_df["label"].astype(int).tolist()

        print(f"Loaded existing data split from: {DATA_SPLIT_PATH}")
    else:
        file_paths, labels, _, _ = scan_dataset()
        train_paths, val_paths, test_paths, train_labels, val_labels, test_labels = split_dataset(file_paths, labels)
        save_split_info(train_paths, val_paths, test_paths, train_labels, val_labels, test_labels)

    print_split_statistics(train_labels, CLASS_NAMES, "train")
    print_split_statistics(val_labels, CLASS_NAMES, "validation")
    print_split_statistics(test_labels, CLASS_NAMES, "test")

    return train_paths, val_paths, test_paths, train_labels, val_labels, test_labels


if __name__ == "__main__":
    load_or_create_splits()
