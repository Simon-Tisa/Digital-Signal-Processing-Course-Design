"""Download and extract the Mini Speech Commands dataset target classes."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

from config import CLASS_NAMES, DATA_DIR, RAW_DATA_DIR, create_directories


DATA_URL = "https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip"
ZIP_PATH = DATA_DIR / "mini_speech_commands.zip"


def target_categories_exist() -> bool:
    """Return True when all target class folders exist in RAW_DATA_DIR."""
    return RAW_DATA_DIR.exists() and all((RAW_DATA_DIR / name).is_dir() for name in CLASS_NAMES)


def download_file(url: str, save_path: Path) -> None:
    """Download a file with a progress bar."""
    response = requests.get(url, stream=True, timeout=30)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))
    with open(save_path, "wb") as file_obj, tqdm(
        total=total_size,
        unit="B",
        unit_scale=True,
        desc=f"Downloading {save_path.name}",
    ) as progress:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                file_obj.write(chunk)
                progress.update(len(chunk))


def extract_target_classes(zip_path: Path) -> None:
    """Extract only the configured target class folders into RAW_DATA_DIR."""
    temp_dir = DATA_DIR / "_mini_speech_commands_extract"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(temp_dir)

    extracted_root = temp_dir / "mini_speech_commands"
    if not extracted_root.exists():
        extracted_root = temp_dir

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for class_name in CLASS_NAMES:
        source_dir = extracted_root / class_name
        target_dir = RAW_DATA_DIR / class_name
        if not source_dir.is_dir():
            raise FileNotFoundError(f"Target class folder not found after extraction: {source_dir}")
        shutil.copytree(source_dir, target_dir, dirs_exist_ok=True)

    shutil.rmtree(temp_dir)


def main() -> None:
    """Download and extract data if target class folders are not already present."""
    create_directories()

    if target_categories_exist():
        print(f"Dataset already exists at: {RAW_DATA_DIR}")
        return

    try:
        print(f"Downloading dataset from: {DATA_URL}")
        download_file(DATA_URL, ZIP_PATH)
        print(f"Extracting target classes to: {RAW_DATA_DIR}")
        extract_target_classes(ZIP_PATH)
    except Exception as exc:
        print("Failed to download or extract the dataset.")
        print(f"Reason: {exc}")
        print("You can manually download the dataset from:")
        print(DATA_URL)
        print(f"Then extract class folders {CLASS_NAMES} into:")
        print(RAW_DATA_DIR)
        raise

    missing = [name for name in CLASS_NAMES if not (RAW_DATA_DIR / name).is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing target class folders after extraction: {missing}")

    print("Dataset is ready.")


if __name__ == "__main__":
    main()
