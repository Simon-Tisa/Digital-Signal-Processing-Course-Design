"""Central experiment configuration for the MFCC + MLP speech command project."""

import os
from pathlib import Path


# Path parameters
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "speech_commands"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CLIP_MANIFEST = OUTPUT_DIR / "tables" / "data_split.csv"
SPLIT_PROTOCOL = os.environ.get("DSP_SPLIT", "clip")
if SPLIT_PROTOCOL == "speaker":
    OUTPUT_DIR = OUTPUT_DIR / "speaker_holdout"
elif SPLIT_PROTOCOL != "clip":
    raise ValueError("DSP_SPLIT must be clip or speaker")
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"
MODEL_DIR = OUTPUT_DIR / "models"
FEATURE_DIR = OUTPUT_DIR / "features"
REPORT_DIR = PROJECT_ROOT / "report_materials"


# Data parameters
CLASS_NAMES = ["yes", "no", "up", "down", "stop", "go"]
NUM_CLASSES = 6
MAX_SAMPLES_PER_CLASS = 200
RANDOM_SEED = 42


# Audio parameters
SAMPLE_RATE = 16000
AUDIO_DURATION = 1.0
TARGET_LENGTH = 16000


# STFT parameters
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160
WINDOW = "hann"


# MFCC parameters
N_MFCC = 13
N_MELS = 40


# MFCC statistical feature parameters
STATISTICS = ["mean", "std", "max", "min"]
INPUT_DIM = 52


# Training parameters
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001
DROPOUT_RATE = 0.3


# Model parameters
HIDDEN_DIM_1 = 128
HIDDEN_DIM_2 = 64


# Output file paths
MODEL_PATH = MODEL_DIR / "mlp_mfcc.pth"
SCALER_PATH = MODEL_DIR / "scaler.joblib"
LABEL_MAP_PATH = MODEL_DIR / "label_map.json"
TRAINING_HISTORY_PATH = TABLE_DIR / "training_history.csv"
METRICS_SUMMARY_PATH = TABLE_DIR / "metrics_summary.csv"
CLASSIFICATION_REPORT_PATH = TABLE_DIR / "classification_report.csv"
DATA_SPLIT_PATH = TABLE_DIR / "data_split.csv"
FEATURE_NAMES_PATH = TABLE_DIR / "feature_names.csv"


def create_directories() -> None:
    """Create all project directories required by the experiment."""
    for directory in [
        DATA_DIR,
        RAW_DATA_DIR,
        OUTPUT_DIR,
        FIGURE_DIR,
        TABLE_DIR,
        MODEL_DIR,
        FEATURE_DIR,
        REPORT_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)
