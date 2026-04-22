"""
config.py
=========
Centralized configuration for the Audio Deepfake Detection project.

NOTE: By default, paths point to the MINI dataset (subset) for rapid testing.
      To train on the FULL dataset, change DATA_ROOT to FULL_DATA_ROOT.
"""

import os


def _get_env_int(name, default):
    value = os.environ.get(name)
    return int(value) if value is not None else default


def _get_env_float(name, default):
    value = os.environ.get(name)
    return float(value) if value is not None else default

# ============================================================
# Dataset Paths
# ============================================================
PROJECT_ROOT = os.environ.get("NLP_PROJECT_ROOT", r"C:\Users\17811\Desktop\NLP")

# --- Mini dataset (subset, ~2450 samples, ~144 MB) ---
# Used for rapid pipeline testing and development.
MINI_DATA_ROOT = os.path.join(PROJECT_ROOT, "data", "mini_LA")
DATA_ROOT = os.environ.get("NLP_DATA_ROOT", MINI_DATA_ROOT)

# --- Full dataset (~121k samples, ~25 GB) ---
# Uncomment the line below and comment out the mini one to train on full data.
# DATA_ROOT = r"D:\NLP_data\archive\LA\LA"
FULL_DATA_ROOT = os.environ.get("NLP_FULL_DATA_ROOT", r"D:\NLP_data\archive\LA\LA")

PROTOCOL_DIR = os.path.join(DATA_ROOT, "ASVspoof2019_LA_cm_protocols")
TRAIN_PROTOCOL = os.path.join(PROTOCOL_DIR, "ASVspoof2019.LA.cm.train.trn.txt")
DEV_PROTOCOL = os.path.join(PROTOCOL_DIR, "ASVspoof2019.LA.cm.dev.trl.txt")
EVAL_PROTOCOL = os.path.join(PROTOCOL_DIR, "ASVspoof2019.LA.cm.eval.trl.txt")

TRAIN_AUDIO_DIR = os.path.join(DATA_ROOT, "ASVspoof2019_LA_train", "flac")
DEV_AUDIO_DIR = os.path.join(DATA_ROOT, "ASVspoof2019_LA_dev", "flac")
EVAL_AUDIO_DIR = os.path.join(DATA_ROOT, "ASVspoof2019_LA_eval", "flac")

OUTPUT_DIR = os.environ.get("NLP_OUTPUT_DIR", os.path.join(PROJECT_ROOT, "outputs"))
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# Audio Parameters
# ============================================================
SAMPLE_RATE = 16000          # ASVspoof 2019 native sample rate
MAX_AUDIO_LEN = 64000        # 4 seconds * 16000 Hz = 64000 samples
# If audio is shorter, pad with zeros; if longer, truncate from center

# ============================================================
# Feature Extraction
# ============================================================
FEATURE_TYPE = os.environ.get("NLP_FEATURE_TYPE", "lfcc").lower()  # Options: "lfcc", "mel", "mfcc"

# LFCC parameters
LFCC_N_FILTER = 128          # Number of linear filters
LFCC_N_LFCC = 60             # Number of LFCC coefficients
LFCC_WIN_LENGTH = 512
LFCC_HOP_LENGTH = 160

# Mel spectrogram parameters
MEL_N_MELS = 80
MEL_N_FFT = 512
MEL_HOP_LENGTH = 160
MEL_WIN_LENGTH = 512

# ============================================================
# Model
# ============================================================
MODEL_NAME = os.environ.get("NLP_MODEL_NAME", "resnet18").lower()  # Options: "resnet18", "simple_cnn"
NUM_CLASSES = 2              # bonafide vs spoof

# ============================================================
# Training Hyperparameters
# ============================================================
BATCH_SIZE = _get_env_int("NLP_BATCH_SIZE", 32)
NUM_EPOCHS = _get_env_int("NLP_NUM_EPOCHS", 50)  # Extended training for thorough convergence
LEARNING_RATE = _get_env_float("NLP_LEARNING_RATE", 1e-4)
WEIGHT_DECAY = _get_env_float("NLP_WEIGHT_DECAY", 1e-4)
NUM_WORKERS = _get_env_int("NLP_NUM_WORKERS", 2)  # DataLoader workers
EARLY_STOPPING_PATIENCE = _get_env_int("NLP_EARLY_STOPPING_PATIENCE", 5)

# Class weights for imbalanced dataset (spoof >> bonafide)
# In the mini dataset: train has 200 bonafide vs 600 spoof => ratio ~1:3
# In the full dataset: train has 2580 bonafide vs 22800 spoof => ratio ~1:8.8
# We apply inverse frequency weighting
USE_CLASS_WEIGHT = True

# ============================================================
# Device
# ============================================================
DEVICE = os.environ.get("NLP_DEVICE", "cuda")     # Will fall back to "cpu" if CUDA not available
