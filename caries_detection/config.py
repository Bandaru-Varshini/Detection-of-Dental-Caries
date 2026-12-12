# config.py — Hyperparameters & Paths

import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR       = r"C:\caries_detection"
DATA_DIR       = os.path.join(BASE_DIR, "data")
TRAIN_DIR      = os.path.join(DATA_DIR, "train")
VAL_DIR        = os.path.join(DATA_DIR, "val")
TEST_DIR       = os.path.join(DATA_DIR, "test")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
LOG_DIR        = os.path.join(BASE_DIR, "logs")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ─── Dataset ──────────────────────────────────────────────────────────────────
CLASS_NAMES  = ["healthy", "caries"]   # index 0 = healthy, 1 = caries
NUM_CLASSES  = len(CLASS_NAMES)
IMG_SIZE     = 224
CHANNELS     = 3

# ─── Training ─────────────────────────────────────────────────────────────────
BATCH_SIZE    = 16
EPOCHS        = 20
LEARNING_RATE = 1e-3
LR_STEP_SIZE  = 15
LR_GAMMA      = 0.1
WEIGHT_DECAY  = 1e-4
DROPOUT       = 0.2

# ─── MobileNetV2 hyper-params ─────────────────────────────────────────────────
WIDTH_MULT    = 1.0

# ─── Misc ─────────────────────────────────────────────────────────────────────
SEED          = 42
DEVICE        = "cuda"
NUM_WORKERS   = 0              # ← set to 0 on Windows (avoids multiprocessing issues)
PIN_MEMORY    = True
SAVE_EVERY    = 5
BEST_MODEL = os.path.join(BASE_DIR, "best_model.pth")