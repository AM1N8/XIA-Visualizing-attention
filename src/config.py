"""
Configuration settings for the transformer attention visualization project.
"""
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "src" / "data"
MODEL_DIR = PROJECT_ROOT / "models" / "checkpoints"
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"

# Ensure directories exist
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Model settings
MODEL_NAME = "bert-base-uncased"  # Can be changed to "bert-base-uncased"
MAX_LENGTH = 128
NUM_LABELS = 2

# Training settings
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
NUM_EPOCHS = 3
WARMUP_STEPS = 100
WEIGHT_DECAY = 0.01

# Data settings
DATASET_PATH = DATA_DIR / "sample_data.csv"
TRAIN_SPLIT = 0.8
RANDOM_SEED = 42

# Visualization settings
FIGSIZE = (10, 8)
CMAP = "viridis"
DPI = 100