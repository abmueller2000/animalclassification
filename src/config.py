"""
Central configuration for the animal classification experiment.
"""
import os
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "Animals_with_Attributes2" / "JPEGImages"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"
GRADCAM_DIR = RESULTS_DIR / "gradcam"
METRICS_DIR = RESULTS_DIR / "metrics"

# Dataset
NUM_CLASSES = 50
VAL_SPLIT = 0.2
RANDOM_SEED = 42

# Training
BATCH_SIZE = 32
NUM_EPOCHS = 20
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4
IMAGE_SIZE = 224

# Device
import torch
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

# Model configs
MODELS = {
    "resnet50": {
        "name": "resnet50",
        "pretrained": True,
    },
    "efficientnetv2_s": {
        "name": "tf_efficientnetv2_s",  # timm model name
        "pretrained": True,
    },
    "vit_b_16": {
        "name": "vit_base_patch16_224",  # timm model name
        "pretrained": True,
    },
}
