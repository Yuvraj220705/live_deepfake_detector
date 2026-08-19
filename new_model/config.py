"""
Centralized configuration for the new deepfake detection pipeline.

This module defines all configurable parameters for:
- Sequence extraction (length, stride, FPS)
- Face detection (cascade, crop size, minimum valid ratio)
- Dataset paths and split ratios
- Video processing settings

All values can be overridden by modifying this file or passing
parameters directly to individual modules.
"""

import os
from pathlib import Path

# ============================================================
# PROJECT PATHS
# ============================================================

# Root of the new_model pipeline
PROJECT_ROOT = Path(__file__).parent.resolve()

# Output directory for generated metadata and artifacts
OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Directory for pipeline test visualizations
VIS_DIR = OUTPUT_DIR / "visualizations"
VIS_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# DATASET CONFIGURATION
# ============================================================

# The FaceForensics++ dataset root — update this once dataset is available.
# The inspector will auto-detect subdirectories.
# Common structure:
#   dataset_root/
#     original_sequences/youtube/c23/videos/
#     manipulated_sequences/{Deepfakes,Face2Face,FaceSwap,NeuralTextures}/c23/videos/
DATASET_ROOT = Path(os.environ.get("DATASET_ROOT", r"C:\Users\Shree\Downloads\archive\FaceForensics++_C23"))

# FaceForensics++ repository root (contains splits JSONs)
FF_REPO_ROOT = Path(r"C:\Users\Shree\Downloads\FaceForensics-master\FaceForensics-master")

# Official FaceForensics++ split files
FF_SPLITS_DIR = FF_REPO_ROOT / "dataset" / "splits"

# Supported video file extensions
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".webm"}

# Label mapping
LABEL_REAL = 0
LABEL_FAKE = 1

# ============================================================
# TRAIN / VALIDATION / TEST SPLIT
# ============================================================

# Ratios for random splitting (used only if official FF++ splits are unavailable)
SPLIT_RATIOS = {
    "train": 0.72,
    "val": 0.14,
    "test": 0.14,
}

# Deterministic random seed for reproducibility
RANDOM_SEED = 42

# ============================================================
# SEQUENCE CONFIGURATION
# ============================================================

# Number of frames per sequence (matches Chrome extension deployment)
SEQUENCE_LENGTH = 20

# Target frames per second for sampling
TARGET_FPS = 5

# Stride between consecutive sequences (in sampled-frame indices)
# stride=10 means: seq1=[0:20], seq2=[10:30], seq3=[20:40], ...
SEQUENCE_STRIDE = 10

# ============================================================
# IMAGE / CROP CONFIGURATION
# ============================================================

# Target face crop size (height, width)
IMAGE_SIZE = 224

# ============================================================
# FACE DETECTION CONFIGURATION
# ============================================================

# OpenCV Haar Cascade — compatible with current Chrome extension deployment
HAAR_CASCADE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "haarcascade_frontalface_default.xml",
)

# Fallback: use OpenCV's bundled cascade
if not os.path.exists(HAAR_CASCADE_PATH):
    import cv2
    HAAR_CASCADE_PATH = os.path.join(
        os.path.dirname(cv2.__file__),
        "data",
        "haarcascade_frontalface_default.xml",
    )

# Haar cascade detection parameters
HAAR_SCALE_FACTOR = 1.25
HAAR_MIN_NEIGHBORS = 4
HAAR_MIN_SIZE = (30, 30)

# Face crop padding (fraction of bounding box size added on each side)
FACE_CROP_PADDING = 0.15

# ============================================================
# VALID SEQUENCE RULE
# ============================================================

# Minimum fraction of frames that must contain a detected face
# for the sequence to be accepted.
# 0.80 => at least 16/20 frames need a valid face
MIN_VALID_FACE_RATIO = 0.80

# ============================================================
# PIPELINE TEST CONFIGURATION
# ============================================================

# Number of videos to process during the small-sample test
TEST_SAMPLE_SIZE = 5

# Whether to save example sequence visualizations during testing
SAVE_VISUALIZATIONS = True
