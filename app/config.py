from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"

DET_CHECKPOINT_PATH = CHECKPOINTS_DIR / "best_det_model.pth"
SEG_CHECKPOINT_PATH = CHECKPOINTS_DIR / "best_seg_model.pth"

DETECTION_IMAGE_SIZE: tuple[int, int] = (320, 320)
SEGMENTATION_IMAGE_SIZE: tuple[int, int] = (256, 512)

DEFAULT_SCORE_THRESHOLD: float = 0.25

DETECTION_ID_TO_CATEGORY: dict[int, str] = {
    1: "bike",
    2: "bus",
    3: "car",
    4: "motor",
    5: "person",
    6: "rider",
    7: "traffic light",
    8: "traffic sign",
    9: "train",
    10: "truck",
}

SEGMENTATION_ID_TO_CATEGORY: dict[int, str] = {
    0: "background",
    1: "direct",
    2: "alternative",
}

SEGMENTATION_COLORS: dict[int, tuple[int, int, int]] = {
    0: (0, 0, 0),
    1: (0, 255, 0),
    2: (255, 255, 0),
}