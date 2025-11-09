"""
Configuration for the backend application.
Adjust values here for tuning model/processing behavior.
"""

import os
from dataclasses import dataclass
import torch  # to detect CUDA availability

# --- Paths ---
BASE_DIR = os.path.dirname(__file__)
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
MODELS_FOLDER = os.path.join(os.path.dirname(BASE_DIR), "models")

# --- Settings dataclass ---
@dataclass
class Settings:
    DEBUG: bool = True
    HOST: str = "0.0.0.0"
    PORT: int = 5000

    # Device for model inference ('cuda' if GPU available, else 'cpu')
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

    # YOLOv8 weights file path (download instructions in README)
    YOLO_WEIGHTS_PATH: str = os.path.join(MODELS_FOLDER, "yolov8n.pt")

    # Allowed upload extensions and max file size (50 MB)
    UPLOAD_FOLDER: str = UPLOAD_FOLDER
    MAX_CONTENT_LENGTH: int = 50 * 1024 * 1024
    ALLOWED_EXTENSIONS: tuple = (".mp4", ".avi", ".mov", ".mkv")

    # Detection parameters
    DETECTION_CONFIDENCE: float = 0.35
    DETECTION_IOU: float = 0.45
    FRAME_WIDTH: int = 640
    FRAME_HEIGHT: int = 360

# --- Instantiate settings ---
settings = Settings()

# --- Ensure upload dir exists ---
os.makedirs(settings.UPLOAD_FOLDER, exist_ok=True)
