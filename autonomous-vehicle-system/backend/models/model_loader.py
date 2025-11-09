"""
Utilities to load deep learning models (YOLOv8 via ultralytics).
This module handles missing weights gracefully and logs errors.
"""
from typing import Any, Optional
import logging
import os

from config import settings

try:
    from ultralytics import YOLO  # ultralytics >=8
except Exception:
    YOLO = None  # handle gracefully

logger = logging.getLogger(__name__)

def load_yolo_model(weights_path: str = settings.YOLO_WEIGHTS_PATH, device: str = "cpu") -> Optional[Any]:
    """
    Load a YOLO model using ultralytics.YOLO.

    Args:
        weights_path: path to .pt weights
        device: 'cpu' or 'cuda'

    Returns:
        YOLO model instance or None if loading failed.
    """
    if YOLO is None:
        logger.error("ultralytics package not available. Install via pip install ultralytics.")
        return None

    if not os.path.exists(weights_path):
        logger.error(f"YOLO weights not found at {weights_path}. Please download and place them there.")
        return None

    try:
        logger.info(f"Loading YOLO model from {weights_path} on {device}")
        model = YOLO(weights_path)
        # set device if supported
        try:
            model.to(device)
        except Exception:
            logger.debug("Could not explicitly set device on model; continuing.")
        logger.info("YOLO model loaded successfully.")
        return model
    except Exception as e:
        logger.exception("Failed to load YOLO model: %s", e)
        return None

