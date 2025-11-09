"""
Image preprocessing utilities.
"""
from typing import Tuple
import numpy as np
import cv2
from config import settings

def resize_frame(frame: np.ndarray, width: int = settings.FRAME_WIDTH, height: int = settings.FRAME_HEIGHT) -> np.ndarray:
    """
    Resize frame to specified dimensions (keeping aspect if needed).
    """
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

def draw_fps(frame: np.ndarray, fps: float) -> None:
    """
    Draw FPS onto frame (in-place).
    """
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

def allowed_file(filename: str) -> bool:
    import os
    ext = os.path.splitext(filename)[1].lower()
    return ext in settings.ALLOWED_EXTENSIONS

