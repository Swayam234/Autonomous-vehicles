"""
Drawing helper functions for detections and lanes.
"""
from typing import Any, Dict, List, Tuple
import numpy as np
import cv2
import logging

logger = logging.getLogger(__name__)

def draw_detections(frame: np.ndarray, detections: List[Dict], show_conf: bool = True) -> np.ndarray:
    """
    Draw bounding boxes and labels on frame.
    """
    out = frame.copy()
    for det in detections:
        try:
            x, y, w, h = map(int, det["bbox"])
            class_name = det.get("class_name", "obj")
            conf = det.get("confidence", 0.0)
            distance = det.get("distance", None)

            # bounding box
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 255), 2)

            # label text
            label = f"{class_name}"
            if show_conf:
                label += f" {conf:.2f}"
            if distance is not None and distance != float("inf"):
                label += f" {distance:.1f}m"

            # put label
            cv2.putText(out, label, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 3, lineType=cv2.LINE_AA)
            cv2.putText(out, label, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, lineType=cv2.LINE_AA)
        except Exception as e:
            logger.exception("Error drawing detection: %s", e)
            continue
    return out

def overlay_lane(frame: np.ndarray, lane_overlay: np.ndarray, alpha: float = 0.6) -> np.ndarray:
    """
    Overlay lane visualization (lane_overlay is drawn lines/polygons) on frame with alpha blending.
    """
    try:
        return cv2.addWeighted(frame, 1.0, lane_overlay, alpha, 0)
    except Exception:
        return frame

