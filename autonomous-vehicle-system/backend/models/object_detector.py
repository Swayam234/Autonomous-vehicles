# object_detector.py
"""
Enhanced Object Detection for Autonomous Vehicle System
- YOLOv8 wrapper
- Detects vehicles, pedestrians, and road hazards (barricades, poles, cones, signs)
- Returns: [bbox, confidence, class_name, distance]
- Supports optional class filter and per-class confidence thresholds
"""

from typing import Any, Dict, List, Optional
import logging
import numpy as np
from .model_loader import load_yolo_model
from config import settings

logger = logging.getLogger(__name__)

# Default road-relevant classes
ROAD_CLASSES = [
    "person", "car", "truck", "bus", "motorbike", "bicycle",
    "traffic cone", "barricade", "pole", "road sign"
]

# Approximate real-world heights (meters) for distance estimation
CLASS_HEIGHTS = {
    "person": 1.7,
    "car": 1.5,
    "truck": 3.0,
    "bus": 3.0,
    "motorbike": 1.2,
    "bicycle": 1.5,
    "traffic cone": 0.7,
    "barricade": 1.0,
    "pole": 2.0,
    "road sign": 2.0
}

# Optional per-class confidence thresholds (override global conf)
CLASS_CONF_THRESH = {
    "person": 0.3,
    "car": 0.4,
    "truck": 0.4,
    "bus": 0.4,
    "motorbike": 0.3,
    "bicycle": 0.3,
    "traffic cone": 0.3,
    "barricade": 0.3,
    "pole": 0.3,
    "road sign": 0.3
}

class ObjectDetector:
    def __init__(self, device: str = "cpu", class_filter: Optional[List[str]] = None) -> None:
        self.device = device
        self.model = load_yolo_model(settings.YOLO_WEIGHTS_PATH, device=device)
        self.global_conf = settings.DETECTION_CONFIDENCE
        self.iou = settings.DETECTION_IOU
        self.class_filter = class_filter or ROAD_CLASSES

        if self.model is None:
            logger.warning("ObjectDetector initialized without a loaded model.")

    def predict(self, frame: np.ndarray) -> List[Dict]:
        """
        Run object detection on a frame.

        Returns a list of detections:
        {"bbox": [x, y, w, h], "confidence": float, "class_id": int, "class_name": str, "distance": float}
        """
        if self.model is None:
            raise RuntimeError("YOLO model not loaded")

        img = frame[:, :, ::-1]  # BGR -> RGB
        results = self.model.predict(source=[img], conf=self.global_conf, iou=self.iou, verbose=False)
        detections: List[Dict] = []

        res = results[0]
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections

        for box in boxes:
            try:
                xyxy = box.xyxy.cpu().numpy().flatten()
                conf = float(box.conf.cpu().numpy().flatten()[0])
                cls_id = int(box.cls.cpu().numpy().flatten()[0])
                cls_name = res.names.get(cls_id, str(cls_id)) if hasattr(res, "names") else str(cls_id)

                # Skip if class not in filter
                if self.class_filter and cls_name not in self.class_filter:
                    continue

                # Per-class confidence threshold
                conf_thresh = CLASS_CONF_THRESH.get(cls_name, self.global_conf)
                if conf < conf_thresh:
                    continue

                x1, y1, x2, y2 = xyxy
                w, h = x2 - x1, y2 - y1
                bbox = [float(x1), float(y1), float(w), float(h)]

                # Distance estimation using real object height
                real_height = CLASS_HEIGHTS.get(cls_name, 1.6)
                distance = self._estimate_distance(h, real_height=real_height)

                # Highlight critical objects
                is_critical = cls_name in ["barricade", "pole", "traffic cone"]

                detections.append({
                    "bbox": bbox,
                    "confidence": conf,
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "distance": distance,
                    "critical": is_critical
                })

            except Exception as e:
                logger.exception("Error parsing detection: %s", e)
                continue

        return detections

    def _estimate_distance(self, bbox_height_pixels: float, focal_length: float = 800.0, real_height: float = 1.6) -> float:
        """
        Rough distance estimator using triangle similarity:
        distance = (real_height * focal_length) / bbox_height_pixels
        """
        if bbox_height_pixels <= 0:
            return float("inf")
        return (real_height * focal_length) / bbox_height_pixels
