"""
Basic unit test for object detector (requires model to be present).
This test will skip if model is missing.
"""
import os
import pytest
import cv2
import numpy as np

from models.model_loader import load_yolo_model
from models.object_detector import ObjectDetector
from config import settings

@pytest.mark.skipif(not os.path.exists(settings.YOLO_WEIGHTS_PATH), reason="YOLO weights not found")
def test_object_detector_basic():
    model = load_yolo_model(settings.YOLO_WEIGHTS_PATH)
    assert model is not None
    detector = ObjectDetector()
    # create a dummy black image
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    detections = detector.predict(img)
    assert isinstance(detections, list)

