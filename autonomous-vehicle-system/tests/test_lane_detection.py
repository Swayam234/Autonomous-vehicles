"""
Unit test for lane detector using a synthetic lane image.
"""
import numpy as np
import cv2
from models.lane_detector import LaneDetector

def create_synthetic_lane_image(width=640, height=360):
    img = np.zeros((height, width, 3), dtype=np.uint8)
    # draw left curve
    pts = np.array([[int(0.3*width), height], [int(0.4*width), int(0.6*height)], [int(0.45*width), int(0.4*height)]])
    cv2.polylines(img, [pts], False, (255,255,255), 8)
    pts2 = np.array([[int(0.7*width), height], [int(0.6*width), int(0.6*height)], [int(0.55*width), int(0.4*height)]])
    cv2.polylines(img, [pts2], False, (255,255,255), 8)
    return img

def test_lane_detector_synthetic():
    img = create_synthetic_lane_image()
    ld = LaneDetector()
    res = ld.detect(img)
    assert isinstance(res, dict)
    assert "lane_detected" in res

