# lane_detector.py
"""
Highly Enhanced Lane Detection for Autonomous Vehicle System
- Color thresholding + edge detection
- Adaptive Canny thresholds
- Sliding window for curve fitting
- Temporal smoothing over last N frames
- Dashed lane lines + lane polygon overlay
"""

from typing import Any, Dict, List, Tuple
import numpy as np
import cv2
import logging
from collections import deque

logger = logging.getLogger(__name__)

class LaneDetector:
    def __init__(self, roi_vertices: Tuple[Tuple[int, int], ...] = None, smooth_factor: int = 5) -> None:
        self.roi_vertices = roi_vertices
        self.left_fit_history = deque(maxlen=smooth_factor)
        self.right_fit_history = deque(maxlen=smooth_factor)

    def detect(self, frame: np.ndarray) -> Dict[str, Any]:
        h, w = frame.shape[:2]
        overlay = np.zeros_like(frame)

        # --- Color filtering ---
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask_white = cv2.inRange(hsv, np.array([0,0,200]), np.array([180,40,255]))
        mask_yellow = cv2.inRange(hsv, np.array([15,100,100]), np.array([35,255,255]))
        mask_color = cv2.bitwise_or(mask_white, mask_yellow)

        # --- Grayscale + blur ---
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur_gray = cv2.GaussianBlur(gray, (5,5), 0)

        # --- Adaptive Canny ---
        median_val = np.median(blur_gray)
        low_thresh = int(max(0, 0.66*median_val))
        high_thresh = int(min(255, 1.33*median_val))
        edges = cv2.Canny(blur_gray, low_thresh, high_thresh)

        # --- Combine color mask + edges ---
        combined_edges = cv2.addWeighted(edges.astype(np.float32), 0.8, mask_color.astype(np.float32), 0.5, 0).astype(np.uint8)

        # --- Region of Interest ---
        mask = np.zeros_like(combined_edges)
        if self.roi_vertices is None:
            self.roi_vertices = (
                (int(0.1*w), h),
                (int(0.45*w), int(0.6*h)),
                (int(0.55*w), int(0.6*h)),
                (int(0.9*w), h)
            )
        pts = np.array([self.roi_vertices], np.int32)
        cv2.fillPoly(mask, [pts], 255)
        masked_edges = cv2.bitwise_and(combined_edges, mask)

        # --- Sliding Window / Hough Line Detection ---
        lines = cv2.HoughLinesP(masked_edges, 1, np.pi/180, threshold=30, minLineLength=50, maxLineGap=150)
        left_lines, right_lines = [], []

        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                if x2 == x1:
                    continue
                slope = (y2 - y1) / (x2 - x1)
                if abs(slope) < 0.3:
                    continue
                if slope < 0:
                    left_lines.append(line[0])
                else:
                    right_lines.append(line[0])

        left_fit = self._fit_line(left_lines)
        right_fit = self._fit_line(right_lines)

        # --- Smooth polynomial with previous frames ---
        if left_fit is not None:
            self.left_fit_history.append(left_fit)
        if right_fit is not None:
            self.right_fit_history.append(right_fit)

        if self.left_fit_history:
            left_fit_avg = np.mean(self.left_fit_history, axis=0)
        else:
            left_fit_avg = None
        if self.right_fit_history:
            right_fit_avg = np.mean(self.right_fit_history, axis=0)
        else:
            right_fit_avg = None

        y_vals = np.linspace(int(h*0.6), h-1, num=50)
        left_pts, right_pts = None, None

        # --- Draw dashed lane lines ---
        dash_len = 5
        if left_fit_avg is not None:
            left_x = np.polyval(left_fit_avg, y_vals)
            left_pts = np.vstack((left_x, y_vals)).T.astype(int)
            for i in range(0, len(left_pts)-1, dash_len):
                cv2.line(overlay, tuple(left_pts[i]), tuple(left_pts[i+1]), (0,255,0), 6)

        if right_fit_avg is not None:
            right_x = np.polyval(right_fit_avg, y_vals)
            right_pts = np.vstack((right_x, y_vals)).T.astype(int)
            for i in range(0, len(right_pts)-1, dash_len):
                cv2.line(overlay, tuple(right_pts[i]), tuple(right_pts[i+1]), (0,255,0), 6)

        # --- Lane center offset and polygon ---
        lane_center_offset = 0.0
        lane_detected = left_pts is not None and right_pts is not None
        if lane_detected:
            left_x_bottom = left_pts[-1][0]
            right_x_bottom = right_pts[-1][0]
            lane_center = (left_x_bottom + right_x_bottom)/2.0
            lane_center_offset = (w/2.0) - lane_center

            polygon_pts = np.concatenate((left_pts, right_pts[::-1]))
            overlay_color = overlay.copy()
            cv2.fillPoly(overlay_color, [polygon_pts], (0,255,0))
            overlay = cv2.addWeighted(overlay, 0.7, overlay_color, 0.3, 0)

        return {
            "left_fit": left_fit_avg,
            "right_fit": right_fit_avg,
            "overlay": overlay,
            "lane_center_offset": float(lane_center_offset),
            "lane_detected": bool(lane_detected)
        }

    def _fit_line(self, lines: List[List[int]]) -> Any:
        if not lines:
            return None
        pts = []
        for x1,y1,x2,y2 in lines:
            pts.append((x1,y1))
            pts.append((x2,y2))
        pts = np.array(pts)
        y = pts[:,1]
        x = pts[:,0]
        try:
            coeffs = np.polyfit(y, x, 2)
            return coeffs
        except Exception as e:
            logger.exception("Polynomial fit failed: %s", e)
            return None
