"""
Video frame processing pipeline combining object detection and lane detection.
Supports single-frame processing and streaming.
"""

from typing import Any, Dict, Generator, Optional, Tuple, List
import time
import cv2
import numpy as np
import logging

from models.object_detector import ObjectDetector
from models.lane_detector import LaneDetector
from utils.image_utils import resize_frame
from utils.visualization import draw_detections, overlay_lane

logger = logging.getLogger(__name__)

class VideoProcessor:
    def __init__(self, detector: Optional[ObjectDetector] = None, lane_detector: Optional[LaneDetector] = None):
        self.detector = detector
        self.lane_detector = lane_detector

    def process_frame(self, frame: np.ndarray, do_detection: bool = True, do_lane: bool = True) -> Dict[str, Any]:
        """
        Process a single frame: detection + lane detection + visualization.
        Returns result dict including processed_frame (BGR), raw detections, lane info, and timing.
        """
        start = time.time()
        frame_resized = resize_frame(frame)
        detections = []
        lane_info = {}

        if do_detection and self.detector:
            try:
                detections = self.detector.predict(frame_resized)
            except Exception as e:
                logger.exception("Object detection failed: %s", e)

        processed = frame_resized.copy()

        if do_lane and self.lane_detector:
            try:
                lane_info = self.lane_detector.detect(frame_resized)
                overlay = lane_info.get("overlay")
                if overlay is not None:
                    processed = overlay_lane(processed, overlay)
            except Exception as e:
                logger.exception("Lane detection failed: %s", e)

        # Draw detection boxes on processed frame
        processed = draw_detections(processed, detections)

        elapsed = time.time() - start
        fps = 1.0 / elapsed if elapsed > 0 else 0.0

        return {
            "processed_frame": processed,
            "detections": detections,
            "lane_info": lane_info,
            "time_elapsed": elapsed,
            "fps": fps
        }

    def stream_video(self, video_path: str, do_detection: bool = True, do_lane: bool = True) -> Generator[bytes, None, None]:
        """
        Generator that yields multipart JPEG frames for streaming to frontend.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error("Failed to open video: %s", video_path)
            raise RuntimeError("Failed to open uploaded video")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                result = self.process_frame(frame, do_detection=do_detection, do_lane=do_lane)
                # encode to JPEG
                ret2, jpeg = cv2.imencode('.jpg', result["processed_frame"])
                if not ret2:
                    logger.debug("Failed to encode frame to JPEG")
                    continue
                frame_bytes = jpeg.tobytes()
                # yield multipart frame
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        finally:
            cap.release()

