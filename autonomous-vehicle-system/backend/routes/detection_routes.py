"""
API endpoints for detection and processing frames.
- POST /api/detect-objects
- POST /api/detect-lanes
- POST /api/process-frame
- GET /api/process-video/<file_id>
"""
from typing import Any, Dict, List
import os
import io
import base64
import logging
from flask import Blueprint, request, jsonify, current_app, Response, send_file

import cv2
import numpy as np

from config import settings
from models.object_detector import ObjectDetector
from models.lane_detector import LaneDetector
from utils.video_processor import VideoProcessor
from utils.image_utils import resize_frame

detection_bp = Blueprint("detection_bp", __name__)
logger = logging.getLogger(__name__)

# Initialize detectors once (attempt)
try:
    detector = ObjectDetector(device="cpu", class_filter=["car", "truck", "person", "traffic light", "stop sign"])
except Exception:
    detector = None

try:
    lane_detector = LaneDetector()
except Exception:
    lane_detector = None

processor = VideoProcessor(detector=detector, lane_detector=lane_detector)

def _read_image_from_request() -> np.ndarray:
    """
    Helper: Accepts either multipart file 'image' or JSON base64 'image' field.
    Returns BGR numpy array.
    """
    if 'image' in request.files:
        file = request.files['image']
        in_memory = file.read()
        arr = np.frombuffer(in_memory, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Failed to decode uploaded image")
        return img
    else:
        data = request.get_json(silent=True) or {}
        b64 = data.get("image", None)
        if not b64:
            raise ValueError("No image provided")
        header_removed = b64.split(",")[-1]
        img_bytes = base64.b64decode(header_removed)
        arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Failed to decode base64 image")
        return img

@detection_bp.route("/detect-objects", methods=["POST"])
def detect_objects() -> Any:
    """
    POST /api/detect-objects
    Accepts image (multipart 'image' or JSON base64 string).
    Returns list of detections in JSON.
    """
    try:
        img = _read_image_from_request()
        img = resize_frame(img)
        if detector is None:
            return jsonify({"error": "Object detector not available on server"}), 500
        detections = detector.predict(img)
        return jsonify({"detections": detections}), 200
    except Exception as e:
        logger.exception("detect_objects error: %s", e)
        return jsonify({"error": str(e)}), 400

@detection_bp.route("/detect-lanes", methods=["POST"])
def detect_lanes() -> Any:
    """
    POST /api/detect-lanes
    Accepts image (multipart 'image' or JSON base64 string).
    Returns lane info and base64-encoded overlay image.
    """
    try:
        img = _read_image_from_request()
        img = resize_frame(img)
        if lane_detector is None:
            return jsonify({"error": "Lane detector not available"}), 500
        info = lane_detector.detect(img)
        # encode overlay for display
        _, encoded = cv2.imencode('.jpg', info["overlay"])
        b64 = base64.b64encode(encoded.tobytes()).decode('utf-8')
        return jsonify({
            "lane_info": {
                "lane_detected": info["lane_detected"],
                "lane_center_offset": info["lane_center_offset"]
            },
            "overlay_image": f"data:image/jpg;base64,{b64}"
        }), 200
    except Exception as e:
        logger.exception("detect_lanes error: %s", e)
        return jsonify({"error": str(e)}), 400

@detection_bp.route("/process-frame", methods=["POST"])
def process_frame() -> Any:
    """
    POST /api/process-frame
    Accepts single image (multipart 'image' or JSON b64) and optional flags:
    { "do_detection": true, "do_lane": true }
    Returns processed base64 image plus metadata.
    """
    try:
        payload = request.get_json(silent=True) or {}
        do_detection = bool(payload.get("do_detection", True))
        do_lane = bool(payload.get("do_lane", True))

        # If image is sent as form-data, _read_image_from_request will still work
        img = _read_image_from_request()
        result = processor.process_frame(img, do_detection=do_detection, do_lane=do_lane)
        _, encoded = cv2.imencode('.jpg', result["processed_frame"])
        b64 = base64.b64encode(encoded.tobytes()).decode('utf-8')
        return jsonify({
            "image": f"data:image/jpg;base64,{b64}",
            "detections": result["detections"],
            "lane_info": {
                "lane_detected": result["lane_info"].get("lane_detected", False),
                "lane_center_offset": result["lane_info"].get("lane_center_offset", 0.0)
            },
            "fps": result["fps"],
            "time_elapsed": result["time_elapsed"]
        })
    except Exception as e:
        logger.exception("process_frame error: %s", e)
        return jsonify({"error": str(e)}), 400

@detection_bp.route("/process-video/<file_id>", methods=["GET"])
def process_video(file_id: str) -> Any:
    """
    GET /api/process-video/<file_id>
    Streams processed multipart JPEG frames for the uploaded video with id.
    Query params: do_detection (bool), do_lane (bool)
    """
    try:
        # find file by id
        upload_folder = settings.UPLOAD_FOLDER
        found = None
        for fname in os.listdir(upload_folder):
            if fname.startswith(file_id + "_"):
                found = os.path.join(upload_folder, fname)
                break
        if not found:
            return jsonify({"error": "File not found"}), 404

        do_detection = request.args.get("do_detection", "true").lower() == "true"
        do_lane = request.args.get("do_lane", "true").lower() == "true"

        return Response(processor.stream_video(found, do_detection=do_detection, do_lane=do_lane),
                        mimetype='multipart/x-mixed-replace; boundary=frame')
    except Exception as e:
        logger.exception("process_video error: %s", e)
        return jsonify({"error": str(e)}), 500

