"""
Enhanced Flask backend for Autonomous Vehicle System.
- YOLOv8 object detection + enhanced LaneDetector
- Streams processed video with overlays
- Supports dynamic uploaded videos
- Optimized for speed and smoothness
"""

from typing import Any, Optional
import os
import logging
from logging.handlers import RotatingFileHandler
from flask import Flask, jsonify, Response, request
import cv2
import time

from routes.upload_routes import upload_bp
from routes.detection_routes import detection_bp
from config import settings
from models.object_detector import ObjectDetector
from models.lane_detector import LaneDetector

# --- Initialize detectors ---
object_detector = ObjectDetector(device=settings.DEVICE)
lane_detector = LaneDetector()

# --- Helper: get uploaded file path ---
def get_uploaded_file_path(file_id: str) -> Optional[str]:
    for fname in os.listdir(settings.UPLOAD_FOLDER):
        if fname.startswith(file_id + "_"):
            return os.path.join(settings.UPLOAD_FOLDER, fname)
    return None

# --- Video streaming generator with FPS calculation & optimization ---
def generate_video(video_path: str, do_detection: bool = True, do_lane: bool = True, conf: float = None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video:", video_path)
        return

    prev_time = time.time()
    frame_count = 0
    skip_frames = 1  # increase to 2-3 for faster but slightly less smooth video

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        overlay = frame.copy()

        # Resize for faster detection
        h, w = frame.shape[:2]
        resize_scale = 0.5  # adjust for speed/detail tradeoff
        small_frame = cv2.resize(frame, (int(w * resize_scale), int(h * resize_scale)))

        # --- Lane detection ---
        if do_lane and frame_count % skip_frames == 0:
            lane_result = lane_detector.detect(small_frame)
            lane_overlay = cv2.resize(lane_result['overlay'], (w, h))
            overlay = cv2.addWeighted(frame, 0.7, lane_overlay, 0.8, 1)

        # --- Object detection ---
        if do_detection and frame_count % skip_frames == 0:
            if conf:
                object_detector.conf = conf
            detections = object_detector.predict(small_frame)
            for det in detections:
                x, y, w_box, h_box = map(int, [c / resize_scale for c in det["bbox"]])
                label = f"{det['class_name']} {det['confidence']:.2f} d={det['distance']:.1f}m"
                cv2.rectangle(overlay, (x, y), (x + w_box, y + h_box), (0, 0, 255), 2)
                cv2.putText(overlay, label, (x, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # --- FPS calculation ---
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time)
        prev_time = curr_time
        cv2.putText(overlay, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        # --- Encode frame for streaming ---
        ret, buffer = cv2.imencode('.jpg', overlay)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()

# --- Create Flask app ---
def create_app() -> Flask:
    app = Flask(__name__, static_folder=os.path.join(os.path.dirname(__file__), "..", "frontend"), static_url_path="/")
    app.config.from_object(settings)

    # --- Logging setup ---
    log_dir = os.path.join(os.path.dirname(__file__), "logs")
    os.makedirs(log_dir, exist_ok=True)
    handler = RotatingFileHandler(os.path.join(log_dir, "app.log"), maxBytes=5_000_000, backupCount=3)
    formatter = logging.Formatter("[%(asctime)s] %(levelname)s in %(module)s: %(message)s")
    handler.setFormatter(formatter)
    handler.setLevel(logging.DEBUG if settings.DEBUG else logging.INFO)
    app.logger.addHandler(handler)
    app.logger.setLevel(logging.DEBUG if settings.DEBUG else logging.INFO)

    # --- Blueprints ---
    app.register_blueprint(upload_bp, url_prefix="/api")
    app.register_blueprint(detection_bp, url_prefix="/api")

    # --- Status ---
    @app.route("/api/status", methods=["GET"])
    def status() -> Any:
        return jsonify({
            "status": "running",
            "model_loaded": os.path.exists(settings.YOLO_WEIGHTS_PATH),
            "backend": "flask",
            "debug": settings.DEBUG
        })

    # --- Serve frontend ---
    @app.route("/", methods=["GET"])
    def index():
        return app.send_static_file("index.html")

    # --- Video streaming with optional uploaded file ---
    @app.route("/video", methods=["GET"])
    def video_feed():
        file_id = request.args.get("file_id")  # optional uploaded video
        if file_id:
            video_path = get_uploaded_file_path(file_id)
            if not video_path:
                return jsonify({"error": "Uploaded video not found"}), 404
        else:
            video_path = os.path.join("uploads", "road.mp4")  # default test video

        do_detection = request.args.get("detection", "true").lower() == "true"
        do_lane = request.args.get("lane", "true").lower() == "true"
        conf = request.args.get("conf")
        conf_value = float(conf) if conf else None

        return Response(generate_video(video_path, do_detection, do_lane, conf_value),
                        mimetype='multipart/x-mixed-replace; boundary=frame')

    return app


# --- Main entrypoint ---
if __name__ == "__main__":
    app = create_app()
    app.logger.info("Starting Autonomous Vehicle System backend...")
    app.run(host=settings.HOST, port=settings.PORT, debug=settings.DEBUG)
