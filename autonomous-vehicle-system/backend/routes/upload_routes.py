"""
Routes for file upload and management.
"""
from typing import Any
import os
import uuid
import logging

from flask import Blueprint, request, jsonify, send_file, Response

from werkzeug.utils import secure_filename

from config import settings
from utils.image_utils import allowed_file

upload_bp = Blueprint("upload_bp", __name__)
logger = logging.getLogger(__name__)

@upload_bp.route("/upload", methods=["POST"])
def upload_file() -> Any:
    """
    POST /api/upload
    Accepts a single video file (multipart/form-data, field name 'file') and saves it under uploads/.
    Returns a unique file_id and the saved filename/path.
    """
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    filename = secure_filename(file.filename)
    if not allowed_file(filename):
        return jsonify({"error": f"Unsupported file type: {filename}"}), 400

    # generate unique id
    file_id = uuid.uuid4().hex
    save_name = f"{file_id}_{filename}"
    save_path = os.path.join(settings.UPLOAD_FOLDER, save_name)
    try:
        file.save(save_path)
        logger.info("Saved uploaded file to %s", save_path)
        return jsonify({
            "file_id": file_id,
            "filename": filename,
            "path": save_path
        }), 201
    except Exception as e:
        logger.exception("Failed to save uploaded file: %s", e)
        return jsonify({"error": "Failed to save file"}), 500

@upload_bp.route("/uploads/<file_id>", methods=["GET"])
def get_upload(file_id: str) -> Any:
    """
    Retrieve info about uploaded files by file_id.
    Returns filename and path.
    """
    for fname in os.listdir(settings.UPLOAD_FOLDER):
        if fname.startswith(file_id + "_"):
            return jsonify({
                "file_id": file_id,
                "filename": fname.split("_", 1)[1],
                "path": os.path.join(settings.UPLOAD_FOLDER, fname)
            })
    return jsonify({"error": "File not found"}), 404

@upload_bp.route("/uploads/<file_id>/stream", methods=["GET"])
def stream_uploaded_video(file_id: str) -> Any:
    """
    Stream uploaded video dynamically for processed panel.
    Usage: /api/uploads/<file_id>/stream?detection=true&lane=true
    """
    # find the file
    file_path = None
    for fname in os.listdir(settings.UPLOAD_FOLDER):
        if fname.startswith(file_id + "_"):
            file_path = os.path.join(settings.UPLOAD_FOLDER, fname)
            break

    if not file_path or not os.path.exists(file_path):
        return jsonify({"error": "File not found"}), 404

    # import generate_video dynamically
    from app import generate_video
    do_detection = request.args.get("detection", "true").lower() == "true"
    do_lane = request.args.get("lane", "true").lower() == "true"
    conf = request.args.get("conf")
    conf_value = float(conf) if conf else None

    return Response(
        generate_video(file_path, do_detection=do_detection, do_lane=do_lane, conf=conf_value),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )
