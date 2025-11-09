/**
 * video-handler.js
 * Handles video uploading, webcam, and piping frames to backend for realtime processing.
 * Updated for smooth streaming and dynamic uploaded videos.
 */

import { uploadVideo, processFrameBase64 } from "./api-client.js";

const videoInput = document.getElementById("video-upload");
const uploadBtn = document.getElementById("upload-btn");
const webcamBtn = document.getElementById("webcam-btn");
const originalVideo = document.getElementById("original-video");
const processedImage = document.getElementById("processed-video");
const startBtn = document.getElementById("start-btn");
const stopBtn = document.getElementById("stop-btn");
const fpsDisplay = document.getElementById("fps");
const objCountDisplay = document.getElementById("obj-count");
const laneDetectedDisplay = document.getElementById("lane-detected");
const laneOffsetDisplay = document.getElementById("lane-offset");

let localStream = null;
let captureInterval = null;
let uploadedFileId = null;

// Initial button states
startBtn.disabled = true;
stopBtn.disabled = true;

// --- Upload video ---
uploadBtn.addEventListener("click", async () => {
  if (!videoInput.files || videoInput.files.length === 0) {
    alert("Please choose a video file first");
    return;
  }

  const file = videoInput.files[0];
  const result = await uploadVideo(file);

  if (result.file_id) {
    uploadedFileId = result.file_id;
    originalVideo.src = URL.createObjectURL(file);
    originalVideo.play();

    // Stream processed video dynamically using uploadedFileId
    const doDetection = document.getElementById("toggle-detection").checked;
    const doLane = document.getElementById("toggle-lane").checked;
    processedImage.src = `/api/uploads/${uploadedFileId}/stream?detection=${doDetection}&lane=${doLane}`;

    startBtn.disabled = false;
  } else {
    alert("Upload failed: " + (result.error || "unknown"));
  }
});

// --- Use webcam ---
webcamBtn.addEventListener("click", async () => {
  try {
    localStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    originalVideo.srcObject = localStream;
    originalVideo.play();
    startBtn.disabled = false;
  } catch (e) {
    alert("Failed to access webcam: " + e.message);
  }
});

// --- Start detection ---
startBtn.addEventListener("click", () => {
  const doDetection = document.getElementById("toggle-detection").checked;
  const doLane = document.getElementById("toggle-lane").checked;

  if (localStream) {
    const video = originalVideo;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 360;
    const ctx = canvas.getContext("2d");

    const fpsInterval = 50; // faster (~20 FPS)
    captureInterval = setInterval(async () => {
      try {
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        const b64 = canvas.toDataURL("image/jpeg");

        // Send frame to backend for processing
        const resp = await processFrameBase64(b64, { do_detection: doDetection, do_lane: doLane });

        if (resp.image) {
          processedImage.src = resp.image;

          // Update stats
          fpsDisplay.innerText = resp.fps?.toFixed(1) || "0";
          objCountDisplay.innerText = resp.detections?.length || 0;
          laneDetectedDisplay.innerText = resp.lane_info?.lane_detected ? "Yes" : "No";
          laneOffsetDisplay.innerText = resp.lane_info?.lane_center_offset?.toFixed(1) || "0";
        }
      } catch (e) {
        console.error("Frame processing error", e);
      }
    }, fpsInterval);

    startBtn.disabled = true;
    stopBtn.disabled = false;

  } else if (uploadedFileId) {
    // Stream uploaded video from backend
    processedImage.src = `/api/uploads/${uploadedFileId}/stream?detection=${doDetection}&lane=${doLane}`;
    startBtn.disabled = true;
    stopBtn.disabled = false;

  } else {
    alert("No video source selected.");
  }
});

// --- Stop detection ---
stopBtn.addEventListener("click", () => {
  if (captureInterval) {
    clearInterval(captureInterval);
    captureInterval = null;
  }
  if (localStream) {
    localStream.getTracks().forEach(t => t.stop());
    localStream = null;
    originalVideo.srcObject = null;
  }
  startBtn.disabled = false;
  stopBtn.disabled = true;
});
