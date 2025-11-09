/**
 * api-client.js
 * Small helper to interact with backend APIs
 */
const API_BASE = "/api";

async function uploadVideo(file) {
  const form = new FormData();
  form.append("file", file);
  const resp = await fetch(`${API_BASE}/upload`, { method: "POST", body: form });
  return resp.json();
}

async function processFrameBase64(base64Img, options = { do_detection: true, do_lane: true }) {
  const payload = {
    image: base64Img,
    do_detection: options.do_detection,
    do_lane: options.do_lane
  };
  const resp = await fetch(`${API_BASE}/process-frame`, {
    method: "POST",
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
  return resp.json();
}

function streamProcessedVideo(fileId, onFrameUrl) {
  // returns fetch stream; but easier to embed as <img src="/api/process-video/${id}"> in the frontend
  const url = `${API_BASE}/process-video/${fileId}`;
  return url; // caller can set image.src = url
}

export { uploadVideo, processFrameBase64, streamProcessedVideo };

