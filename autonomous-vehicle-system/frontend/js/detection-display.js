/**
 * detection-display.js
 * Small helper to update UI elements for detection stats
 */
document.getElementById("conf-slider").addEventListener("input", (e) => {
  const v = e.target.value;
  // Could call API to update confidence globally; for now, just display
  document.getElementById("conf-slider").title = `Confidence threshold: ${v}`;
});

