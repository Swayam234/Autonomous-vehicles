from ultralytics import YOLO
import cv2

# Load YOLOv8 model
model = YOLO("../models/yolov8n.pt")

# Path to your test video
video_path = "uploads/road.mp4"

# Open video capture
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video:", video_path)
    exit()

# Optional: get video dimensions
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLOv8 detection on the frame
    results = model.predict(frame, verbose=False)

    # Draw bounding boxes
    output_frame = results[0].plot()  # frame with boxes and labels

    # Display the frame
    cv2.imshow("YOLOv8 Road Detection", output_frame)

    # Press 'q' to quit early
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
