import cv2
import numpy as np

# Path to video
video_path = "uploads/road.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video")
    exit()

# Function to process each frame
def detect_lanes(frame):
    # 1. Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # 2. Apply Gaussian blur
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    
    # 3. Use Canny edge detector
    edges = cv2.Canny(blur, 50, 150)
    
    # 4. Define a region of interest (polygon mask)
    height, width = edges.shape
    mask = np.zeros_like(edges)
    polygon = np.array([[
        (0, height),
        (width, height),
        (width, int(height*0.6)),
        (0, int(height*0.6))
    ]], np.int32)
    cv2.fillPoly(mask, polygon, 255)
    masked_edges = cv2.bitwise_and(edges, mask)
    
    # 5. Use HoughLines to detect lines
    lines = cv2.HoughLinesP(masked_edges, 1, np.pi/180, 50, minLineLength=50, maxLineGap=150)
    
    # 6. Draw lines on a blank image
    line_image = np.zeros_like(frame)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(line_image, (x1,y1), (x2,y2), (0,255,0), 5)
    
    # 7. Combine original frame with line image
    combo = cv2.addWeighted(frame, 0.8, line_image, 1, 1)
    return combo

# Process video frames
while True:
    ret, frame = cap.read()
    if not ret:
        break

    lane_frame = detect_lanes(frame)
    
    cv2.imshow("Lane Detection", lane_frame)
    
    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
