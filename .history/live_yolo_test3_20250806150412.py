from ultralytics import YOLO 
import cv2
import json
import os
import time
import math
import numpy as np
from collections import defaultdict

#Load YOLOv8 OBB model
model = YOLO("runs/obb/run_yolov8n_obb_0801252/weights/best.pt")

# Open live webcam
cap = cv2.VideoCapture(0)

# Hardcode resolution to 1920x1080
frame_width = 1920
frame_height = 1080
cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)

# Let camera warm up
time.sleep(0.5)
ret, frame = cap.read()
if not ret:
    raise RuntimeError("Failed to read from webcam.")

# Save camera config for downstream tools 
with open("camera_config.json", "w") as f:
    json.dump({"width": frame_width, "height": frame_height}, f)

# Define center line
center_line_x = frame_width // 2

# OpenCV display 
cv2.namedWindow("YOLOv8-OBB Live Detection", cv2.WINDOW_NORMAL)
cv2.resizeWindow("YOLOv8-OBB Live Detection", 1280, 720)

# JSON safe conversion helper
def convert_json_safe(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.float32, np.float64)):
        return float(o)
    if isinstance(o, (np.int32, np.int64)):
        return int(o)
    return o

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(frame, conf=0.5)
    detections = []

    if results[0].obb is not None:
        obb_boxes = results[0].obb

        for i in range(len(obb_boxes.xywhr)):
            cls_id = int(obb_boxes.cls[i])
            conf = float(obb_boxes.conf[i])
            box = obb_boxes.xyxyxyxy[i].cpu().numpy().reshape(4, 2)

            # Compute center of the box
            x = np.mean(box[:, 0])
            y = np.mean(box[:, 1])

            # Compare lengths of adjacent sides
            d01 = np.linalg.norm(box[0] - box[1])
            d12 = np.linalg.norm(box[1] - box[2])

            # Identify the short edge vector
            if d01 < d12:
                short_edge = box[1] - box[0]
            else:
                short_edge = box[2] - box[1]

            # === Exact angle relative to horizontal, in [-90, 90] ===
            angle_rad = math.atan2(short_edge[1], short_edge[0])  # dy, dx
            angle_deg = math.degrees(angle_rad)

            if angle_deg > 90:
                angle_deg -= 180
            elif angle_deg < -90:
                angle_deg += 180
            angle_deg = -angle_deg
            # Update width/height from real box dimensions
            w = min(d01, d12)
            h = max(d01, d12)

            label = results[0].names[cls_id]

            # Relabel if crossing center
            if label == "bare_chip" and x < center_line_x:
                label = "Bare Silicon Chip"
            if label == "bare_chip" and x > center_line_x:
                label = "Exfoliated Silicon Chip"
            if label == "mother_tape" and x < center_line_x:
                label = "Raw Crystal Carrier"
            if label == "mother_tape" and x < center_line_x:
                label = "Crystal On Tape"


            # Draw the rotated box
            cv2.polylines(frame, [box.astype(int)], isClosed=True, color=(0, 255, 0), thickness=2)

            # Draw label
            text = f"{label} {conf:.2f} angle={angle_deg:.1f}°"
            cv2.putText(frame, text, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            # Store detection
            detections.append({
                "class": label,
                "confidence": round(conf, 2),
                "x": round(x, 2),
                "y": round(y, 2),
                "w": round(w, 2),
                "h": round(h, 2),
                "angle_deg": round(-angle_deg, 2)
            })

    # Save detections safely
    with open("yolo_positions.json", "w") as f:
        json.dump(detections, f, indent=2, default=convert_json_safe)

    # Draw center line
    cv2.line(frame, (center_line_x, 0), (center_line_x, frame_height), (255, 0, 0), 2)

    # Display frame
    cv2.imshow("YOLOv8-OBB Live Detection", frame)

    # Resize to maintain aspect ratio
    window_width = cv2.getWindowImageRect("YOLOv8-OBB Live Detection")[2]
    window_height = cv2.getWindowImageRect("YOLOv8-OBB Live Detection")[3]
    scale_x = window_width / frame_width
    scale_y = window_height / frame_height
    scale = min(scale_x, scale_y)

    resized_frame = cv2.resize(frame, (int(frame_width * scale), int(frame_height * scale)))
    cv2.imshow("YOLOv8-OBB Live Detection", resized_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
