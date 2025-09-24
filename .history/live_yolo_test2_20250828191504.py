from ultralytics import YOLO
import cv2
import json
import os
import time
import math
import numpy as np
import tempfile
import shutil

# =======================
# Config toggles
# =======================
MODEL_PATH     = "runs/obb/run_yolov8n_obb_0801252/weights/best.pt"
FRAME_WIDTH    = 1920
FRAME_HEIGHT   = 1080
WINDOW_W       = 1920
WINDOW_H       = 1080
CONF_THRESH    = 0.5

LOG_PER_FRAME  = True      # save frame_detections/frame_00000.json
WRITE_LATEST   = True      # update yolo_positions.json for simulator
INCLUDE_POLY   = True      # add xyxyxyxy polygon to each detection
RELABEL_SPLIT  = True      # rename classes across center line
FORCE_RESIZE   = True      # force frame to 1920x1080 before inference
DRAW_OVERLAYS  = True      # draw boxes/labels/center line

LATEST_FILE    = "yolo_positions.json"
PER_FRAME_DIR  = "frame_detections"
CAMERA_JSON    = "camera_config.json"

# =======================
# Utilities
# =======================
def json_safe(o):
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (np.float32, np.float64)): return float(o)
    if isinstance(o, (np.int32, np.int64)):     return int(o)
    return o

def atomic_write_json(path, data):
    # Write JSON atomically to avoid partial reads by the simulator
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d if d else None, suffix=".tmp", text=True)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2, default=json_safe)
        shutil.move(tmp, path)
    except Exception:
        try:
            os.remove(tmp)
        except Exception:
            pass
        raise

# =======================
# Init
# =======================
model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

time.sleep(0.5)
ret, frame = cap.read()
if not ret:
    raise RuntimeError("Failed to read from webcam.")

# Persist camera config
atomic_write_json(CAMERA_JSON, {"width": FRAME_WIDTH, "height": FRAME_HEIGHT})

center_line_x = FRAME_WIDTH // 2
if LOG_PER_FRAME:
    os.makedirs(PER_FRAME_DIR, exist_ok=True)
frame_count = 0

cv2.namedWindow("YOLOv8-OBB Live Detection", cv2.WINDOW_NORMAL)
cv2.resizeWindow("YOLOv8-OBB Live Detection", WINDOW_W, WINDOW_H)

# =======================
# Main loop
# =======================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    if FORCE_RESIZE:
        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

    results = model.predict(frame, conf=CONF_THRESH, verbose=False)
    detections = []

    if results and results[0].obb is not None:
        obb = results[0].obb
        names = results[0].names

        for i in range(len(obb.xywhr)):
            cls_id = int(obb.cls[i])
            conf   = float(obb.conf[i])

            # 4-point polygon (rotated box)
            box = obb.xyxyxyxy[i].cpu().numpy().reshape(4, 2)

            # Center
            x = float(np.mean(box[:, 0]))
            y = float(np.mean(box[:, 1]))

            # Side lengths
            d01 = float(np.linalg.norm(box[0] - box[1]))
            d12 = float(np.linalg.norm(box[1] - box[2]))

            # Short edge -> angle wrt horizontal
            short_edge = box[1] - box[0] if d01 < d12 else box[2] - box[1]
            angle_rad  = math.atan2(float(short_edge[1]), float(short_edge[0]))
            angle_deg  = math.degrees(angle_rad)

            # Normalize to [-90, 90] and match your sign convention
            if angle_deg > 90:
                angle_deg -= 180
            elif angle_deg < -90:
                angle_deg += 180
            angle_deg = -angle_deg

            # width/height from side lengths
            w = min(d01, d12)
            h = max(d01, d12)

            # Label + optional relabel across center line
            label = names[cls_id]
            if RELABEL_SPLIT:
                if label == "bare_chip" and x < center_line_x:
                    label = "Bare Silicon Chip"
                elif label == "bare_chip" and x > center_line_x:
                    label = "Exfoliated Silicon Chip"
                elif label == "mother_tape" and x < center_line_x:
                    label = "Raw Crystal Carrier"
                elif label == "mother_tape" and x > center_line_x:
                    label = "Crystal On Tape"

            # Draw overlays
            if DRAW_OVERLAYS:
                cv2.polylines(frame, [box.astype(int)], isClosed=True, color=(0, 255, 0), thickness=2)
                text = f"{label} {conf:.2f} angle={angle_deg:.1f}°"
                cv2.putText(frame, text, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            det = {
                "class": label,
                "confidence": round(conf, 2),
                "x": round(x, 2),
                "y": round(y, 2),
                "w": round(w, 2),
                "h": round(h, 2),
                "angle_deg": round(angle_deg, 2),
            }
            if INCLUDE_POLY:
                det["xyxyxyxy"] = box.flatten().tolist()

            detections.append(det)

    # Write per-frame
    if LOG_PER_FRAME:
        atomic_write_json(f"{PER_FRAME_DIR}/frame_{frame_count:05}.json", detections)

    # Write latest for simulator
    if WRITE_LATEST:
        atomic_write_json(LATEST_FILE, detections)

    # Center line
    if DRAW_OVERLAYS:
        cv2.line(frame, (center_line_x, 0), (center_line_x, FRAME_HEIGHT), (255, 0, 0), 2)

    # Display fit to window
    win_w = cv2.getWindowImageRect("YOLOv8-OBB Live Detection")[2]
    win_h = cv2.getWindowImageRect("YOLOv8-OBB Live Detection")[3]
    scale = min(win_w / FRAME_WIDTH, win_h / FRAME_HEIGHT)
    resized = cv2.resize(frame, (int(FRAME_WIDTH * scale), int(FRAME_HEIGHT * scale)))
    cv2.imshow("YOLOv8-OBB Live Detection", resized)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    frame_count += 1

cap.release()
cv2.destroyAllWindows()
