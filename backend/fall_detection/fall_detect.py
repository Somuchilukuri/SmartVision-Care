import os
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "fall_detector.pt")

if os.path.exists(MODEL_PATH):
    print("Using custom fall detector model...")
    model = YOLO(MODEL_PATH)
else:
    print("Custom model not found. Using built-in YOLOv8n model...")
    model = YOLO("yolov8n.pt")  # detects persons

def detect_falls(frame):
    results = model(frame)[0]
    fall_detected = False

    for box in results.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])

        if cls == 0 and conf > 0.4:  # person detected
            x1, y1, x2, y2 = box.xyxy[0]
            width = x2 - x1
            height = y2 - y1
            ratio = height / (width + 1e-6)

            # TRUE FALL → person lying horizontally (width > height)
            if ratio < 0.7:
                fall_detected = True

    return fall_detected
