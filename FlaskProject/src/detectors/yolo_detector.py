from ultralytics import YOLO
import cv2
import numpy as np
import os
import warnings

# Prefer a local face-specific model if it's present and looks valid.
# If the file is missing or clearly corrupted (very small), fall back to
# the official 'yolov8n' model which will be downloaded by ultralytics.
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'yolov8n-face.pt')

def _load_yolo_model():
    if os.path.exists(MODEL_PATH):
        try:
            size = os.path.getsize(MODEL_PATH)
        except Exception:
            size = 0
        if size and size > 100_000:  # 100 KB threshold
            try:
                return YOLO(MODEL_PATH)
            except Exception as e:
                warnings.warn(f"Failed loading local model '{MODEL_PATH}': {e}\nFalling back to 'yolov8n'.")
        else:
            warnings.warn(f"Local model '{MODEL_PATH}' missing or too small ({size} bytes). Falling back to 'yolov8n'.")
    else:
        warnings.warn(f"Local model '{MODEL_PATH}' not found. Falling back to 'yolov8n'.")
    # fallback to the official small model (will be downloaded by ultralytics)
    return YOLO('yolov8n')


yolo = _load_yolo_model()

def detect_face(img_rgb):
    # img_rgb: numpy RGB HxWx3
    results = yolo.predict(img_rgb, verbose=False)
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return None

    # collect (x1,y1,x2,y2,score)
    xyxy = boxes.xyxy.cpu().numpy().astype(int)
    scores = boxes.conf.cpu().numpy()

    H, W = img_rgb.shape[:2]
    candidates = []
    for (x1,y1,x2,y2), s in zip(xyxy, scores):
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)
        area = w * h
        # ignore tiny boxes
        if area < 0.01 * (W*H):
            continue
        # aspect ratio check: prefer near-square boxes
        ar = w / float(h)
        ar_score = 1.0 - abs(ar - 1.0)  # closer to 1 is better
        # final score combines model confidence and aspect ratio
        final_score = float(s) * 0.8 + ar_score * 0.2
        candidates.append((final_score, s, (x1,y1,x2,y2)))

    if not candidates:
        return None

    candidates.sort(reverse=True, key=lambda x: x[0])
    _, best_conf, (x1,y1,x2,y2) = candidates[0]
    # clamp coordinates
    x1 = max(0, x1); y1 = max(0, y1); x2 = min(W, x2); y2 = min(H, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    face = img_rgb[y1:y2, x1:x2]
    try:
        face = cv2.resize(face, (160,160))
    except Exception:
        return None
    return face


def detect_faces_with_boxes(img_rgb):
    """Return list of (x1,y1,x2,y2,score) for all detected boxes (RGB image)."""
    results = yolo.predict(img_rgb, verbose=False)
    boxes = results[0].boxes
    out = []
    if boxes is None or len(boxes) == 0:
        return out
    xyxy = boxes.xyxy.cpu().numpy().astype(int)
    scores = boxes.conf.cpu().numpy()
    for (x1,y1,x2,y2), s in zip(xyxy, scores):
        out.append((int(x1), int(y1), int(x2), int(y2), float(s)))
    return out
