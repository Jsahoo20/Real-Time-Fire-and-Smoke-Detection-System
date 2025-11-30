import cv2
import torch
from ultralytics import YOLO
import time

# Camera
CAMERA_SOURCE = 0
MODEL_PATH = "C:/Users/jyoti/Downloads/fire/fireModel.pt"

print("Loading model...")
model = YOLO(MODEL_PATH)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print(f"Using device: {device}")

CONFIDENCE_THRESHOLD = 0.1
MULTI_FRAME_STABILITY = 5
frame_counter = 0
ENABLE_PREPROCESSING = True

cap = cv2.VideoCapture(CAMERA_SOURCE)
if not cap.isOpened():
    raise IOError(" Unable to open webcam.")

print(" Fire & Smoke Monitoring Started...")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Unable to capture frame.")
        break

    original_frame = frame.copy()  # SAME SIZE VIDEO

    # OPTIONAL PREPROCESSING
    if ENABLE_PREPROCESSING:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.equalizeHist(l)
        frame = cv2.merge((l, a, b))
        frame = cv2.cvtColor(frame, cv2.COLOR_LAB2BGR)

    # YOLO inference (NO RESIZE)
    results = model(frame, verbose=False)[0]
    hazard_detected = False

    for box in results.boxes:
        conf = float(box.conf.cpu())
        if conf < CONFIDENCE_THRESHOLD:
            continue

        cls_id = int(box.cls.cpu())
        cls_name = model.names[cls_id].lower()

        if cls_name not in ["fire", "smoke"]:
            continue

        hazard_detected = True

        x1, y1, x2, y2 = map(int, box.xyxy.cpu().numpy()[0])
        label = f"{cls_name.upper()} {conf:.2f}"

        cv2.rectangle(original_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(original_frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # MULTI-FRAME CONFIRMATION
    if hazard_detected:
        frame_counter += 1
    else:
        frame_counter = 0

    if frame_counter >= MULTI_FRAME_STABILITY:
        cv2.rectangle(original_frame, (20, 20), (620, 100), (0, 0, 255), -1)
        cv2.putText(original_frame, " ALERT: FIRE/SMOKE DETECTED! ",
                    (40, 75), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (255, 255, 255), 3)

    cv2.imshow("Fire & Smoke Detection (Webcam)", original_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("Monitoring stopped.")
