import cv2
import torch
import torch.nn as nn
from PIL import Image
from ultralytics import YOLO
from torchvision import transforms, models
import timm
import time

# =========================
# 1. Paths
# =========================
yolo_model_path = "models/best.pt"
emotion_model_path = "models/best_mobilenetv3_rafdb_kaggle.pth"

# =========================
# 2. Device
# =========================
print(torch.backends.mps.is_available())
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)

# =========================
# 3. Load YOLO face detector
# =========================
yolo_model = YOLO(yolo_model_path)
print("YOLO model loaded.")

# =========================
# 4. Load emotion classifier
# =========================
model_name = "mobilenetv3_large_100"
num_classes = 7

emotion_model = timm.create_model(
    model_name,
    pretrained=False,
    num_classes=num_classes
)

checkpoint = torch.load(emotion_model_path, map_location=device)
emotion_model.load_state_dict(checkpoint["state_dict"])

emotion_model = emotion_model.to(device)
emotion_model.eval()

print("Emotion classification model loaded.")

# =========================
# 5. Label map
# =========================
emotion_labels = [
    "surprise",
    "fear",
    "disgust",
    "happy",
    "sad",
    "anger",
    "neutral"
]

# =========================
# 6. Transform
# =========================
emotion_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

latest_probs = [0]*7
@torch.no_grad()
def classify_emotion(face_bgr):
    global latest_probs

    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_pil = Image.fromarray(face_rgb)

    x = emotion_transform(face_pil).unsqueeze(0).to(device)
    logits = emotion_model(x)
    probs = torch.softmax(logits, dim=1)
    latest_probs = probs.tolist()

    pred_idx = torch.argmax(probs, dim=1).item()
    pred_conf = probs[0, pred_idx].item()

    return emotion_labels[pred_idx], pred_conf

# =========================
# 7. Open webcam
# =========================
cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not cap.isOpened():
    raise ValueError("Không mở được webcam")

# Có thể set kích thước nếu muốn
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Webcam started. Nhấn 'q' để thoát.")

# =========================
# 8. Real-time inference loop
# =========================
frame_count = 0
last_detections = []

while True:
    ret, frame = cap.read()
    if not ret:
        break


    frame = cv2.flip(frame, 1)
    frame_count += 1

    # Chỉ infer mỗi 3 frame
    if frame_count % 2 == 0:
        start_total = time.time()
        original_frame = frame.copy()
        current_detections = []

        start_yolo = time.time()
        results = yolo_model(frame, verbose=False)
        result = results[0]
        end_yolo = time.time()

        if result.boxes is not None and len(result.boxes) > 0:
            best_box = None
            best_face = None
            best_area = 0
            best_conf = 0
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                det_conf = float(box.conf[0].cpu().numpy())

                h, w = frame.shape[:2]

                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                if x2 <= x1 or y2 <= y1 or det_conf < 0.5:
                    continue

                face_crop = original_frame[y1:y2, x1:x2]
                if face_crop.size == 0:
                    continue
                fh, fw = face_crop.shape[:2]
                if fh * fw > best_area:
                    best_area = fh * fw
                    best_face = face_crop
                    best_box = (x1, y1, x2, y2)
                    best_conf = det_conf

            start_cls = time.time()
            emotion_label, emotion_conf = classify_emotion(best_face)
            end_cls = time.time()

            current_detections.append({
                "bbox": best_box,
                "det_conf": best_conf,
                "emotion_label": emotion_label,
                "emotion_conf": emotion_conf
            })

        last_detections = current_detections
        end_total = time.time()

        print("Frame ---")
        print(f"YOLO: {end_yolo - start_yolo:.4f}s")
        print(f"CLS : {end_cls - start_cls:.4f}s")
        print(f"ALL : {end_total - start_total:.4f}s")

    # Vẽ lại kết quả cũ lên các frame không infer
    for det in last_detections:
        x1, y1, x2, y2 = det["bbox"]
        text = f'{det["emotion_label"]} | d:{det["det_conf"]:.2f} c:{det["emotion_conf"]:.2f}'

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, text, (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Face Detection + Emotion", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# =========================
# 9. Cleanup
# =========================
cap.release()
cv2.destroyAllWindows()