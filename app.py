import cv2
import torch
import torch.nn as nn
from PIL import Image
from ultralytics import YOLO
from torchvision import transforms, models
import timm
import time
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, JSONResponse
import threading

app = FastAPI()
from fastapi.middleware.cors import CORSMiddleware
camera_lock = threading.Lock()
camera_started = False
cap = None
generator_active = False
last_stop_time = 0

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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

latest_probs = [[0]*7]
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
def start_camera():
    global cap, camera_started, latest_probs, generator_active, last_stop_time

    # Wait for previous generator to fully stop
    elapsed = time.time() - last_stop_time
    if elapsed < 1.5:
        time.sleep(1.5 - elapsed)
    
    with camera_lock:
        if cap is not None:
            try:
                cap.release()
            except:
                pass
        cap = cv2.VideoCapture(0)
        camera_started = True
        generator_active = False
        latest_probs = [[0]*7]


def stop_camera():
    global cap, camera_started, latest_probs, last_stop_time

    camera_started = False
    latest_probs = [[0]*7]
    last_stop_time = time.time()

    with camera_lock:
        if cap is not None:
            try:
                cap.release()
            except:
                pass
            cap = None


@app.post("/start_camera")
def start_camera_api():
    start_camera()
    return {"message": "Camera started"}


@app.post("/stop_camera")
def stop_camera_api():
    stop_camera()
    return {"message": "Camera stopped"}

# =========================
# 8. Real-time inference loop
# =========================
def generate_frames():
    global latest_probs, cap, camera_started, generator_active

    generator_active = True
    frame_count = 0
    last_detections = []

    try:
        while camera_started:
            try:
                with camera_lock:
                    if cap is None:
                        break
                    success, frame = cap.read()
                
                if not success:
                    time.sleep(0.05)
                    continue

                frame = cv2.flip(frame, 1)
                frame_count += 1

                if frame_count % 3 == 0:
                    original_frame = frame.copy()
                    current_detections = []

                    results = yolo_model(frame, verbose=False)
                    result = results[0]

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
                                latest_probs = [[0] * 7]
                                continue

                            face_crop = original_frame[y1:y2, x1:x2]
                            if face_crop.size == 0:
                                latest_probs = [[0] * 7]
                                continue

                            fh, fw = face_crop.shape[:2]
                            if fh * fw > best_area:
                                best_area = fh * fw
                                best_face = face_crop
                                best_box = (x1, y1, x2, y2)
                                best_conf = det_conf

                        if best_face is not None and best_box is not None:
                            emotion_label, emotion_conf = classify_emotion(best_face)

                            current_detections.append({
                                "bbox": best_box,
                                "det_conf": best_conf,
                                "emotion_label": emotion_label,
                                "emotion_conf": emotion_conf
                            })

                        else:
                            latest_probs = [[0] * 7]
                    else:
                        latest_probs = [[0] * 7]

                    last_detections = current_detections

                for det in last_detections:
                    if det.get("bbox") is None:
                        continue

                    x1, y1, x2, y2 = det["bbox"]
                    text = f'---{det["emotion_label"]}---'

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, text, (x1, max(y1 - 10, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                ret, buffer = cv2.imencode(".jpg", frame)
                if not ret:
                    continue

                frame_bytes = buffer.tobytes()
                yield (
                    b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n\r\n' +
                    frame_bytes +
                    b'\r\n'
                )

            except Exception as e:
                print("Lỗi trong generate_frames:", e)
                time.sleep(0.1)
                continue
    finally:
        generator_active = False


@app.get("/video")
def video_feed():
    if not camera_started:
        start_camera()
    return StreamingResponse(generate_frames(),
                             media_type='multipart/x-mixed-replace; boundary=frame')

@app.get("/probs")
def get_probs():
    if not camera_started:
        return {"probs": [[0] * 7]}
    return JSONResponse({"probs": latest_probs})