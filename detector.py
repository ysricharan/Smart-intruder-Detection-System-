import cv2
import pickle
import torch
import numpy as np

from facenet_pytorch import MTCNN, InceptionResnetV1

from telegram_bot import send_telegram_alert

import time

last_alert_time = 0
ALERT_INTERVAL = 10
current_time = time.time()
# -------------------------
# Device
# -------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# -------------------------
# Load FaceNet
# -------------------------
facenet = InceptionResnetV1(
    pretrained='vggface2'
).eval().to(device)

# -------------------------
# Load Trained Model
# -------------------------
with open("svm_model.pkl", "rb") as f:
    svm_model = pickle.load(f)

with open("label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

# -------------------------
# MTCNN Detector
# -------------------------
detector = MTCNN(
    keep_all=True,
    device=device
)

# -------------------------
# Webcam
# -------------------------
cap = cv2.VideoCapture(0)

print("Press Q to Quit")

while True:

    ret, frame = cap.read()
    frame = cv2.resize(frame, (640, 480))
    if not ret or frame is None:
        print("Failed to read frame")
        continue

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    try:
        boxes, probs = detector.detect(rgb_frame)

    except Exception as e:
        print("Detection Error:", e)
        continue

    if boxes is not None:

        for box in boxes:

            x1, y1, x2, y2 = map(int, box)

            x1 = max(0, x1)
            y1 = max(0, y1)

            face = rgb_frame[y1:y2, x1:x2]

            if face.size == 0:
                continue

            face = cv2.resize(face, (160, 160))

            face = (face - 127.5) / 128.0

            face_tensor = torch.tensor(face)
            face_tensor = face_tensor.permute(2, 0, 1)
            face_tensor = face_tensor.unsqueeze(0).to(device)

            with torch.no_grad():
                embedding = facenet(face_tensor)

            embedding = embedding.cpu().numpy()

            prediction = svm_model.predict(embedding)
            probabilities = svm_model.predict_proba(embedding)

            confidence = np.max(probabilities) * 100

            if confidence > 80:
                name = label_encoder.inverse_transform(prediction)[0]
                color = (0, 255, 0)
            elif confidence < 80:
                name = "Intruder"
                color = (0, 0, 255)
                if current_time - last_alert_time > ALERT_INTERVAL:
                    intruder_image = "intruder.jpg"
                    cv2.imwrite(intruder_image, frame)
                    send_telegram_alert(intruder_image)
                    last_alert_time = current_time
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                frame,
                f"{name} ({confidence:.1f}%)",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

    cv2.imshow("Intruder Detection System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()