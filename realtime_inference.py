import cv2
import numpy as np
from collections import deque
from tensorflow.keras.models import load_model

# ==========================
# CONFIG
# ==========================
MODEL_PATH = "model/emotion_model.h5"
EMOTIONS = [
    "Angry", "Disgust", "Fear",
    "Happy", "Sad", "Surprise", "Neutral"
]

SMOOTHING_WINDOW = 10   # higher = more stable, lower = more responsive

# ==========================
# LOAD MODEL
# ==========================
model = load_model(MODEL_PATH)

# ==========================
# FACE DETECTOR
# ==========================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ==========================
# TEMPORAL SMOOTHING BUFFER
# ==========================
emotion_window = deque(maxlen=SMOOTHING_WINDOW)

# ==========================
# WEBCAM
# ==========================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("❌ Webcam could not be opened")

print("✅ Webcam started. Press ESC to exit.")

# ==========================
# MAIN LOOP
# ==========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(48, 48)
    )

    for (x, y, w, h) in faces:
        # Face ROI
        roi = gray[y:y+h, x:x+w]
        roi = cv2.resize(roi, (48, 48))
        roi = roi.reshape(1, 48, 48, 1)
        roi = roi / 255.0

        # Predict
        preds = model.predict(roi, verbose=0)[0]

        # Temporal smoothing
        emotion_window.append(preds)
        avg_preds = np.mean(emotion_window, axis=0)

        emotion = EMOTIONS[np.argmax(avg_preds)]
        confidence = np.max(avg_preds)

        label = f"{emotion} ({confidence:.2f})"

        # Draw bounding box
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            2
        )

        # Draw label
        cv2.putText(
            frame,
            label,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 0, 0),
            2
        )

    cv2.imshow("Real-Time Facial Emotion Recognition", frame)

    # ESC key to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

# ==========================
# CLEANUP
# ==========================
cap.release()
cv2.destroyAllWindows()
print("👋 Webcam closed")
