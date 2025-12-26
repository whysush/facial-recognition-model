import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from utils.preprocessing import load_fer2013

DATA_PATH = "data/fer2013/fer2013.csv"
MODEL_PATH = "model/emotion_model.h5"

emotion_labels = [
    "Angry", "Disgust", "Fear",
    "Happy", "Sad", "Surprise", "Neutral"
]

X, y = load_fer2013(DATA_PATH)

# SAME split as training
_, X_val, _, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = load_model(MODEL_PATH)

y_pred = model.predict(X_val, batch_size=64)
y_pred = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_val, axis=1)

print("\nConfusion Matrix (Validation Set):\n")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report (Validation Set):\n")
print(classification_report(y_true, y_pred, target_names=emotion_labels))
