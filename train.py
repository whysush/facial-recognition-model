import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

from utils.preprocessing import load_fer2013
from model.emotion_cnn import build_model

DATA_PATH = "data/fer2013/fer2013.csv"
MODEL_PATH = "model/emotion_model.h5"

os.makedirs("model", exist_ok=True)

# Load data
X, y = load_fer2013(DATA_PATH)

# Train-validation split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Build model
model = build_model()
model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Callbacks
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

# Train
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=60,
    batch_size=64,
    callbacks=[early_stop, checkpoint]
)

print("Training complete. Best model saved to:", MODEL_PATH)
