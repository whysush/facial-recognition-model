import numpy as np
import pandas as pd
from tensorflow.keras.utils import to_categorical

EMOTIONS = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

def load_fer2013(path):
    df = pd.read_csv(path)

    pixels = df['pixels'].tolist()
    faces = np.array([np.fromstring(p, sep=' ') for p in pixels])
    faces = faces.reshape(-1, 48, 48, 1)
    faces = faces / 255.0

    emotions = to_categorical(df['emotion'], num_classes=7)

    return faces, emotions
