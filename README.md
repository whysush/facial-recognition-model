# Real-Time Facial Emotion Recognition

A real-time facial emotion recognition system built using a deep convolutional neural network (CNN) trained on the FER2013 dataset. The system detects faces from a live webcam feed and predicts human emotions with confidence scores, optimized for stable real-time inference.

---

## Overview

Facial emotion recognition is a challenging computer vision problem due to subtle facial differences, class imbalance, and noisy real-world data.  
This project implements an end-to-end pipeline covering:

- Dataset preprocessing
- CNN model training
- Honest validation-based evaluation
- Real-time webcam deployment with temporal smoothing

The focus is on **correct ML practices**, not inflated metrics.

---

## Emotions Detected

The model predicts the following seven emotions:

- Angry  
- Disgust  
- Fear  
- Happy  
- Sad  
- Surprise  
- Neutral  

---

## Dataset

**FER2013**
- 35,887 grayscale facial images
- Image size: 48×48
- 7 emotion classes

> Note: The dataset is not included in this repository due to size and licensing constraints.

### Dataset Setup
Download `fer2013.csv` and place it in:
``` data/fer2013/fer2013.csv ```

---

## Model Architecture

- Custom Convolutional Neural Network
- Batch Normalization and Dropout for regularization
- Softmax output for multi-class classification

**Input:** 48×48 grayscale face image  
**Output:** 7 emotion probabilities  

---

## Training Strategy

- Adam optimizer
- Early stopping to prevent overfitting
- Model checkpointing to save best validation model
- Stratified train/validation split

---

## Evaluation Results

Evaluation is performed **only on the validation set** to ensure honest generalization metrics.

- **Validation Accuracy:** ~60%
- **Macro F1-score:** ~0.54
- Strong performance on *Happy* and *Surprise*
- Weakest class: *Disgust* (class imbalance)

Class-wise performance is analyzed using a confusion matrix and F1-scores.

---

## Real-Time Inference

The system performs live emotion detection using a webcam:

- Face detection via OpenCV Haar Cascades
- CNN-based emotion prediction
- Temporal smoothing for stable predictions
- Emotion label and confidence overlay

Press **ESC** to exit the webcam window.

---

## Project Structure
```
facial-emotion-recognition/
├── model/
│ ├── emotion_cnn.py
│ └── emotion_model.h5
├── utils/
│ └── preprocessing.py
├── results/
│ ├── confusion_matrix.png
│ └── realtime_demo.png
├── train.py
├── evaluate.py
├── realtime_inference.py
├── README.md
└── .gitignore
```

---

## How to Run

### 1. Train the Model
```bash
python train.py
```
### 2. Evaluate on Validation Set
```bash
python evaluate.py
```
### 3. Run Real-Time Webcam Demo
```bash
python realtime_inference.py
```

---

## Tech Stack
- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Scikit-learn
- Matplotlib / Seaborn

---

## Limitations
- FER2013 contains noisy labels and class imbalance
- Disgust and Fear emotions remain challenging
- Performance may vary under poor lighting or occlusion
