# Real-time Mask & Emotion Detection

A Python ML project that detects face masks and classifies emotions in real-time using TensorFlow, Keras, and OpenCV.

## 🚀 Setup

```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## 🧩 Training

Prepare dataset using `data_prep.py`, then:

```bash
python train_mask.py --data-dir data/mask --out models/mask
python train_emotion.py --data-dir data/emotion --out models/emotion
```

## 🎥 Run Real-time Demo

```bash
python inference.py --mask-model models/mask/mask_model.h5 --emotion-model models/emotion/emotion_model.h5
```
