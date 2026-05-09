# 🖐️ Hand Gesture Virtual Mouse

A real-time hand gesture recognition system that controls your mouse using only your webcam. No hardware required — just your hand.

Built with **MediaPipe**, **OpenCV**, and a **Random Forest** classifier trained on custom-collected gesture data.

---

## 🎮 Supported Gestures

| Gesture | Hand | Action |
|---|---|---|
| `point` | One | Move cursor |
| `click` | One | Left click |
| `right_click` | One | Right click |
| `drag` | One | Click and drag |
| `scroll_up` | One | Scroll up |
| `scroll_down` | One | Scroll down |
| `screenshot` | **Two** | Take a screenshot |

> The system uses **two separate ML models**: one for single-hand gestures and one for two-hand gestures — improving accuracy for each use case.

---

## 🚀 Getting Started

### 1. Install dependencies

```bash
pip install opencv-python mediapipe pyautogui scikit-learn joblib numpy pandas
```

### 2. Collect training data

Run `collect_data.py` and record your own gesture samples:

```bash
python collect_data.py
```

- Press **1–7** to switch between gestures
- Press **c** to save the current frame as a sample
- Press **q** to quit
- Aim for **50–100 samples per gesture** for good accuracy

### 3. Train the model

```bash
python train_model.py
```

This generates 6 model files:
- `gesture_model_one_hand.pkl` / `gesture_model_two_hands.pkl`
- `scaler_one_hand.pkl` / `scaler_two_hands.pkl`
- `label_encoder_one_hand.pkl` / `label_encoder_two_hands.pkl`

### 4. Run the virtual mouse

```bash
python virtual_mouse.py
```

Press **q** to quit.

---

## 📁 Project Structure

```
hand_detection/
├── collect_data.py      # Webcam-based gesture data collection tool
├── train_model.py       # Trains and evaluates one-hand & two-hand RF models
├── virtual_mouse.py     # Real-time gesture recognition + mouse control
├── gesture_data.csv     # Collected gesture samples (landmark coordinates)
├── .gitignore
└── README.md
```

---

## ⚙️ How It Works

```
Webcam Feed
    │
    ▼
MediaPipe Hands
  - Detects up to 2 hands
  - Extracts 21 landmarks per hand (x, y, z)
    │
    ▼
Feature Vector (63 or 126 values)
    │
    ├─ 1 hand → One-hand Random Forest model
    └─ 2 hands → Two-hand Random Forest model
    │
    ▼
Gesture Prediction (confidence ≥ 70%)
    │
    ▼
PyAutoGUI Action
  (move, click, scroll, screenshot)
```

### Confidence Threshold
Predictions below **70% confidence** are ignored and all active actions (e.g. dragging) are released. This prevents accidental clicks from uncertain detections.

---

## 🛠️ Tech Stack

`Python` · `OpenCV` · `MediaPipe` · `scikit-learn` · `Random Forest` · `PyAutoGUI` · `NumPy` · `Pandas`

---

## 💡 Tips for Better Accuracy

- Collect data in the same lighting conditions you'll use the app in
- Keep your hand fully visible in frame while collecting samples
- Re-train the model if you change your camera or environment
