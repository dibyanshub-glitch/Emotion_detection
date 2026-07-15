<<<<<<< HEAD
# 😊 Emotion Detection App — v2.0

A desktop application built with Python that detects human emotions in **real-time via webcam** or from **uploaded images**, using a pre-trained deep learning model.

> **v2.0** is a major upgrade over the original — dark UI, live confidence bars, smoothed predictions, session logging, snapshots, multi-face support, and much more.

---

## ✨ What's New in v2.0

| Feature | v1 (original) | v2 (this version) |
|---|---|---|
| Hardcoded paths | ❌ Breaks on any other PC | ✅ Fully portable |
| UI theme | Plain default Tkinter | Dark professional theme |
| Confidence display | Label only | Live animated bars for all 7 emotions |
| Prediction stability | Flickers every frame | Smoothed over 8-frame rolling window |
| Multi-face support | Basic | Labels each face independently |
| Session logging | ❌ None | ✅ Auto-saved CSV per session |
| Snapshots | ❌ None | ✅ One-click save to `snapshots/` |
| History panel | ❌ None | ✅ Timestamped detection log in sidebar |
| Session totals | ❌ None | ✅ Per-emotion count in sidebar |
| FPS counter | ❌ None | ✅ Live FPS display |
| Window close safety | Camera leak on ✕ | ✅ Proper cleanup |
| TF/Keras compat | Legacy keras only | ✅ Auto-detects tf.keras or keras |

---

## 📸 Features

- **Live Webcam Detection** — Detects and labels emotions frame-by-frame with FPS counter
- **Image Upload** — Upload any photo; works even when no face is explicitly detected
- **7 Emotion Classes** — Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise
- **Confidence Bars** — Animated breakdown bars for all 7 emotions in real-time
- **Smoothed Predictions** — Rolling 8-frame average eliminates flickering labels
- **Session CSV Log** — Every detection auto-saved to `session_logs/session_<timestamp>.csv`
- **Snapshot Button** — Save current annotated frame to `snapshots/`
- **History Listbox** — Scrollable timestamped detection log inside the app
- **Session Totals** — Running count of each emotion detected this session
- **Dark Professional UI** — High-contrast theme, colour-coded per emotion

---

## 🗂️ Project Structure

```
project Management/
├── Emotion_Detection.py                  ← Main application (v2.0)
├── model.h5                              ← Pre-trained Keras emotion model
├── haarcascade_frontalface_default.xml   ← OpenCV face detector
├── session_logs/                         ← Auto-created; CSVs saved here
├── snapshots/                            ← Auto-created; screenshots saved here
├── install download.txt                  ← Dependency reference
├── DocsWallet.zip                        ← Supporting docs archive
├── freihand-master.zip                   ← Related dataset/resource
├── Project documentation final.docx     ← Full project report
└── Sentimental analysis and stress detection.pptx  ← Presentation slides
```

---

## ⚙️ Requirements

| Library | Purpose |
|---|---|
| Python 3.8 – 3.11 | Runtime |
| TensorFlow / Keras | Load and run the `.h5` model |
| OpenCV (`opencv-python`) | Webcam capture & face detection |
| NumPy | Array manipulation |
| Pillow | Display frames in Tkinter |
| tkinter | GUI (bundled with Python on Windows/macOS) |

---

## 🚀 Setup & Run

### 1. Install dependencies

```bash
pip install tensorflow keras opencv-python numpy Pillow scikit-learn
```

> **Linux only:** `sudo apt-get install python3-tk`

### 2. Place required files in the same folder as the script

```
Emotion_Detection.py
model.h5
haarcascade_frontalface_default.xml
```

### 3. Run

```bash
python Emotion_Detection.py
```

---

## 🎛️ Button Reference

| Button | Action |
|---|---|
| 📷 Live Camera | Opens webcam; starts real-time detection |
| 🖼 Upload Image | Open a photo and detect emotions in it |
| 📸 Snapshot | Save the current annotated frame as JPEG |
| ⏹ Stop Camera | Release the webcam gracefully |
| 📂 Open Log Folder | Open `session_logs/` in your file manager |

---

## 🧠 How It Works

```
Webcam / Image
      │
      ▼
Face Detection  (Haar Cascade XML)
      │
      ▼
Crop face → Grayscale → Resize 48×48 → Normalize [0,1]
      │
      ▼
Pre-trained CNN  (model.h5)
      │
      ▼
Softmax → 7 emotion probabilities
      │
      ▼
Rolling 8-frame average  (smoothing, webcam only)
      │
      ├──→ Annotated label + box on frame
      ├──→ Confidence bars (sidebar)
      ├──→ History listbox (sidebar)
      └──→ CSV session log (disk)
```

---

## 📋 Session Log Format

Each run creates a file like `session_logs/session_20260517_143022.csv`:

```
timestamp,source,emotion,confidence_%
2026-05-17 14:30:25,webcam,Happy,87.3
2026-05-17 14:30:26,webcam,Happy,91.1
2026-05-17 14:30:31,image,Neutral,74.8
```

Open in Excel, Google Sheets, or analyse with pandas.

---

## 🐛 Original Bug Fixed

```python
# BEFORE — crashes on any machine other than the author's Windows PC
classifier      = load_model("C:\\Users\\Abhishek rai\\Downloads\\model.h5")
face_classifier = cv2.CascadeClassifier("C:/Users/Abhishek rai/Downloads/...")

# AFTER — works on any OS, any user, any folder
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(BASE_DIR, "model.h5")
CASCADE_PATH = os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml")
```

---

## 📋 Notes

- A webcam is required for live detection mode.
- Best results with good front-facing lighting.
- If `from keras.models import load_model` fails, the code automatically retries with `tensorflow.keras`.

---

## 👤 Author

**Abhishek Rai**  
Project: Sentimental Analysis & Stress Detection  
Enhanced to v2.0 with advanced UI, logging, and robustness improvements.
=======
# Emotion_detection
>>>>>>> 428212e87e472361dc8fa34b179472c509bc42b1
