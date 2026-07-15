"""
╔══════════════════════════════════════════════════════════╗
║          ADVANCED EMOTION DETECTION APP v2.0             ║
║  Features: Live webcam · Image upload · Emotion history  ║
║  Confidence bars · Screenshot · Session log · Dark UI    ║
╚══════════════════════════════════════════════════════════╝
"""

import os
import csv
import time
import datetime
import tkinter as tk
from tkinter import filedialog, messagebox
from collections import deque, Counter

import cv2
import numpy as np
from PIL import Image, ImageTk

# ── Keras / TF import (supports both legacy keras and tensorflow.keras) ────────
try:
    from tensorflow.keras.preprocessing.image import img_to_array
    from tensorflow.keras.models import load_model
except ImportError:
    from keras.preprocessing.image import img_to_array
    from keras.models import load_model

# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR     = os.path.dirname(BASE_DIR)          # one level up from src/
MODEL_PATH   = os.path.join(ROOT_DIR, "models",   "model.h5")
CASCADE_PATH = os.path.join(ROOT_DIR, "models",   "haarcascade_frontalface_default.xml")
LOG_DIR      = os.path.join(ROOT_DIR, "session_logs")
SNAP_DIR     = os.path.join(ROOT_DIR, "snapshots")

EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

EMOTION_COLORS_HEX = {
    'Angry':    '#FF4C4C',
    'Disgust':  '#A8FF3E',
    'Fear':     '#B44FFF',
    'Happy':    '#FFD700',
    'Neutral':  '#7EC8E3',
    'Sad':      '#4C8EFF',
    'Surprise': '#FF9A3C',
}
EMOTION_COLORS_BGR = {
    'Angry':    (76,  76,  255),
    'Disgust':  (62,  255, 168),
    'Fear':     (255, 79,  180),
    'Happy':    (0,   215, 255),
    'Neutral':  (227, 200, 126),
    'Sad':      (255, 142, 76),
    'Surprise': (60,  154, 255),
}
EMOTION_EMOJI = {
    'Angry': '😡', 'Disgust': '🤢', 'Fear': '😨',
    'Happy': '😊', 'Neutral': '😐', 'Sad': '😢', 'Surprise': '😲',
}

SMOOTH_WINDOW = 8   # frames to average for stable predictions

# Dark theme palette
BG     = '#0f1117'
BG2    = '#1a1d27'
BG3    = '#22263a'
ACCENT = '#4F8EF7'
FG     = '#e8eaf6'
FG_DIM = '#7b80a0'
BORDER = '#2e3250'

# ══════════════════════════════════════════════════════════════════════════════
# STARTUP VALIDATION
# ══════════════════════════════════════════════════════════════════════════════
for fpath, fname in [(MODEL_PATH, "model.h5"),
                     (CASCADE_PATH, "haarcascade_frontalface_default.xml")]:
    if not os.path.exists(fpath):
        raise FileNotFoundError(
            f"\n[ERROR] Required file not found: {fname}\n"
            f"Expected at: {fpath}\n"
            "Place both files in the same folder as this script."
        )

os.makedirs(LOG_DIR,  exist_ok=True)
os.makedirs(SNAP_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# MODELS
# ══════════════════════════════════════════════════════════════════════════════
print("[INFO] Loading emotion model …")
classifier      = load_model(MODEL_PATH)
face_classifier = cv2.CascadeClassifier(CASCADE_PATH)
print("[INFO] Ready.")

# ══════════════════════════════════════════════════════════════════════════════
# SESSION LOGGER
# ══════════════════════════════════════════════════════════════════════════════
class SessionLogger:
    def __init__(self):
        ts        = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(LOG_DIR, f"session_{ts}.csv")
        with open(self.path, 'w', newline='') as f:
            csv.writer(f).writerow(["timestamp", "source", "emotion", "confidence_%"])

    def log(self, source, emotion, confidence):
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.path, 'a', newline='') as f:
            csv.writer(f).writerow([ts, source, emotion, f"{confidence:.1f}"])

logger = SessionLogger()

# ══════════════════════════════════════════════════════════════════════════════
# MAIN APPLICATION CLASS
# ══════════════════════════════════════════════════════════════════════════════
class EmotionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Emotion Detection  v2.0")
        self.root.configure(bg=BG)
        self.root.resizable(True, True)

        self._cap         = None
        self._running     = False
        self._smooth_buf  = deque(maxlen=SMOOTH_WINDOW)
        self._stats       = Counter()
        self._last_frame  = None
        self._frame_count = 0
        self._fps_t       = time.time()
        self._fps         = 0.0

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── BUILD UI ──────────────────────────────────────────────────────────────
    def _build_ui(self):
        self.root.columnconfigure(0, weight=3)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

        # ── LEFT: video area ──────────────────────────────────────────────────
        left = tk.Frame(self.root, bg=BG, padx=12, pady=12)
        left.grid(row=0, column=0, sticky='nsew')
        left.rowconfigure(1, weight=1)
        left.columnconfigure(0, weight=1)

        # Header
        hdr = tk.Frame(left, bg=BG)
        hdr.grid(row=0, column=0, sticky='ew', pady=(0, 8))
        tk.Label(hdr, text="Emotion Detection", font=("Courier", 18, "bold"),
                 bg=BG, fg=ACCENT).pack(side='left')
        self._fps_lbl = tk.Label(hdr, text="FPS: —", font=("Courier", 10),
                                 bg=BG, fg=FG_DIM)
        self._fps_lbl.pack(side='right')

        # Canvas
        cf = tk.Frame(left, bg=BORDER, bd=2)
        cf.grid(row=1, column=0, sticky='nsew')
        self._canvas = tk.Label(cf, bg='#07090f',
                                text="Press  'Live Camera'  or  'Upload Image'",
                                font=("Courier", 13), fg=FG_DIM, width=80, height=22)
        self._canvas.pack(expand=True, fill='both')

        # Buttons
        bf = tk.Frame(left, bg=BG)
        bf.grid(row=2, column=0, sticky='ew', pady=(10, 0))
        for c in range(4):
            bf.columnconfigure(c, weight=1)

        self._mk_btn(bf, "📷  Live Camera",  self._start_camera,  ACCENT).grid(row=0, column=0, padx=4, sticky='ew')
        self._mk_btn(bf, "🖼  Upload Image", self._open_image,    '#3a9f6e').grid(row=0, column=1, padx=4, sticky='ew')
        self._mk_btn(bf, "📸  Snapshot",     self._snapshot,      '#7c5cbf').grid(row=0, column=2, padx=4, sticky='ew')
        self._mk_btn(bf, "⏹  Stop Camera",  self._stop_camera,   '#c0392b').grid(row=0, column=3, padx=4, sticky='ew')

        self._status = tk.Label(left, text="Ready.", font=("Courier", 9),
                                bg=BG, fg=FG_DIM, anchor='w')
        self._status.grid(row=3, column=0, sticky='ew', pady=(6, 0))

        # ── RIGHT: sidebar ────────────────────────────────────────────────────
        right = tk.Frame(self.root, bg=BG2, padx=14, pady=14, width=260)
        right.grid(row=0, column=1, sticky='nsew')
        right.columnconfigure(0, weight=1)
        right.grid_propagate(False)

        row = [0]
        def nxt():
            r = row[0]; row[0] += 1; return r

        # Section: LIVE ANALYSIS
        tk.Label(right, text="LIVE ANALYSIS", font=("Courier", 11, "bold"),
                 bg=BG2, fg=ACCENT).grid(row=nxt(), column=0, sticky='w', pady=(0, 8))

        # Emotion card
        card = tk.Frame(right, bg=BG3, pady=10)
        card.grid(row=nxt(), column=0, sticky='ew', pady=(0, 12))
        card.columnconfigure(0, weight=1)
        self._emoji_lbl = tk.Label(card, text="🙂", font=("Segoe UI Emoji", 34), bg=BG3)
        self._emoji_lbl.pack()
        self._emo_lbl = tk.Label(card, text="—", font=("Courier", 16, "bold"), bg=BG3, fg=FG)
        self._emo_lbl.pack()
        self._conf_lbl = tk.Label(card, text="confidence: —", font=("Courier", 10), bg=BG3, fg=FG_DIM)
        self._conf_lbl.pack()

        # Section: CONFIDENCE BREAKDOWN
        tk.Label(right, text="CONFIDENCE BREAKDOWN", font=("Courier", 9, "bold"),
                 bg=BG2, fg=FG_DIM).grid(row=nxt(), column=0, sticky='w', pady=(0, 4))

        bars_f = tk.Frame(right, bg=BG2)
        bars_f.grid(row=nxt(), column=0, sticky='ew')
        bars_f.columnconfigure(1, weight=1)

        self._bars    = {}
        self._bar_pct = {}
        for i, emo in enumerate(EMOTION_LABELS):
            col = EMOTION_COLORS_HEX[emo]
            tk.Label(bars_f, text=f"{EMOTION_EMOJI[emo]} {emo[:7]:<7}",
                     font=("Courier", 9), bg=BG2, fg=FG, anchor='w',
                     width=10).grid(row=i, column=0, sticky='w', pady=1)

            bar_bg = tk.Frame(bars_f, bg=BG3, height=14)
            bar_bg.grid(row=i, column=1, sticky='ew', padx=(4, 0), pady=1)

            fill = tk.Frame(bar_bg, bg=col, height=14, width=2)
            fill.place(x=0, y=0, width=2, relheight=1.0)

            pct = tk.Label(bars_f, text="0%", font=("Courier", 8),
                           bg=BG2, fg=FG_DIM, width=4, anchor='e')
            pct.grid(row=i, column=2, sticky='e', padx=(2, 0), pady=1)

            self._bars[emo]    = fill
            self._bar_pct[emo] = pct

        # Section: RECENT DETECTIONS
        tk.Label(right, text="RECENT DETECTIONS", font=("Courier", 9, "bold"),
                 bg=BG2, fg=FG_DIM).grid(row=nxt(), column=0, sticky='w', pady=(12, 4))

        hist_f = tk.Frame(right, bg=BG3)
        hist_f.grid(row=nxt(), column=0, sticky='ew')
        self._hist = tk.Listbox(hist_f, height=7, font=("Courier", 9),
                                bg=BG3, fg=FG, selectbackground=ACCENT,
                                bd=0, highlightthickness=0, relief='flat')
        self._hist.pack(side='left', fill='both', expand=True)
        sb = tk.Scrollbar(hist_f, command=self._hist.yview, bg=BG2, troughcolor=BG3)
        sb.pack(side='right', fill='y')
        self._hist.config(yscrollcommand=sb.set)

        # Section: SESSION TOTALS
        tk.Label(right, text="SESSION TOTALS", font=("Courier", 9, "bold"),
                 bg=BG2, fg=FG_DIM).grid(row=nxt(), column=0, sticky='w', pady=(12, 4))

        st_f = tk.Frame(right, bg=BG2)
        st_f.grid(row=nxt(), column=0, sticky='ew')
        self._stat_lbl = {}
        for emo in EMOTION_LABELS:
            rf = tk.Frame(st_f, bg=BG2)
            rf.pack(fill='x', pady=1)
            tk.Label(rf, text=f"{EMOTION_EMOJI[emo]} {emo}", font=("Courier", 9),
                     bg=BG2, fg=EMOTION_COLORS_HEX[emo], width=12, anchor='w').pack(side='left')
            lbl = tk.Label(rf, text="0", font=("Courier", 9, "bold"), bg=BG2, fg=FG)
            lbl.pack(side='right')
            self._stat_lbl[emo] = lbl

        # Open logs button
        tk.Button(right, text="📂  Open Log Folder", font=("Courier", 9),
                  bg=BG3, fg=FG_DIM, bd=0, relief='flat', cursor='hand2',
                  command=self._open_logs
                  ).grid(row=nxt(), column=0, sticky='ew', pady=(12, 0))

    def _mk_btn(self, parent, text, cmd, color):
        return tk.Button(parent, text=text, command=cmd,
                         font=("Courier", 10, "bold"),
                         bg=color, fg='white', activebackground=color,
                         bd=0, relief='flat', cursor='hand2', padx=8, pady=6)

    # ── IMAGE PROCESSING ──────────────────────────────────────────────────────
    def _preprocess(self, face_bgr):
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)
        roi  = gray.astype('float32') / 255.0
        roi  = img_to_array(roi)
        return np.expand_dims(roi, axis=0)

    def _smooth(self, probs):
        self._smooth_buf.append(probs)
        return np.mean(self._smooth_buf, axis=0)

    def _annotate(self, frame, faces, preds):
        for (x, y, w, h), (label, conf) in zip(faces, preds):
            color = EMOTION_COLORS_BGR[label]
            t, cl = 3, 20
            for (px, py, dx, dy) in [
                (x, y, 1, 1), (x+w, y, -1, 1), (x, y+h, 1, -1), (x+w, y+h, -1, -1)
            ]:
                cv2.line(frame, (px, py), (px + dx*cl, py), color, t)
                cv2.line(frame, (px, py), (px, py + dy*cl), color, t)
            text = f"{label}  {conf:.0f}%"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.rectangle(frame, (x, y - th - 14), (x + tw + 10, y), color, -1)
            cv2.putText(frame, text, (x + 5, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
        return frame

    # ── CAMERA ────────────────────────────────────────────────────────────────
    def _start_camera(self):
        self._stop_camera()
        self._cap = cv2.VideoCapture(0)
        if not self._cap.isOpened():
            messagebox.showerror("Camera Error",
                                 "Could not open webcam.\nCheck it is connected and not in use.")
            return
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self._running = True
        self._smooth_buf.clear()
        self._set_status("Live camera running …")
        self._tick()

    def _tick(self):
        if not self._running or self._cap is None:
            return
        ret, frame = self._cap.read()
        if not ret:
            self.root.after(100, self._tick)
            return

        self._last_frame = frame.copy()
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_classifier.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )

        preds = []
        for i, (x, y, w, h) in enumerate(faces):
            roi   = self._preprocess(frame[y:y+h, x:x+w])
            probs = classifier.predict(roi, verbose=0)[0]
            probs = self._smooth(probs)
            idx   = int(np.argmax(probs))
            label = EMOTION_LABELS[idx]
            conf  = float(probs[idx]) * 100
            preds.append((label, conf))
            if i == 0:
                self._update_sidebar(label, conf, probs)
                self._record(label, conf, "webcam")

        frame = self._annotate(frame, faces, preds)

        # FPS
        self._frame_count += 1
        now = time.time()
        if now - self._fps_t >= 1.0:
            self._fps       = self._frame_count / (now - self._fps_t)
            self._fps_t     = now
            self._frame_count = 0
        self._fps_lbl.config(text=f"FPS: {self._fps:.1f}")

        self._display(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self.root.after(10, self._tick)

    def _stop_camera(self):
        self._running = False
        if self._cap and self._cap.isOpened():
            self._cap.release()
        self._cap = None
        self._fps_lbl.config(text="FPS: —")
        self._set_status("Camera stopped.")

    # ── IMAGE UPLOAD ──────────────────────────────────────────────────────────
    def _open_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All", "*.*")]
        )
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Load Error", f"Cannot read:\n{path}")
            return

        self._stop_camera()
        self._smooth_buf.clear()
        self._last_frame = img.copy()

        gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_classifier.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )

        if len(faces) == 0:
            roi   = self._preprocess(img)
            probs = classifier.predict(roi, verbose=0)[0]
            label = EMOTION_LABELS[int(np.argmax(probs))]
            conf  = float(np.max(probs)) * 100
            self._update_sidebar(label, conf, probs)
            self._record(label, conf, "image(no-face)")
            cv2.putText(img, f"{label} {conf:.0f}%", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, EMOTION_COLORS_BGR[label], 3)
        else:
            preds = []
            for i, (x, y, w, h) in enumerate(faces):
                roi   = self._preprocess(img[y:y+h, x:x+w])
                probs = classifier.predict(roi, verbose=0)[0]
                label = EMOTION_LABELS[int(np.argmax(probs))]
                conf  = float(np.max(probs)) * 100
                preds.append((label, conf))
                if i == 0:
                    self._update_sidebar(label, conf, probs)
                    self._record(label, conf, "image")
            img = self._annotate(img, faces, preds)

        self._display(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        self._set_status(f"Image — {len(faces)} face(s) detected.")

    # ── SNAPSHOT ──────────────────────────────────────────────────────────────
    def _snapshot(self):
        if self._last_frame is None:
            messagebox.showinfo("Snapshot", "Nothing to capture yet.")
            return
        ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(SNAP_DIR, f"snap_{ts}.jpg")
        cv2.imwrite(path, self._last_frame)
        self._set_status(f"Snapshot saved → snapshots/snap_{ts}.jpg")

    # ── SIDEBAR ───────────────────────────────────────────────────────────────
    def _update_sidebar(self, label, conf, probs):
        self._emoji_lbl.config(text=EMOTION_EMOJI[label])
        self._emo_lbl.config(text=label, fg=EMOTION_COLORS_HEX[label])
        self._conf_lbl.config(text=f"confidence: {conf:.1f}%")

        for emo in EMOTION_LABELS:
            pct = float(probs[EMOTION_LABELS.index(emo)]) * 100
            self._bars[emo].master.update_idletasks()
            w = max(self._bars[emo].master.winfo_width(), 1)
            self._bars[emo].place(x=0, y=0, width=max(int(pct/100*w), 2), relheight=1.0)
            self._bar_pct[emo].config(text=f"{pct:.0f}%")

    def _record(self, label, conf, source):
        logger.log(source, label, conf)
        self._stats[label] += 1
        ts    = datetime.datetime.now().strftime("%H:%M:%S")
        entry = f"{ts}  {EMOTION_EMOJI[label]} {label:<8}  {conf:.0f}%"
        self._hist.insert(0, entry)
        if self._hist.size() > 100:
            self._hist.delete(100)
        for emo, lbl in self._stat_lbl.items():
            lbl.config(text=str(self._stats[emo]))

    # ── HELPERS ───────────────────────────────────────────────────────────────
    def _display(self, img_rgb):
        self._canvas.update_idletasks()
        cw = max(self._canvas.winfo_width(),  640)
        ch = max(self._canvas.winfo_height(), 400)
        h, w = img_rgb.shape[:2]
        scale = min(cw/w, ch/h)
        nw, nh = int(w*scale), int(h*scale)
        resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        photo = ImageTk.PhotoImage(image=Image.fromarray(resized))
        self._canvas.config(image=photo, text="")
        self._canvas.image = photo

    def _set_status(self, msg):
        self._status.config(text=msg)

    def _open_logs(self):
        import subprocess, sys
        if sys.platform == 'win32':
            os.startfile(LOG_DIR)
        elif sys.platform == 'darwin':
            subprocess.Popen(['open', LOG_DIR])
        else:
            subprocess.Popen(['xdg-open', LOG_DIR])

    def _on_close(self):
        self._stop_camera()
        self.root.destroy()


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("1100x680")
    root.minsize(900, 560)
    EmotionApp(root)
    root.mainloop()
