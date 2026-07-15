#!/bin/bash
echo "================================================"
echo "  Emotion Detection App v2.0 - Launcher"
echo "================================================"
echo ""

echo "[1/2] Checking dependencies..."
pip install -r requirements.txt --quiet

echo "[2/2] Starting app..."
python3 src/Emotion_Detection.py
