@echo off
echo ================================================
echo   Emotion Detection App v2.0 - Launcher
echo ================================================
echo.

REM Install dependencies if not already installed
echo [1/2] Checking dependencies...
pip install -r requirements.txt --quiet

echo [2/2] Starting app...
python src\Emotion_Detection.py

pause
