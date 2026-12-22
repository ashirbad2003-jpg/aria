@echo off
rem ARIA live demo, journal configuration (microphone input). Uses aria_p3 Python environment read-only (spaCy, torch, faster-whisper). Needs Ollama running with aria-ft-7b.
rem Opens http://127.0.0.1:8766 in the default browser after a few seconds; close this window to stop the demo.
cd /d "%~dp0"
start "" cmd /c "timeout /t 8 >nul & start http://127.0.0.1:8766"
"D:\voice rag\aria_p3\.venv\Scripts\python.exe" app\server.py
