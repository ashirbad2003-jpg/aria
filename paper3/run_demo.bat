@echo off
rem ARIA live demo (quick version). Needs Ollama running (it starts with Windows) and the qwen2.5:7b-instruct model.
rem Opens http://127.0.0.1:8765 in the default browser after a few seconds; close this window to stop the demo.
cd /d "%~dp0"
start "" cmd /c "timeout /t 6 >nul & start http://127.0.0.1:8765"
".venv\Scripts\python.exe" app\server.py
