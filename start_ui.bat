@echo off
echo 🌱 SAFEFARM - Starting Web UI Server
echo ====================================

REM Activate virtual environment if it exists
if exist ".venv\Scripts\activate.bat" (
    echo 🔧 Activating virtual environment...
    call .venv\Scripts\activate.bat
)

REM Start the UI server
echo 🚀 Starting Safefarm UI Web Server...
python serve_ui.py

pause