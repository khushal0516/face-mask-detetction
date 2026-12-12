@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo  Face Mask Detection - environment setup
echo ============================================

where py >nul 2>nul
if errorlevel 1 (
    echo [error] Python launcher not found.
    echo Install Python 3.12 from https://www.python.org/downloads/
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment with Python 3.12 ...
    py -3.12 -m venv .venv
    if errorlevel 1 (
        echo Python 3.12 not found, trying Python 3.11 ...
        py -3.11 -m venv .venv
    )
    if errorlevel 1 (
        echo [error] Python 3.11 or 3.12 is required because TensorFlow
        echo         does not provide wheels for Python 3.15 yet.
        exit /b 1
    )
)

echo Installing dependencies ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [error] Dependency installation failed.
    exit /b 1
)

echo.
echo Setup complete.
echo   1. Download the dataset:  .venv\Scripts\python.exe download_dataset.py
echo   2. Train the model:       .venv\Scripts\python.exe train_model.py --data-dir dataset
echo   3. Run the web app:       run_app.bat
echo   4. Run the webcam demo:   run_detect.bat --source 0
endlocal
