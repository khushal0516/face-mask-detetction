@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" detect.py %*
) else (
    python detect.py %*
)
endlocal
