@echo off
pushd "%~dp0"
echo --- SIGN LANGUAGE SERVER (ANTIGRAVITY VERSION) ---
echo Attempting to start from: %CD%
.\venv\Scripts\python.exe server.py
pause
popd
