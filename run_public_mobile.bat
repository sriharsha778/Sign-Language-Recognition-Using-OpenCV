@echo off
pushd "%~dp0"
echo --- STARTING PUBLIC TUNNEL FOR MOBILE ---
echo (This creates a real URL that works on ANY device!)

start "Sign Language Server" .\venv\Scripts\python.exe server.py --http

echo Waiting for server to start...
timeout /t 5

echo REQUESTING PUBLIC URL...
ssh -p 443 -o StrictHostKeyChecking=no -R 0:localhost:8000 a.pinggy.io
pause
popd
