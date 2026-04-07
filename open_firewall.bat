@echo off
echo Attempting to open port 8000 in Windows Firewall...
echo (You may need to run this as Administrator)
netsh advfirewall firewall add rule name="Sign Language Recognition (8000)" dir=in action=allow protocol=TCP localport=8000
pause
