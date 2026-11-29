@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\web_local.ps1" -Action check
if errorlevel 1 echo Operation did not complete. Check the message above.
pause
