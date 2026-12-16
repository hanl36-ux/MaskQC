@echo off
set "PY=%~dp0..\..\..\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%USERPROFILE%\Desktop\Hackathon\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" "%~dp0mask_picker.py"
if errorlevel 1 pause
