@echo off
setlocal
cd /d "%~dp0"
set "PYTHON_EXE=python"
if exist "%~dp0.venv\Scripts\python.exe" set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
if "%CV_DEVICE%"=="" set "CV_DEVICE=auto"
"%PYTHON_EXE%" -X utf8 -m uvicorn backend.api:app --host 127.0.0.1 --port 8080
