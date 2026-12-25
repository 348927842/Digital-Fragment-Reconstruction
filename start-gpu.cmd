@echo off
setlocal
cd /d "%~dp0"
set "CV_DEVICE=cuda"
set "CV_GPU_WORKBENCH=1"
set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" exit /b 1
"%PYTHON_EXE%" -c "import socket,sys; sys.exit(1 if socket.socket().connect_ex(('127.0.0.1',8080)) == 0 else 0)"
if errorlevel 1 (
    echo Port 8080 is already in use. Check http://127.0.0.1:8080/
    exit /b 1
)
"%PYTHON_EXE%" -c "import torch,sys; sys.exit('CUDA unavailable in .venv') if not torch.cuda.is_available() else print(torch.cuda.get_device_name(0), torch.__version__)"
if errorlevel 1 exit /b 1
"%PYTHON_EXE%" -X utf8 -m uvicorn backend.api:app --host 127.0.0.1 --port 8080
