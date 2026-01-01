@echo off
REM AI Image Upscaler - Windows Setup Script
REM This script sets up the local environment for the AI Image Upscaler

echo ========================================
echo    AI Image Upscaler - Setup Script
echo ========================================
echo.

REM Check Python
echo [1/7] Checking Python installation...
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found! Please install Python 3.8 or higher.
    echo Download from: https://www.python.org/downloads/
    pause
    exit /b 1
)

python --version

REM Create virtual environment
echo.
echo [2/7] Creating virtual environment...
if exist venv (
    echo Virtual environment already exists.
) else (
    python -m venv venv
    echo Virtual environment created.
)

REM Activate virtual environment
echo.
echo [3/7] Activating virtual environment...
call venv\Scripts\activate.bat

REM Upgrade pip
echo.
echo [4/7] Upgrading pip and installing build tools...
python -m pip install --upgrade pip setuptools wheel

REM Check for CUDA and install appropriate PyTorch
echo.
echo [5/7] Installing PyTorch...
nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo No NVIDIA GPU detected. Installing CPU-only PyTorch...
    echo Note: CPU processing will be significantly slower.
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
) else (
    echo NVIDIA GPU detected. Installing PyTorch with CUDA support...
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
)

REM Install basicsr first with special handling
echo.
echo [6/7] Installing basicsr (this may take a moment)...
pip install basicsr --prefer-binary --no-build-isolation 2>nul
if errorlevel 1 (
    echo Trying alternative basicsr installation...
    pip install git+https://github.com/XPixelGroup/BasicSR.git --no-build-isolation
)

REM Install other requirements
echo.
echo [7/7] Installing remaining dependencies...
pip install realesrgan gfpgan facexlib gradio tqdm requests scipy opencv-python Pillow numpy

REM Create directories
echo.
echo Creating directories...
if not exist models mkdir models
if not exist inputs mkdir inputs
if not exist outputs mkdir outputs

REM Done
echo.
echo ========================================
echo    Setup Complete!
echo ========================================
echo.
echo To start the web interface:
echo   python app.py
echo.
echo To use the command line:
echo   python cli.py --help
echo.
echo To run tests:
echo   python test_installation.py
echo.
pause
