@echo off
REM AI Image Upscaler - Windows Manual Setup
REM Use this if setup.bat fails

echo ========================================
echo  AI Image Upscaler - Manual Setup
echo ========================================
echo.
echo This script installs dependencies one by one.
echo Run this in your virtual environment.
echo.
pause

REM Upgrade pip first
echo.
echo [Step 1/8] Upgrading pip...
python -m pip install --upgrade pip setuptools wheel

REM Install PyTorch
echo.
echo [Step 2/8] Installing PyTorch...
echo Checking for NVIDIA GPU...
nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo No NVIDIA GPU found - installing CPU version
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
) else (
    echo NVIDIA GPU found - installing CUDA version
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
)

REM Install numpy (version 2.x has prebuilt wheels for Python 3.13)
echo.
echo [Step 3/8] Installing numpy...
pip install "numpy>=2.0.0"

REM Install OpenCV and Pillow
echo.
echo [Step 4/8] Installing OpenCV and Pillow...
pip install opencv-python Pillow

REM Install basicsr using prebuilt or from git
echo.
echo [Step 5/8] Installing basicsr...
echo Trying pip install first...
pip install basicsr 2>nul
if errorlevel 1 (
    echo.
    echo Pip install failed. Trying from GitHub...
    pip install "git+https://github.com/XPixelGroup/BasicSR.git@master"
)

REM Install face libraries
echo.
echo [Step 6/8] Installing face detection libraries...
pip install facexlib

REM Install GFPGAN and Real-ESRGAN
echo.
echo [Step 7/8] Installing GFPGAN and Real-ESRGAN...
pip install gfpgan realesrgan

REM Install Gradio and utilities
echo.
echo [Step 8/8] Installing Gradio and utilities...
pip install gradio tqdm requests scipy

REM Create directories
echo.
echo Creating directories...
if not exist models mkdir models
if not exist inputs mkdir inputs
if not exist outputs mkdir outputs

echo.
echo ========================================
echo  Installation Complete!
echo ========================================
echo.
echo Now run: python test_installation.py
echo.
pause
