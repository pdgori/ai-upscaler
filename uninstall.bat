@echo off
REM AI Image Upscaler - Uninstall Script for Windows
REM This script removes all packages installed by this project

echo ========================================
echo  AI Image Upscaler - Uninstall
echo ========================================
echo.
echo This will uninstall all packages related to the AI Image Upscaler.
echo.
echo WARNING: This may affect other Python projects that use these packages!
echo.
set /p CONFIRM="Are you sure you want to continue? (y/N): "
if /i not "%CONFIRM%"=="y" (
    echo Cancelled.
    pause
    exit /b 0
)

echo.
echo Uninstalling packages...
echo.

REM Core AI packages
echo [1/10] Uninstalling Real-ESRGAN...
pip uninstall -y realesrgan

echo [2/10] Uninstalling GFPGAN...
pip uninstall -y gfpgan

echo [3/10] Uninstalling facexlib...
pip uninstall -y facexlib

echo [4/10] Uninstalling basicsr...
pip uninstall -y basicsr

REM PyTorch (large packages)
echo [5/10] Uninstalling PyTorch...
pip uninstall -y torch torchvision torchaudio

REM Gradio
echo [6/10] Uninstalling Gradio...
pip uninstall -y gradio gradio-client

REM OpenCV
echo [7/10] Uninstalling OpenCV...
pip uninstall -y opencv-python opencv-python-headless

REM Other dependencies
echo [8/10] Uninstalling scipy...
pip uninstall -y scipy

echo [9/10] Uninstalling image processing packages...
pip uninstall -y Pillow filterpy scikit-image lmdb

echo [10/10] Uninstalling utility packages...
pip uninstall -y tqdm requests pyyaml yapf tb-nightly addict future

echo.
echo ========================================
echo  Cleanup Complete!
echo ========================================
echo.
echo Note: numpy was NOT uninstalled as many other packages depend on it.
echo To uninstall numpy: pip uninstall numpy
echo.
echo To completely clean up, you can also delete the virtual environment:
echo   rmdir /s /q venv
echo.
pause
