#!/bin/bash
# AI Image Upscaler - Uninstall Script for Linux/macOS
# This script removes all packages installed by this project

echo "========================================"
echo " AI Image Upscaler - Uninstall"
echo "========================================"
echo ""
echo "This will uninstall all packages related to the AI Image Upscaler."
echo ""
echo "WARNING: This may affect other Python projects that use these packages!"
echo ""
read -p "Are you sure you want to continue? (y/N): " CONFIRM

if [[ "$CONFIRM" != "y" && "$CONFIRM" != "Y" ]]; then
    echo "Cancelled."
    exit 0
fi

echo ""
echo "Uninstalling packages..."
echo ""

# Core AI packages
echo "[1/10] Uninstalling Real-ESRGAN..."
pip uninstall -y realesrgan

echo "[2/10] Uninstalling GFPGAN..."
pip uninstall -y gfpgan

echo "[3/10] Uninstalling facexlib..."
pip uninstall -y facexlib

echo "[4/10] Uninstalling basicsr..."
pip uninstall -y basicsr

# PyTorch (large packages)
echo "[5/10] Uninstalling PyTorch..."
pip uninstall -y torch torchvision torchaudio

# Gradio
echo "[6/10] Uninstalling Gradio..."
pip uninstall -y gradio gradio-client

# OpenCV
echo "[7/10] Uninstalling OpenCV..."
pip uninstall -y opencv-python opencv-python-headless

# Other dependencies
echo "[8/10] Uninstalling scipy..."
pip uninstall -y scipy

echo "[9/10] Uninstalling image processing packages..."
pip uninstall -y Pillow filterpy scikit-image lmdb

echo "[10/10] Uninstalling utility packages..."
pip uninstall -y tqdm requests pyyaml yapf tb-nightly addict future

echo ""
echo "========================================"
echo " Cleanup Complete!"
echo "========================================"
echo ""
echo "Note: numpy was NOT uninstalled as many other packages depend on it."
echo "To uninstall numpy: pip uninstall numpy"
echo ""
echo "To completely clean up, you can also delete the virtual environment:"
echo "  rm -rf venv"
echo ""
