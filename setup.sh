#!/bin/bash
# AI Image Upscaler - Setup Script
# This script sets up the local environment for the AI Image Upscaler

set -e

echo "========================================"
echo "🖼️  AI Image Upscaler - Setup Script"
echo "========================================"
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check Python version
echo "🔍 Checking Python version..."
if command -v python3 &> /dev/null; then
    PYTHON_CMD="python3"
elif command -v python &> /dev/null; then
    PYTHON_CMD="python"
else
    echo -e "${RED}❌ Python not found! Please install Python 3.8 or higher.${NC}"
    exit 1
fi

PYTHON_VERSION=$($PYTHON_CMD --version 2>&1 | cut -d' ' -f2 | cut -d'.' -f1,2)
echo -e "   Found Python $PYTHON_VERSION"

# Check if we're in a virtual environment
if [[ -z "$VIRTUAL_ENV" ]]; then
    echo ""
    echo -e "${YELLOW}⚠️  No virtual environment detected.${NC}"
    echo "   It's recommended to use a virtual environment."
    echo ""
    read -p "   Create a virtual environment? [Y/n]: " create_venv
    
    if [[ "$create_venv" != "n" && "$create_venv" != "N" ]]; then
        echo "📦 Creating virtual environment..."
        $PYTHON_CMD -m venv venv
        
        # Activate based on OS
        if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "win32" ]]; then
            source venv/Scripts/activate
        else
            source venv/bin/activate
        fi
        
        echo -e "${GREEN}   ✅ Virtual environment created and activated${NC}"
    fi
fi

# Upgrade pip
echo ""
echo "📦 Upgrading pip..."
$PYTHON_CMD -m pip install --upgrade pip

# Check for CUDA
echo ""
echo "🔍 Checking for CUDA..."
if command -v nvidia-smi &> /dev/null; then
    echo -e "   ${GREEN}✅ NVIDIA GPU detected${NC}"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    
    echo ""
    echo "📦 Installing PyTorch with CUDA support..."
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
else
    echo -e "   ${YELLOW}⚠️  No NVIDIA GPU detected. Installing CPU-only PyTorch.${NC}"
    echo "   Note: CPU processing will be significantly slower."
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi

# Install requirements
echo ""
echo "📦 Installing dependencies..."
pip install -r requirements.txt

# Create directories
echo ""
echo "📁 Creating directories..."
mkdir -p models inputs outputs

# Run installation test
echo ""
echo "🧪 Running installation test..."
$PYTHON_CMD test_installation.py

echo ""
echo "========================================"
echo -e "${GREEN}✅ Setup complete!${NC}"
echo "========================================"
echo ""
echo "To start the web interface:"
echo "  $PYTHON_CMD app.py"
echo ""
echo "To use the command line:"
echo "  $PYTHON_CMD cli.py --help"
echo ""
echo "To run tests:"
echo "  $PYTHON_CMD test_installation.py"
echo ""
