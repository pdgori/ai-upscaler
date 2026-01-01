# 🖼️ AI Image Upscaler

A local AI-powered image upscaling application similar to DGB.LOL, running entirely on your machine for privacy and unlimited processing.

## ✨ Features

- **Multiple AI Models**: Real-ESRGAN (4x, 2x, Anime), GFPGAN for faces
- **Web Interface**: Easy-to-use Gradio-based UI similar to DGB.LOL
- **Command Line**: Batch processing support for automation
- **Pre-processing**: Denoising, color correction before upscaling
- **Post-processing**: Sharpening, artifact reduction
- **Face Enhancement**: Automatic face detection and restoration
- **Tile Processing**: Handle large images with limited VRAM
- **100% Local**: No data leaves your computer

## 🐳 Docker Installation (Recommended for Windows)

Docker is the easiest way to run this on Windows - no Python installation issues!

### Prerequisites
1. Install [Docker Desktop for Windows](https://www.docker.com/products/docker-desktop/)
2. For GPU support: Install [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)

### Quick Start with Docker

**Option 1: Using the setup script**
```batch
# Double-click docker-setup.bat or run:
docker-setup.bat
```

**Option 2: Manual Docker commands**
```batch
# Build the image (GPU version)
docker-compose build gpu

# Run the web interface
docker-compose up gpu

# Open http://localhost:7860 in your browser
```

**CPU-only version (no NVIDIA GPU required):**
```batch
docker-compose build cpu
docker-compose up cpu
```

### Docker Commands Reference

| Command | Description |
|---------|-------------|
| `docker-compose up gpu` | Start GPU version |
| `docker-compose up cpu` | Start CPU version |
| `docker-compose down` | Stop all containers |
| `docker-compose build` | Rebuild images |
| `docker-run.bat` | Auto-detect GPU and start |
| `docker-cleanup.bat` | Remove all Docker resources |

### Docker CLI Usage (Batch Processing)

```batch
# Upscale a single image
docker-compose run --rm cli-gpu -i /app/inputs/photo.jpg -o /app/outputs/upscaled.jpg

# Batch process a folder
docker-compose run --rm cli-gpu -i /app/inputs -o /app/outputs --batch

# Use CPU version
docker-compose run --rm cli-cpu -i /app/inputs/photo.jpg -o /app/outputs/upscaled.jpg
```

### Folder Structure with Docker

```
ai-upscaler/
├── inputs/     <- Put your images here
├── outputs/    <- Upscaled images appear here
├── models/     <- Downloaded AI models (persistent)
```

---

## 🗑️ Uninstallation

### Uninstall Python Packages
```batch
# Windows
uninstall.bat

# Linux/macOS
chmod +x uninstall.sh
./uninstall.sh
```

### Uninstall Docker Resources
```batch
# Windows
docker-cleanup.bat

# Or manually:
docker-compose down
docker rmi ai-upscaler_gpu ai-upscaler_cpu
```

### Complete Cleanup
```batch
# Remove virtual environment
rmdir /s /q venv

# Remove downloaded models
rmdir /s /q models

# Remove Docker resources
docker-cleanup.bat
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- NVIDIA GPU with 4GB+ VRAM (recommended) or CPU
- 8GB+ RAM

### Installation

#### Linux/macOS
```bash
# Clone or download this folder
cd ai-upscaler

# Run setup script
chmod +x setup.sh
./setup.sh
```

#### Windows
```batch
# Double-click setup.bat or run in Command Prompt:
setup.bat
```

#### Manual Installation
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/macOS
# or: venv\Scripts\activate  # Windows

# Install PyTorch (with CUDA for GPU support)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
# or for CPU only:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install dependencies
pip install -r requirements.txt
```

## 📖 Usage

### Web Interface

Start the web server:
```bash
python app.py
```

Then open http://localhost:7860 in your browser.

**Web Interface Features:**
- Drag & drop image upload
- Model selection dropdown
- Scale factor selection (2x-8x)
- Pre-processing options (denoise, color correction)
- Face enhancement toggle
- Real-time processing statistics

### Command Line Interface

Basic usage:
```bash
# Upscale a single image
python cli.py -i photo.jpg -o photo_upscaled.jpg

# Use specific model
python cli.py -i anime.png -o anime_4x.png -m RealESRGAN_x4_anime

# With face enhancement
python cli.py -i portrait.jpg -o portrait_enhanced.jpg --face-enhance

# Batch process a folder
python cli.py -i ./input_folder -o ./output_folder --batch

# Use tiling for large images (reduces VRAM usage)
python cli.py -i large_photo.jpg -o output.jpg --tile 512
```

All CLI options:
```bash
python cli.py --help
```

### Python API

```python
from upscaler_engine import UpscalerEngine

# Initialize
engine = UpscalerEngine()

# Upscale an image
output = engine.upscale(
    "input.jpg",
    model_name="RealESRGAN_x4plus",
    output_scale=4,
    face_enhance=True
)

# Save result
import cv2
cv2.imwrite("output.jpg", output)
```

## 🎛️ Available Models

| Model | Scale | Best For |
|-------|-------|----------|
| `RealESRGAN_x4plus` | 4x | General photos, landscapes |
| `RealESRGAN_x2plus` | 2x | Conservative enhancement |
| `RealESRGAN_x4_anime` | 4x | Anime, illustrations, digital art |
| `RealESRNet_x4plus` | 4x | Maximum fidelity (PSNR-oriented) |
| `GFPGAN_v1.4` | 2x | Face restoration |

## ⚙️ Configuration

### Processing Options

**Pre-processing:**
- `denoise_strength` (0-1): Remove noise before upscaling
- `auto_color`: Automatic color correction

**Post-processing:**
- `sharpen_strength` (0-1): Edge enhancement after upscaling

**Performance:**
- `tile_size`: Process in tiles to reduce VRAM (0 = no tiling)

### Recommended Settings by Use Case

**Photos:**
```
Model: RealESRGAN_x4plus
Denoise: 0.3
Sharpen: 0.2
Face Enhance: Yes (if faces present)
```

**Anime/Illustrations:**
```
Model: RealESRGAN_x4_anime
Denoise: 0.1
Sharpen: 0.3
```

**Old/Damaged Photos:**
```
Model: RealESRGAN_x4plus
Denoise: 0.5
Auto Color: Yes
Face Enhance: Yes
```

**Compressed/JPEG Images:**
```
Model: RealESRGAN_x4plus
Denoise: 0.4-0.6
Pre-enhance: Yes
```

## 🔧 Troubleshooting

### Windows: numpy Build Error (Python 3.13)

If you see `Unknown compiler(s)` or meson build errors when installing numpy:

**The issue:** You're using Python 3.13 which requires numpy 2.x (numpy 1.x doesn't have prebuilt wheels for Python 3.13).

**Solution:** Use the updated requirements that specify numpy>=2.0.0:
```batch
pip install numpy>=2.0.0
pip install -r requirements_minimal.txt
```

### Windows: basicsr Installation Error

If you see `KeyError: '__version__'` or build errors for basicsr:

**Option 1: Use the manual setup script**
```batch
# First create and activate venv
python -m venv venv
venv\Scripts\activate

# Run manual setup
setup_manual.bat
```

**Option 2: Install step by step**
```batch
# Activate your virtual environment first
venv\Scripts\activate

# 1. Upgrade pip
python -m pip install --upgrade pip setuptools wheel

# 2. Install PyTorch (CUDA version - or use cpu if no GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 3. Install numpy (version 2.x for Python 3.13)
pip install "numpy>=2.0.0"

# 4. Install basicsr from GitHub (bypasses build issues)
pip install "git+https://github.com/XPixelGroup/BasicSR.git@master"

# 5. Install remaining packages
pip install -r requirements_minimal.txt
```

**Option 3: Use conda (most reliable for Windows)**
```batch
conda create -n upscaler python=3.10
conda activate upscaler
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia
pip install basicsr realesrgan gfpgan gradio opencv-python
```

### Out of Memory (CUDA OOM)
- Enable tiling: `--tile 512` or `--tile 256`
- Use smaller images
- Use 2x model instead of 4x

### Slow Processing
- Ensure CUDA is being used (check with `nvidia-smi`)
- Reduce tile size
- Close other GPU-intensive applications

### Model Download Fails
- Check internet connection
- Models are downloaded to `./models/` folder
- Manually download from GitHub releases if needed

### Import Errors
- Ensure virtual environment is activated
- Run `pip install -r requirements.txt` again
- Check Python version (3.8+ required)

## 📁 Project Structure

```
ai-upscaler/
├── app.py                 # Web interface (Gradio)
├── cli.py                 # Command line interface
├── upscaler_engine.py     # Core upscaling engine
├── test_installation.py   # Installation verification
├── requirements.txt       # Python dependencies
├── setup.sh              # Linux/macOS setup script
├── setup.bat             # Windows setup script
├── models/               # Downloaded AI models
├── inputs/               # Input images (for testing)
└── outputs/              # Upscaled results
```

## 🔗 Credits & References

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) - Tencent ARC Lab
- [GFPGAN](https://github.com/TencentARC/GFPGAN) - Face restoration
- [BasicSR](https://github.com/xinntao/BasicSR) - Image restoration toolbox
- [Gradio](https://gradio.app/) - Web interface framework

## 📄 License

This project uses open-source AI models. Please refer to individual model repositories for their specific licenses:
- Real-ESRGAN: BSD-3-Clause
- GFPGAN: Apache-2.0
- BasicSR: Apache-2.0

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest features
- Submit pull requests

---

Made with ❤️ for local AI image processing
