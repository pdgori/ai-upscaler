# CUDA Out of Memory - Troubleshooting Guide

## Problem
Your 8GB GPU is running out of memory when processing images. This happens because AI upscaling models are memory-intensive, and multiple models or large images can exceed available VRAM.

## Solutions Applied

### 1. Automatic Memory Optimizations (Already Implemented)
The following optimizations have been added to your code:

#### In `upscaler_engine.py`:
- **Reduced tile size for 8GB GPUs**: Changed from 256px to 192px
- **Aggressive memory clearing**: Added `torch.cuda.empty_cache()` and `gc.collect()` before/after operations
- **Environment variables**: Set `PYTORCH_CUDA_ALLOC_CONF` for better memory fragmentation handling
- **FP16 precision**: Uses half-precision (16-bit) floats on GPU to halve memory usage
- **Automatic retry**: If OOM occurs, automatically retries with smaller tile sizes
- **Memory cleanup in finally block**: Ensures cleanup even if errors occur

#### In `app.py`:
- **Per-request cleanup**: Clears GPU cache after each image processing request
- **Garbage collection**: Triggers Python's garbage collector to free unused memory

### 2. How to Use

#### Option A: Run with the new batch file (Recommended)
```batch
run_with_memory_optimization.bat
```
This sets all necessary environment variables automatically.

#### Option B: Manual Docker environment
Add to your `docker-compose.yml` or `Dockerfile`:
```yaml
environment:
  - PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128
  - PYTORCH_NO_CUDA_MEMORY_CACHING=1
```

#### Option C: Direct Python execution
```bash
# Windows PowerShell
$env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:128"
$env:PYTORCH_NO_CUDA_MEMORY_CACHING="1"
python app.py

# Linux/Mac
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:128"
export PYTORCH_NO_CUDA_MEMORY_CACHING="1"
python app.py
```

## Additional Manual Solutions

### 3. Reduce Image Size Before Upscaling
For very large images (>4 megapixels):
```python
# Resize input image first
max_dimension = 2000  # pixels
if max(img.shape[:2]) > max_dimension:
    scale = max_dimension / max(img.shape[:2])
    img = cv2.resize(img, None, fx=scale, fy=scale)
```

### 4. Use Smaller Upscaling Models
Instead of 4x upscaling, use 2x twice:
- Use `RealESRGAN_x2plus` instead of `RealESRGAN_x4plus`
- Process with 2x, then upscale again if needed

### 5. Lower Tile Size Manually
In the web interface, reduce the tile size slider:
- **Current default for 8GB**: 192px
- **If still failing**: Try 128px or 96px
- Smaller tiles = slower processing but less memory

### 6. Disable Face Enhancement for Large Images
Face enhancement loads an additional model into memory. For large images:
- Uncheck "Face Enhancement" option
- Process in two passes if needed

### 7. Process Images in Batches
Don't process multiple images simultaneously:
- Process one image at a time
- Wait for completion before starting the next
- Restart the application between large batch jobs

### 8. Close Other Applications
Free up system memory:
- Close browsers with many tabs
- Close other GPU-intensive applications (games, 3D software)
- Check Task Manager for memory usage

## Understanding the Error

```
Error: CUDA out of memory. Tried to allocate 8.20 GiB. 
GPU 0 has a total capacity of 8.00 GiB
```

This means:
- Your GPU has 8GB total VRAM
- The operation tried to allocate 8.2GB
- You're exceeding capacity by ~200MB

The modifications now ensure:
- Models use less memory (FP16, smaller tiles)
- Memory is cleared between operations
- Automatic fallback to smaller tiles on OOM

## Monitoring Memory Usage

To check GPU memory usage in real-time:

### Windows (PowerShell):
```powershell
# Continuous monitoring
while($true) { 
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv
    Start-Sleep 2 
}
```

### Linux/Mac:
```bash
watch -n 2 nvidia-smi
```

## Docker-Specific Settings

If running in Docker, modify `docker-compose.yml`:

```yaml
services:
  upscaler:
    # ... existing config ...
    environment:
      - PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128
      - PYTORCH_NO_CUDA_MEMORY_CACHING=1
      - CUDA_LAUNCH_BLOCKING=1
    shm_size: '2gb'  # Increase shared memory
```

Then restart:
```bash
docker-compose down
docker-compose up --build
```

## Emergency: Force CPU Mode

If GPU continues to fail, force CPU mode (slower but no memory limits):

Edit `upscaler_engine.py` line ~63:
```python
# Force CPU mode
self.device = "cpu"  # Change from auto-detection
```

Or set environment variable:
```bash
export CUDA_VISIBLE_DEVICES=""  # Hide GPU from PyTorch
```

## Verification

After applying fixes, you should see:
```
🖥️  GPU: [Your GPU] (8.0 GB VRAM)
ℹ️  8GB VRAM detected - using conservative tiles (192px)
🔧 Device: cuda, Tile size: 192px, FP16: True
```

If the error persists, try progressively smaller tile sizes (128px → 96px → 64px).

## Still Having Issues?

1. **Restart the application** after changes
2. **Clear GPU memory** manually before starting:
   ```python
   import torch
   torch.cuda.empty_cache()
   ```
3. **Check for memory leaks**: Monitor if memory keeps growing between requests
4. **Reduce output scale**: Use 2x instead of 4x upscaling
5. **Update GPU drivers**: Ensure latest NVIDIA drivers are installed

## Performance vs Memory Trade-offs

| Tile Size | Memory Usage | Speed | Quality |
|-----------|--------------|-------|---------|
| 64px      | Lowest       | Slow  | Good    |
| 128px     | Low          | Medium| Good    |
| 192px     | Medium       | Good  | Great   |
| 256px     | High         | Fast  | Great   |
| 384px+    | Very High    | Fastest| Best  |

**For 8GB GPUs**: Stick with 128-192px for best balance.
