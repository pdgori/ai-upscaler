@echo off
REM AI Upscaler with Memory Optimization Settings
REM For 8GB GPUs experiencing CUDA out of memory errors

echo ========================================
echo AI Upscaler - Memory Optimized Launch
echo ========================================
echo.

REM Set PyTorch memory management environment variables
set PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6,max_split_size_mb:64,expandable_segments:True
set PYTORCH_NO_CUDA_MEMORY_CACHING=1
set CUDA_LAUNCH_BLOCKING=1
set CUDA_CACHE_MAXSIZE=134217728

REM Force garbage collection
set PYTHONHASHSEED=0

echo Memory optimization settings enabled:
echo - Expandable segments: True
echo - Max split size: 128MB
echo - Memory caching: Disabled
echo.

REM Run the application
echo Starting AI Upscaler...
python app.py

pause
