@echo off
REM AI Image Upscaler - Quick Docker Run
REM Runs the upscaler in Docker

echo ========================================
echo  AI Image Upscaler - Docker Run
echo ========================================
echo.

REM Check if Docker is running
docker info >nul 2>&1
if errorlevel 1 (
    echo ERROR: Docker is not running!
    echo Please start Docker Desktop and try again.
    pause
    exit /b 1
)

REM Check for NVIDIA GPU
nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo Starting CPU version...
    echo Note: Processing will be slower without GPU
    echo.
    docker-compose up cpu
) else (
    echo Starting GPU version...
    echo.
    docker-compose up gpu
)
