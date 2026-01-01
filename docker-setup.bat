@echo off
REM AI Image Upscaler - Docker Setup for Windows
REM This script helps you run the upscaler using Docker

echo ========================================
echo  AI Image Upscaler - Docker Setup
echo ========================================
echo.

REM Check if Docker is installed
docker --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Docker is not installed!
    echo.
    echo Please install Docker Desktop from:
    echo https://www.docker.com/products/docker-desktop/
    echo.
    echo After installation:
    echo 1. Start Docker Desktop
    echo 2. Wait for it to fully start
    echo 3. Run this script again
    echo.
    pause
    exit /b 1
)

echo Docker found: 
docker --version
echo.

REM Check if Docker is running
docker info >nul 2>&1
if errorlevel 1 (
    echo ERROR: Docker is not running!
    echo Please start Docker Desktop and try again.
    pause
    exit /b 1
)

echo Docker is running.
echo.

REM Create directories
echo Creating directories...
if not exist inputs mkdir inputs
if not exist outputs mkdir outputs
if not exist models mkdir models
echo Done.
echo.

REM Check for NVIDIA GPU
echo Checking for NVIDIA GPU...
nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo No NVIDIA GPU detected. Will use CPU version.
    set USE_GPU=0
) else (
    echo NVIDIA GPU detected!
    set USE_GPU=1
)
echo.

REM Ask user which version to build
echo ========================================
echo  Select Version to Build
echo ========================================
echo.
echo 1. GPU Version (requires NVIDIA GPU + nvidia-docker)
echo 2. CPU Version (works on any machine, slower)
echo 3. Both versions
echo.
set /p VERSION_CHOICE="Enter choice (1/2/3): "

if "%VERSION_CHOICE%"=="1" (
    echo.
    echo Building GPU version...
    docker-compose build gpu
    echo.
    echo To run: docker-compose up gpu
) else if "%VERSION_CHOICE%"=="2" (
    echo.
    echo Building CPU version...
    docker-compose build cpu
    echo.
    echo To run: docker-compose up cpu
) else if "%VERSION_CHOICE%"=="3" (
    echo.
    echo Building both versions...
    docker-compose build
    echo.
    echo To run GPU: docker-compose up gpu
    echo To run CPU: docker-compose up cpu
) else (
    echo Invalid choice.
    pause
    exit /b 1
)

echo.
echo ========================================
echo  Build Complete!
echo ========================================
echo.
echo To start the web interface:
echo   GPU: docker-compose up gpu
echo   CPU: docker-compose up cpu
echo.
echo Then open http://localhost:7860 in your browser
echo.
echo To stop: Press Ctrl+C or run: docker-compose down
echo.
pause
