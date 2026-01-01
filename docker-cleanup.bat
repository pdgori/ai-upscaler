@echo off
REM AI Image Upscaler - Docker Cleanup Script
REM Removes Docker images, containers, and volumes related to this project

echo ========================================
echo  AI Image Upscaler - Docker Cleanup
echo ========================================
echo.
echo This will remove all Docker resources for this project:
echo - Containers (ai-upscaler-gpu, ai-upscaler-cpu, ai-upscaler-cli)
echo - Images (ai-upscaler_gpu, ai-upscaler_cpu)
echo - Volumes (models, inputs, outputs)
echo.
set /p CONFIRM="Are you sure? (y/N): "
if /i not "%CONFIRM%"=="y" (
    echo Cancelled.
    pause
    exit /b 0
)

echo.
echo Stopping containers...
docker-compose down 2>nul

echo.
echo Removing containers...
docker rm -f ai-upscaler-gpu 2>nul
docker rm -f ai-upscaler-cpu 2>nul
docker rm -f ai-upscaler-cli 2>nul
docker rm -f ai-upscaler-cli-cpu 2>nul

echo.
echo Removing images...
docker rmi -f ai-upscaler_gpu 2>nul
docker rmi -f ai-upscaler_cpu 2>nul
docker rmi -f ai-upscaler-gpu 2>nul
docker rmi -f ai-upscaler-cpu 2>nul

echo.
set /p REMOVE_VOLUMES="Remove downloaded models and data? (y/N): "
if /i "%REMOVE_VOLUMES%"=="y" (
    echo Removing volumes...
    docker volume rm ai-upscaler_models 2>nul
    docker volume rm ai-upscaler_inputs 2>nul
    docker volume rm ai-upscaler_outputs 2>nul
    
    echo Removing local folders...
    rmdir /s /q models 2>nul
    rmdir /s /q inputs 2>nul
    rmdir /s /q outputs 2>nul
)

echo.
echo ========================================
echo  Cleanup Complete!
echo ========================================
echo.
echo To remove unused Docker resources system-wide:
echo   docker system prune -a
echo.
pause
