# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

AI Image Upscaler is a local AI-powered image upscaling application with a Gradio web interface. It supports Real-ESRGAN and GFPGAN models for image enhancement, face restoration, and animation generation.

## Commands

### Running the Application

```bash
# Web interface (Gradio UI at http://localhost:7860)
python app.py

# Command line interface
python cli.py -i input.jpg -o output.jpg                     # Basic upscale
python cli.py -i input.jpg -o output.jpg -m RealESRGAN_x4_anime  # Anime model
python cli.py -i input.jpg -o output.jpg --face-enhance      # With face enhancement
python cli.py -i ./input_folder -o ./output_folder --batch   # Batch processing
python cli.py --list-models                                  # List available models
```

### Docker (Windows recommended)

```bash
docker-compose build gpu && docker-compose up gpu    # GPU version
docker-compose build cpu && docker-compose up cpu    # CPU version
```

### Testing

```bash
python test_installation.py       # Verify installation
python test_memory_optimization.py  # Test memory settings
```

## Architecture

### Core Components

- **`app.py`** - Gradio web interface with two main features:
  - Image upscaling/enhancement tab
  - Animation generation tab (2D effects + AI video via Replicate API)

- **`upscaler_engine.py`** - Core processing engine:
  - `UpscalerEngine` class - loads/manages AI models (Real-ESRGAN, GFPGAN, CodeFormer)
  - `ImagePreprocessor` - denoise, color correction, sharpening
  - `ImagePostprocessor` - artifact reduction, unsharp mask
  - Auto-adjusts tile size based on GPU VRAM (128px for 8GB GPUs)
  - Parallel tile processing for CPU mode

- **`pipeline.py`** - Multi-step processing pipeline:
  - `ProcessingPipeline` class with presets: "balanced", "quality", "anime", "portrait", "restoration"
  - JSON-serializable configuration

- **`ai_animation_engine.py`** - 2D animation engine:
  - `AIAnimationEngine` - generates motion from prompts (zoom, pan, rotate, pulse, parallax, fade)
  - Optional CLIP model for scene understanding
  - `SceneAnalysis` - face detection, focal point, dominant colors

- **`ai_video_generator.py`** - Cloud video generation:
  - `ReplicateVideoGenerator` - Kling/Wan models via Replicate API for true AI video
  - `SimplifiedVideoGenerator` - fallback using CV transforms (free, geometric only)

### Available Models

| Model | Scale | Use Case |
|-------|-------|----------|
| `RealESRGAN_x4plus` | 4x | General photos (default) |
| `RealESRGAN_x2plus` | 2x | Conservative enhancement |
| `RealESRGAN_x4_anime` | 4x | Anime/illustrations |
| `RealESRNet_x4plus` | 4x | PSNR-oriented |
| `GFPGAN_v1.4` | 1x | Face restoration |
| `CodeFormer` | 1x | Realistic face enhancement |

### Memory Management

8GB GPU optimizations are critical to this codebase:
- Tile-based processing (default 128px for 8GB GPUs)
- FP16 half-precision on GPU
- Aggressive cache clearing between operations
- Auto-retry with smaller tiles on OOM
- Models unloaded after use

Key environment variables:
```bash
PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6,max_split_size_mb:64
REPLICATE_API_TOKEN=r8_xxx  # For AI video generation
```

### Data Flow

1. Image input (upload or path)
2. Pre-processing (denoise, color correct)
3. AI upscaling via tile processing
4. Optional face enhancement
5. Post-processing (sharpen, artifact reduction)
6. Optional animation generation

### Video Generation Providers

The system supports multiple AI video generation providers via `video_providers.py`:

| Provider | Env Variable | Models | Pricing |
|----------|--------------|--------|---------|
| Replicate | `REPLICATE_API_TOKEN` | Kling v2.1, Wan 2.5/2.2 | ~$0.05/sec |
| FAL.ai | `FAL_KEY` | Kling 2.6/2.1 Pro/Standard/Master | $0.05-0.12/sec |
| PiAPI | `PIAPI_KEY` | Kling 1.6-2.6, all versions | $0.03-0.10/sec |
| Kling Official | `KLING_ACCESS_KEY` + `KLING_SECRET_KEY` | Official Kling v2 | ~$0.05/sec |

Use `VideoGeneratorManager` to switch providers:
```python
from video_providers import get_video_manager, VideoProvider
manager = get_video_manager()
manager.set_provider(VideoProvider.FAL_AI)
result = manager.generate_video(image, "person waving hello", duration=5)
```

### Key Patterns

- **Lazy loading**: Models loaded on first use via `get_engine()`, `get_ai_animator()`, `get_video_manager()`
- **Cancellation**: `processing_cancelled` threading event for long operations
- **Progress callbacks**: Most processing functions accept `progress_callback(current, total)` or Gradio's `gr.Progress()`
- **Config persistence**: Settings stored in `config/settings.json` and `config/video_provider_settings.json`
- **Provider abstraction**: `BaseVideoProvider` class allows easy addition of new video generation APIs
