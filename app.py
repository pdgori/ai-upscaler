"""
AI Image Upscaler - Web Interface
A local web-based image upscaler similar to DGB.LOL
"""

import gradio as gr
import numpy as np
import cv2
from PIL import Image
from pathlib import Path
import time
import os
import json
import threading

# Global flag to signal cancellation of processing
processing_cancelled = threading.Event()
current_process_lock = threading.Lock()

# Import our upscaler engine
from upscaler_engine import UpscalerEngine, ImagePreprocessor, ImagePostprocessor
from ai_animation_engine import AIAnimationEngine, AnimationStyle

# Import AI video generator
try:
    from ai_video_generator import ReplicateVideoGenerator, SimplifiedVideoGenerator, get_video_generator, AIVideoGenerator
    AI_VIDEO_AVAILABLE = True
except ImportError:
    AI_VIDEO_AVAILABLE = False
    print("⚠️ AI Video Generator not available")

# Initialize engines
engine = None
ai_animator = None
ai_video_gen = None

# Persistent state for upscaled image
current_upscaled_image = None

# Config file for persisting settings like API keys
CONFIG_FILE = Path("/app/config/settings.json") if Path("/app").exists() else Path("config/settings.json")

def load_config():
    """Load configuration from file"""
    try:
        CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
        if CONFIG_FILE.exists():
            with open(CONFIG_FILE, 'r') as f:
                return json.load(f)
    except Exception as e:
        print(f"⚠️ Could not load config: {e}")
    return {}

def save_config(config):
    """Save configuration to file"""
    try:
        CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(CONFIG_FILE, 'w') as f:
            json.dump(config, f, indent=2)
        return True
    except Exception as e:
        print(f"⚠️ Could not save config: {e}")
        return False

def get_replicate_api_key():
    """Get Replicate API key from config or environment"""
    # First check config file
    config = load_config()
    if config.get("replicate_api_key"):
        return config["replicate_api_key"]
    # Then check environment
    return os.environ.get("REPLICATE_API_TOKEN", "")

def set_replicate_api_key(api_key: str):
    """Save Replicate API key to config"""
    config = load_config()
    config["replicate_api_key"] = api_key
    # Also set in environment for current session
    if api_key:
        os.environ["REPLICATE_API_TOKEN"] = api_key
    return save_config(config)

def mask_api_key(key: str) -> str:
    """Mask API key for display (show first 8 and last 4 chars)"""
    if not key or len(key) < 16:
        return "Not set"
    return f"{key[:8]}...{key[-4:]}"

def get_api_key_status():
    """Get formatted status of API key"""
    key = get_replicate_api_key()
    if key:
        source = "config file" if load_config().get("replicate_api_key") else "environment variable"
        return f"✅ API Key active: `{mask_api_key(key)}` (from {source})"
    return "❌ No API key set. Enter your key below to enable AI Video Generation."

def get_engine():
    """Get or create the upscaler engine (lazy loading)"""
    global engine
    if engine is None:
        engine = UpscalerEngine()
    return engine


def get_ai_animator():
    """Get or create the AI animator (lazy loading)"""
    global ai_animator
    if ai_animator is None:
        ai_animator = AIAnimationEngine(use_clip=True)
    return ai_animator


def get_ai_video_generator(api_token: str = None):
    """Get or create the AI video generator (lazy loading)"""
    global ai_video_gen
    # Always check for the latest token
    token = api_token or get_replicate_api_key()
    
    if AI_VIDEO_AVAILABLE and token:
        # Create new generator with token (or recreate if token changed)
        ai_video_gen = ReplicateVideoGenerator(api_token=token)
    elif AI_VIDEO_AVAILABLE:
        ai_video_gen = get_video_generator(prefer_cloud=False)
    
    return ai_video_gen


# Model configurations matching DGB.LOL style
MODEL_CHOICES = {
    "✨ Enhance Only (No Upscale)": "enhance_only",
    "🎯 Balanced (4x)": "RealESRGAN_x4plus",
    "🔍 Detailed (4x)": "RealESRGAN_x4plus",
    "🎨 Anime/Cartoon (4x)": "RealESRGAN_x4_anime",
    "⚡ Fast (2x)": "RealESRGAN_x2plus",
    "👤 Face Enhancement": "GFPGAN_v1.4",
    "🖼️ PSNR-Oriented (4x)": "RealESRNet_x4plus",
}

SCALE_OPTIONS = ["1x (Original Size)", "Auto (Model Default)", "2x", "3x", "4x", "6x", "8x"]

# Target resolution options (for downscaling or specific output size)
TARGET_RESOLUTION_OPTIONS = [
    "None (Use Scale Factor)",
    "640x480 (SD)",
    "1280x720 (720p HD)",
    "1920x1080 (1080p Full HD)",
    "2560x1440 (1440p 2K)",
    "3840x2160 (4K UHD)",
    "Custom..."
]

# Animation mode choices
ANIMATION_MODE_CHOICES = [
    "🎬 2D Animation (Fast, Free)",
    "🤖 AI Video Generation (Realistic, Paid - requires Replicate API)"
]

# Hint for prompts
ANIMATION_PROMPT_HINT = """
**For 2D Animation (Free):** Use motion keywords like:
- zoom in/out, pan left/right, rotate
- breathing, pulse, parallax

**For AI Video Generation (Paid):** Describe what should happen:
- "woman drinking wine"
- "person waving hello"  
- "man turning his head"
- "dog wagging tail"
"""


def create_animation_video(image: np.ndarray, prompt: str, duration: int = 3, fps: int = 24) -> str:
    """
    Create an animation video from the image based on the prompt
    Returns path to the generated video file
    """
    import tempfile
    import os
    from PIL import Image
    
    # Convert PIL Image to numpy array if needed
    if isinstance(image, Image.Image):
        image = np.array(image)
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    prompt_lower = prompt.lower()
    h, w = image.shape[:2]
    total_frames = duration * fps
    
    # Create temporary directory for frames
    temp_dir = tempfile.mkdtemp()
    output_path = os.path.join(temp_dir, "animation.mp4")
    
    # Generate frames based on prompt
    frames = []
    
    for frame_idx in range(total_frames):
        progress = frame_idx / total_frames
        frame = image.copy()
        
        if 'zoom' in prompt_lower:
            # Zoom in/out effect
            zoom_factor = 1.0
            if 'in' in prompt_lower:
                zoom_factor = 1.0 + (progress * 0.2)  # Zoom in by 20%
            elif 'out' in prompt_lower:
                zoom_factor = 1.2 - (progress * 0.2)  # Zoom out
            
            # Calculate crop/resize for zoom
            new_h, new_w = int(h * zoom_factor), int(w * zoom_factor)
            resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
            
            # Center crop to original size
            start_y = (new_h - h) // 2
            start_x = (new_w - w) // 2
            frame = resized[start_y:start_y+h, start_x:start_x+w]
            
        elif 'pan' in prompt_lower:
            # Pan effect
            shift_amount = int(w * 0.15 * progress)  # Pan by 15% of width
            
            if 'left' in prompt_lower:
                # Expand canvas and shift
                M = np.float32([[1, 0, -shift_amount], [0, 1, 0]])
            elif 'right' in prompt_lower:
                M = np.float32([[1, 0, shift_amount], [0, 1, 0]])
            elif 'up' in prompt_lower:
                M = np.float32([[1, 0, 0], [0, 1, -shift_amount]])
            elif 'down' in prompt_lower:
                M = np.float32([[1, 0, 0], [0, 1, shift_amount]])
            else:
                M = np.float32([[1, 0, -shift_amount], [0, 1, 0]])
            
            frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            
        elif 'breathing' in prompt_lower or 'pulse' in prompt_lower:
            # Breathing/pulsing effect
            sine_wave = np.sin(progress * np.pi * 4)  # 2 full cycles
            scale = 1.0 + (sine_wave * 0.03)  # 3% scale variation
            
            new_h, new_w = int(h * scale), int(w * scale)
            resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
            
            # Center crop/pad
            if scale > 1.0:
                start_y = (new_h - h) // 2
                start_x = (new_w - w) // 2
                frame = resized[start_y:start_y+h, start_x:start_x+w]
            else:
                pad_y = (h - new_h) // 2
                pad_x = (w - new_w) // 2
                frame = cv2.copyMakeBorder(resized, pad_y, h-new_h-pad_y, pad_x, w-new_w-pad_x, cv2.BORDER_REFLECT)
                
        elif 'rotate' in prompt_lower or 'spin' in prompt_lower:
            # Rotation effect
            angle = progress * 360 if 'full' in prompt_lower else progress * 15
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            
        elif 'parallax' in prompt_lower or '3d' in prompt_lower:
            # 3D parallax effect with layered movement
            shift = int(10 * np.sin(progress * np.pi * 2))
            M = np.float32([[1, 0, shift], [0, 1, shift//2]])
            frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            
        elif 'fade' in prompt_lower:
            # Fade in/out effect
            if 'in' in prompt_lower:
                alpha = progress
            elif 'out' in prompt_lower:
                alpha = 1.0 - progress
            else:
                # Fade in then out
                alpha = np.sin(progress * np.pi)
            
            frame = cv2.convertScaleAbs(frame, alpha=alpha, beta=0)
        
        frames.append(frame)
    
    # Write video using OpenCV
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    
    for frame in frames:
        video_writer.write(frame)
    
    video_writer.release()
    
    return output_path


def check_cancelled():
    """Check if processing has been cancelled"""
    return processing_cancelled.is_set()

def cancel_processing():
    """Signal cancellation to any running process"""
    global processing_cancelled
    processing_cancelled.set()
    return "🛑 Cancellation requested..."

def reset_cancellation():
    """Reset cancellation flag for new processing"""
    global processing_cancelled
    processing_cancelled.clear()

def parse_target_resolution(target_res: str, custom_width: int, custom_height: int):
    """Parse target resolution string and return (width, height) or None"""
    if target_res == "None (Use Scale Factor)" or not target_res:
        return None
    if target_res == "Custom...":
        if custom_width > 0 and custom_height > 0:
            return (custom_width, custom_height)
        return None
    # Parse format like "1920x1080 (1080p Full HD)"
    try:
        res_part = target_res.split(" ")[0]  # Get "1920x1080"
        w, h = map(int, res_part.split("x"))
        return (w, h)
    except:
        return None

def resize_to_target(image: np.ndarray, target_width: int, target_height: int, maintain_aspect: bool = True) -> np.ndarray:
    """Resize image to target resolution, optionally maintaining aspect ratio"""
    h, w = image.shape[:2]
    
    if maintain_aspect:
        # Calculate scale to fit within target while maintaining aspect ratio
        scale = min(target_width / w, target_height / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
    else:
        new_w, new_h = target_width, target_height
    
    # Use LANCZOS for downscaling (better quality), CUBIC for upscaling
    if new_w < w or new_h < h:
        interpolation = cv2.INTER_LANCZOS4  # Best for downscaling
    else:
        interpolation = cv2.INTER_CUBIC
    
    return cv2.resize(image, (new_w, new_h), interpolation=interpolation)

def process_image(
    input_image,
    model_choice: str,
    scale_choice: str,
    target_resolution: str,
    custom_width: int,
    custom_height: int,
    maintain_aspect: bool,
    enhance_before: bool,
    face_enhance: bool,
    face_enhance_model: str,
    face_fidelity: float,
    denoise_strength: float,
    sharpen_strength: float,
    auto_color: bool,
    tile_size: int,
    progress=gr.Progress()
):
    """Main image processing function - upscaling/downscaling"""
    global current_upscaled_image
    
    # Reset cancellation flag at start
    reset_cancellation()
    
    if input_image is None:
        return None, "❌ Please upload an image first!"
    
    try:
        with current_process_lock:
            start_time = time.time()
            progress(0.1, desc="Initializing...")
            
            if check_cancelled():
                return None, "🛑 Processing cancelled"
        
        # Get model name from choice
        model_name = MODEL_CHOICES.get(model_choice, "RealESRGAN_x4plus")
        
        # Parse target resolution
        target_res = parse_target_resolution(target_resolution, custom_width, custom_height)
        
        # Convert PIL Image to numpy array (BGR for OpenCV)
        img = np.array(input_image)
        if len(img.shape) == 2:  # Grayscale
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:  # RGBA
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        else:  # RGB
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        
        original_shape = img.shape[:2]
        
        if check_cancelled():
            return None, "🛑 Processing cancelled"
        
        # Pre-processing
        progress(0.2, desc="Pre-processing...")
        
        if enhance_before:
            if denoise_strength > 0:
                img = ImagePreprocessor.denoise(img, denoise_strength)
            if auto_color:
                img = ImagePreprocessor.auto_color_correct(img)
        
        # Determine output scale
        if scale_choice == "Auto (Model Default)":
            output_scale = None
        elif scale_choice == "1x (Original Size)":
            output_scale = 1
        else:
            output_scale = float(scale_choice.replace("x", ""))
        
        # Determine which face enhancement model to use
        use_codeformer = "CodeFormer" in face_enhance_model if face_enhance else False
        
        # Check if enhancement-only mode
        if model_name == "enhance_only":
            progress(0.5, desc="Enhancing without upscaling...")
            output = img.copy()
            
            if check_cancelled():
                return None, "🛑 Processing cancelled"
            
            # Apply face enhancement if requested
            if face_enhance:
                try:
                    upscaler = get_engine()
                    if use_codeformer:
                        progress(0.6, desc=f"Enhancing faces with CodeFormer (fidelity={face_fidelity})...")
                        output = upscaler.enhance_face_codeformer(output, fidelity_weight=face_fidelity)
                    else:
                        progress(0.6, desc="Enhancing faces with GFPGAN...")
                        face_model = upscaler.load_model("GFPGAN_v1.4")
                        _, _, output = face_model.enhance(
                            output,
                            has_aligned=False,
                            only_center_face=False,
                            paste_back=True
                        )
                        upscaler.unload_model("GFPGAN_v1.4")
                except Exception as e:
                    print(f"⚠️  Face enhancement failed: {e}")
            
            model_name = "Enhancement Only"
        else:
            # Upscale
            progress(0.4, desc=f"Upscaling with {model_name}...")
            
            if check_cancelled():
                return None, "🛑 Processing cancelled"
            
            upscaler = get_engine()
            
            output = upscaler.upscale(
                img,
                model_name=model_name,
                output_scale=output_scale,
                face_enhance=False,  # We'll handle face enhancement separately
                tile_size=tile_size
            )
            
            # Apply face enhancement after upscaling
            if face_enhance and model_name != "GFPGAN_v1.4":
                try:
                    if use_codeformer:
                        progress(0.7, desc=f"Enhancing faces with CodeFormer (fidelity={face_fidelity})...")
                        output = upscaler.enhance_face_codeformer(output, fidelity_weight=face_fidelity)
                    else:
                        progress(0.7, desc="Enhancing faces with GFPGAN...")
                        face_model = upscaler.load_model("GFPGAN_v1.4")
                        _, _, output = face_model.enhance(
                            output,
                            has_aligned=False,
                            only_center_face=False,
                            paste_back=True
                        )
                        upscaler.unload_model("GFPGAN_v1.4")
                except Exception as e:
                    print(f"⚠️  Face enhancement failed: {e}")
        
        # Post-processing
        progress(0.8, desc="Post-processing...")
        
        if check_cancelled():
            return None, "🛑 Processing cancelled"
        
        if sharpen_strength > 0:
            output = ImagePostprocessor.unsharp_mask(output, strength=sharpen_strength)
        
        # Apply target resolution (resize/downscale if specified)
        pre_resize_shape = output.shape[:2]
        resize_applied = False
        if target_res:
            target_w, target_h = target_res
            current_h, current_w = output.shape[:2]
            # Only resize if dimensions are different
            if current_w != target_w or current_h != target_h:
                progress(0.9, desc=f"Resizing to {target_w}x{target_h}...")
                output = resize_to_target(output, target_w, target_h, maintain_aspect)
                resize_applied = True
        
        # Convert back to RGB for display
        output_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
        output_pil = Image.fromarray(output_rgb)
        
        # Store for animation generation
        current_upscaled_image = output.copy()
        
        # Calculate stats
        elapsed_time = time.time() - start_time
        output_shape = output.shape[:2]
        
        # Face enhancement info
        face_info = "No"
        if face_enhance:
            if use_codeformer:
                face_info = f"CodeFormer (fidelity={face_fidelity})"
            else:
                face_info = "GFPGAN"
        
        # Determine operation type for stats
        operation_type = "Upscaling"
        if resize_applied:
            if output_shape[0] < pre_resize_shape[0] or output_shape[1] < pre_resize_shape[1]:
                operation_type = "Upscale + Downscale"
            else:
                operation_type = "Upscale + Resize"
        
        stats = f"""✅ **Processing Complete!**
        
| Metric | Value |
|--------|-------|
| Operation | {operation_type} |
| Model | {model_name} |
| Original Size | {original_shape[1]} x {original_shape[0]} |
| Output Size | {output_shape[1]} x {output_shape[0]} |
| Size Change | {output_shape[1] / original_shape[1]:.2f}x width, {output_shape[0] / original_shape[0]:.2f}x height |
| Processing Time | {elapsed_time:.2f}s |
| Face Enhancement | {face_info} |
| Pre-Enhancement | {'Yes' if enhance_before else 'No'} |
| Target Resolution | {f'{target_res[0]}x{target_res[1]}' if target_res else 'None'} |
"""
        
        progress(1.0, desc="Done!")
        
        # Clear GPU memory after processing to prevent accumulation
        if hasattr(upscaler, 'device') and upscaler.device == "cuda":
            import torch
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            import gc
            gc.collect()
        
        return output_pil, stats
        
    except Exception as e:
        # Clean up on error
        if hasattr(upscaler, 'device') and upscaler.device == "cuda":
            import torch
            torch.cuda.empty_cache()
        return None, f"❌ **Error:** {str(e)}"


# Video quality presets (resolution and settings)
VIDEO_QUALITY_PRESETS = {
    "720p (HD)": {"width": 1280, "height": 720, "bitrate": "4M", "crf": 23},
    "1080p (Full HD)": {"width": 1920, "height": 1080, "bitrate": "8M", "crf": 20},
    "1440p (2K)": {"width": 2560, "height": 1440, "bitrate": "12M", "crf": 18},
    "Original": {"width": None, "height": None, "bitrate": "8M", "crf": 20},
}

# Store preview frames for live preview
preview_frames = []


def encode_video_ffmpeg(frames: list, output_path: str, fps: int, quality_preset: dict) -> str:
    """
    Encode video using ffmpeg for better compression (H.264).
    Falls back to OpenCV if ffmpeg is not available.
    """
    import subprocess
    import tempfile
    import os
    
    h, w = frames[0].shape[:2]
    target_w = quality_preset.get("width") or w
    target_h = quality_preset.get("height") or h
    crf = quality_preset.get("crf", 20)
    
    # Maintain aspect ratio
    if quality_preset.get("width"):
        scale_factor = min(target_w / w, target_h / h)
        target_w = int(w * scale_factor)
        target_h = int(h * scale_factor)
        # Ensure even dimensions for H.264
        target_w = target_w - (target_w % 2)
        target_h = target_h - (target_h % 2)
    else:
        target_w = w - (w % 2)
        target_h = h - (h % 2)
    
    try:
        # Check if ffmpeg is available
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        
        # Create temp file for raw frames
        temp_dir = tempfile.mkdtemp()
        raw_path = os.path.join(temp_dir, "raw.mp4")
        
        # Write raw video first with OpenCV
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(raw_path, fourcc, fps, (w, h))
        for frame in frames:
            video_writer.write(frame)
        video_writer.release()
        
        # Re-encode with ffmpeg for better compression
        ffmpeg_cmd = [
            "ffmpeg", "-y",
            "-i", raw_path,
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", str(crf),
            "-vf", f"scale={target_w}:{target_h}",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            output_path
        ]
        subprocess.run(ffmpeg_cmd, capture_output=True, check=True)
        
        # Cleanup temp file
        os.remove(raw_path)
        
        return output_path
        
    except (subprocess.CalledProcessError, FileNotFoundError):
        # Fallback to OpenCV encoding
        print("⚠️ ffmpeg not available, using OpenCV encoding")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        
        # Resize frames if needed
        if target_w != w or target_h != h:
            resized_frames = [cv2.resize(f, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4) for f in frames]
        else:
            resized_frames = frames
        
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, (target_w, target_h))
        for frame in resized_frames:
            video_writer.write(frame)
        video_writer.release()
        
        return output_path


def generate_animation_with_preview(
    animation_image,
    animation_prompt: str,
    animation_mode: str,
    animation_style: str,
    video_quality: str,
    animation_duration: str,  # Now a string like "5 seconds" or "10 seconds"
    motion_intensity: int,
    use_ai_intelligence: bool,
    progress=gr.Progress()
):
    """
    Generator function that yields progress updates during animation generation.
    Yields (progress_value, status_text, final_video) tuples.
    Supports both 2D animation and AI video generation modes.
    """
    global current_upscaled_image, preview_frames
    preview_frames = []
    
    # Parse duration from dropdown (e.g., "5 seconds" -> 5)
    duration_seconds = 5  # default
    if isinstance(animation_duration, str):
        if "10" in animation_duration:
            duration_seconds = 10
        elif "5" in animation_duration:
            duration_seconds = 5
    elif isinstance(animation_duration, (int, float)):
        duration_seconds = int(animation_duration)
    
    # Use uploaded image if provided, otherwise use upscaled image
    source_image = animation_image if animation_image is not None else current_upscaled_image
    
    if source_image is None:
        yield 0, "❌ Please upload an image or upscale an image first before generating animation!", None
        return
    
    if not animation_prompt or not animation_prompt.strip():
        yield 0, "❌ Please enter an animation prompt!", None
        return
    
    try:
        import tempfile
        import os
        from PIL import Image
        
        start_time = time.time()
        quality_preset = VIDEO_QUALITY_PRESETS.get(video_quality, VIDEO_QUALITY_PRESETS["720p (HD)"])
        
        # Create temporary output path
        temp_dir = tempfile.mkdtemp()
        output_path = os.path.join(temp_dir, "animation.mp4")
        
        # Convert source to numpy array if needed
        if isinstance(source_image, Image.Image):
            source_np = np.array(source_image)
            if len(source_np.shape) == 3 and source_np.shape[2] == 3:
                source_np = cv2.cvtColor(source_np, cv2.COLOR_RGB2BGR)
        else:
            source_np = source_image
        
        h, w = source_np.shape[:2]
        
        # Check if AI Video Generation mode is selected
        is_ai_video_mode = "AI Video" in animation_mode

        if is_ai_video_mode:
            # ========================================
            # AI VIDEO GENERATION MODE (Multi-Provider)
            # Uses Kling, Wan via Replicate, FAL.ai, PiAPI, or Official Kling API
            # ========================================

            try:
                from video_providers import get_video_manager, VideoGenerationResult
                video_manager = get_video_manager()
            except ImportError:
                yield 0, "❌ Video providers module not found. Please check installation.", None
                return

            # Check if any provider is available
            provider = video_manager.get_current_provider()
            provider_info = video_manager.get_provider_info()

            if not provider.is_available():
                # Try to find any available provider
                available = [p for p in video_manager.get_available_providers() if p[2]]
                if not available:
                    yield None, f"""❌ **No AI Video Provider Configured**

To animate images with AI (make a person actually drink, wave, etc.), you need an API key from one of these providers:

**Available Providers:**
- **Replicate**: [replicate.com/account/api-tokens](https://replicate.com/account/api-tokens)
- **FAL.ai**: [fal.ai/dashboard/keys](https://fal.ai/dashboard/keys)
- **PiAPI**: [piapi.ai/workspace](https://piapi.ai/workspace)
- **Kling Official**: [app.klingai.com/global/dev/api-key](https://app.klingai.com/global/dev/api-key)

**Setup:** Go to the "AI Video Provider Settings" section above to configure your API key.

**Pricing:** ~$0.05-0.15 per second of video

**Alternative:** Use "2D Animation (Fast)" mode for free motion effects.
""", None
                    return

            yield 5, f"""🤖 **AI Video Generation Mode**

⏳ Initializing {provider_info['name']}...

| Setting | Value |
|---------|-------|
| Provider | {provider_info['name']} |
| Model | {provider_info.get('selected_model', 'Default')} |
| Prompt | {animation_prompt} |
| Duration | {duration_seconds}s |
""", None

            # Determine resolution from quality preset
            resolution = "720p"
            if quality_preset.get("width", 0) >= 1920:
                resolution = "1080p"
            elif quality_preset.get("width", 0) <= 720:
                resolution = "480p"

            # Get model info for cost estimate
            selected_model_info = next(
                (m for m in provider_info.get('models', []) if m['key'] == provider_info.get('selected_model')),
                {'price_per_sec': 0.05, 'name': 'Default'}
            )
            estimated_cost = selected_model_info.get('price_per_sec', 0.05) * duration_seconds

            yield 10, f"""🤖 **AI Video Generation**

🎬 Uploading image to {provider_info['name']}...

| Setting | Value |
|---------|-------|
| Provider | {provider_info['name']} |
| Model | {selected_model_info.get('name', 'Default')} |
| Prompt | {animation_prompt} |
| Duration | {duration_seconds}s |
| Resolution | {resolution} |

⏳ **Estimated time: 1-3 minutes**
💰 **Estimated cost: ~${estimated_cost:.2f}**

The AI will animate YOUR image based on the prompt!
""", None

            # Progress callback
            def progress_update(prog, msg):
                pass  # Progress updates handled via yield

            yield 20, f"""🎬 **Generating AI Video...**

⏳ **Please wait ~1-3 minutes**

| Status | Processing |
|--------|------------|
| Provider | {provider_info['name']} |
| Model | {selected_model_info.get('name', 'Default')} |
| Prompt | {animation_prompt} |
| Duration | {duration_seconds}s |

🔄 The AI is now animating your image...
This is the longest step - the cloud AI is creating motion frame by frame.
""", None

            # Generate video using the manager
            result = video_manager.generate_video(
                image=source_np,
                prompt=animation_prompt,
                duration=duration_seconds,
                resolution=resolution,
                progress_callback=progress_update
            )

            if not result.success or result.video_path is None:
                error_msg = result.error_message or "Unknown error"
                yield 0, f"""❌ **AI Video generation failed**

**Error:** {error_msg}

**Common issues:**
- Invalid API token
- Rate limited (wait a minute and try again)
- Network error
- Image format not supported

**Try:**
1. Check your API key in "AI Video Provider Settings"
2. Try a different provider
3. Use "2D Animation (Fast)" mode as an alternative
""", None
                return

            elapsed_time = time.time() - start_time
            file_size = os.path.getsize(result.video_path) / (1024 * 1024)

            final_stats = f"""✅ **AI Video Generation Complete!**

| Metric | Value |
|--------|-------|
| Provider | {result.provider} |
| Model | {result.model_used} |
| Prompt | {animation_prompt} |
| Duration | {result.duration_seconds}s |
| Resolution | {resolution} |
| File Size | {file_size:.2f} MB |
| Processing Time | {elapsed_time:.1f}s |
| Est. Cost | ~${result.estimated_cost:.2f} |

🎉 **Your image has been animated by AI!**
The subject should now be performing: "{animation_prompt}"
"""
            yield 100, final_stats, result.video_path
            return
        
        # ========================================
        # 2D ANIMATION MODE (Fast)
        # ========================================
        
        # Optimize: resize source for faster processing if target is smaller
        target_w = quality_preset.get("width") or w
        target_h = quality_preset.get("height") or h
        
        if target_w and (target_w < w or target_h < h):
            scale_factor = min(target_w / w, target_h / h)
            new_w = int(w * scale_factor)
            new_h = int(h * scale_factor)
            # Ensure even dimensions
            new_w = new_w - (new_w % 2)
            new_h = new_h - (new_h % 2)
            source_np = cv2.resize(source_np, (new_w, new_h), interpolation=cv2.INTER_AREA)
            h, w = new_h, new_w
            yield 5, f"📐 Optimized to {w}x{h} for faster processing", None
        
        # Use 24fps for smooth animation
        fps = 24
        duration = float(duration_seconds)
        total_frames = int(fps * duration)
        
        if use_ai_intelligence:
            yield 10, "🔄 Loading AI animation engine...", None
            animator = get_ai_animator()
            
            # Load CLIP if requested
            if animator.use_clip:
                animator.load_models()
            
            yield 20, "🔍 Analyzing scene...", None
            scene = animator.analyze_scene(source_np)
            
            yield 30, "💭 Interpreting animation prompt...", None
            motion_plan = animator.interpret_prompt(animation_prompt, scene)
            motion_plan["duration"] = duration
            motion_plan["fps"] = fps
            
            motion_type = motion_plan.get("type", "unknown")
            
            # OPTIMIZED: Pre-compute transformation matrices where possible
            frames = []
            preview_interval = max(1, total_frames // 8)  # Show ~8 previews (reduced for speed)
            
            # Disable temporal smoothing for faster processing
            original_smoothing = animator.temporal_smoothing
            animator.temporal_smoothing = False
            
            frame_gen_start = time.time()
            
            for frame_idx in range(total_frames):
                t = frame_idx / (total_frames - 1) if total_frames > 1 else 0
                t_eased = animator.easing_function(t, "ease_in_out")
                
                # OPTIMIZED: Don't copy if we're not modifying in place
                frame = source_np.copy()
                
                # Apply motion based on type (optimized versions)
                if motion_type == "zoom":
                    frame = animator._apply_zoom(frame, motion_plan, t_eased)
                elif motion_type == "pan":
                    frame = animator._apply_pan(frame, motion_plan, t_eased)
                elif motion_type == "rotate":
                    frame = animator._apply_rotation(frame, motion_plan, t_eased)
                elif motion_type == "pulse":
                    frame = animator._apply_pulse(frame, motion_plan, t)
                elif motion_type == "parallax":
                    frame = animator._apply_parallax(frame, motion_plan, t_eased)
                elif motion_type == "fade":
                    frame = animator._apply_fade(frame, motion_plan, t_eased)
                
                frames.append(frame)
                
                # Yield progress at intervals
                if frame_idx % preview_interval == 0 or frame_idx == total_frames - 1:
                    progress_pct = int(30 + (frame_idx + 1) / total_frames * 60)  # 30-90%
                    elapsed = time.time() - frame_gen_start
                    fps_rate = (frame_idx + 1) / elapsed if elapsed > 0 else 0
                    status = f"🎬 Generating: {frame_idx + 1}/{total_frames} frames\n⚡ Speed: {fps_rate:.1f} fps\n📊 Quality: {video_quality}\n🎭 Motion: {motion_type}"
                    yield progress_pct, status, None
            
            # Restore smoothing setting
            animator.temporal_smoothing = original_smoothing
            
            # Encode video with compression
            yield 92, f"📹 Encoding {video_quality} video with H.264...", None
            
            output_path = encode_video_ffmpeg(frames, output_path, fps, quality_preset)
            
            # Unload models to free memory
            animator.unload_models()
            
        else:
            # Use simple animation (legacy) with preview
            yield 10, "🎬 Generating simple animation...", None
            
            # Simple fast animation
            frames = []
            prompt_lower = animation_prompt.lower()
            
            for frame_idx in range(total_frames):
                progress_t = frame_idx / total_frames
                frame = source_np.copy()
                
                if 'zoom' in prompt_lower:
                    zoom_factor = 1.0 + (progress_t * 0.2) if 'in' in prompt_lower else 1.2 - (progress_t * 0.2)
                    new_h, new_w = int(h * zoom_factor), int(w * zoom_factor)
                    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)  # INTER_LINEAR is faster
                    start_y, start_x = (new_h - h) // 2, (new_w - w) // 2
                    frame = resized[max(0,start_y):start_y+h, max(0,start_x):start_x+w]
                elif 'pan' in prompt_lower:
                    shift = int(w * 0.15 * progress_t)
                    M = np.float32([[1, 0, -shift if 'left' in prompt_lower else shift], [0, 1, 0]])
                    frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)
                
                frames.append(frame)
            
            output_path = encode_video_ffmpeg(frames, output_path, fps, quality_preset)
        
        elapsed_time = time.time() - start_time
        file_size = os.path.getsize(output_path) / (1024 * 1024)  # MB
        
        final_stats = f"""✅ **Animation Complete!**
        
| Metric | Value |
|--------|-------|
| Prompt | {animation_prompt} |
| Quality | {video_quality} |
| Duration | {duration}s @ {fps}fps |
| Total Frames | {total_frames} |
| File Size | {file_size:.2f} MB |
| Processing Time | {elapsed_time:.2f}s |
| Avg Speed | {total_frames/elapsed_time:.1f} fps |
"""
        
        # Clear GPU memory
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            import gc
            gc.collect()
        
        # Final yield with the completed video
        yield 100, final_stats, output_path
        
    except Exception as e:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        import traceback
        traceback.print_exc()
        yield 0, f"❌ **Error:** {str(e)}", None


def generate_animation_only(
    animation_image,
    animation_prompt: str,
    animation_style: str,
    use_ai_intelligence: bool,
    progress=gr.Progress()
):
    """Generate animation from uploaded or upscaled image (non-generator version for compatibility)"""
    global current_upscaled_image
    
    # Use uploaded image if provided, otherwise use upscaled image
    source_image = animation_image if animation_image is not None else current_upscaled_image
    
    if source_image is None:
        return None, "❌ Please upload an image or upscale an image first before generating animation!"
    
    if not animation_prompt or not animation_prompt.strip():
        return None, "❌ Please enter an animation prompt!"
    
    try:
        import tempfile
        import os
        
        start_time = time.time()
        
        # Create temporary output path
        temp_dir = tempfile.mkdtemp()
        output_path = os.path.join(temp_dir, "animation.mp4")
        
        if use_ai_intelligence:
            progress(0.1, desc="Loading AI animation engine...")
            animator = get_ai_animator()
            
            # Load CLIP if requested
            if animator.use_clip:
                animator.load_models()
            
            # Create AI-powered animation
            def ai_progress(current, total, desc=""):
                progress_val = 0.1 + (current / 100.0) * 0.85
                progress(progress_val, desc=desc)
            
            output_path = animator.create_video(
                source_image,
                animation_prompt,
                output_path,
                style=animation_style.lower(),
                progress_callback=ai_progress
            )
            
            # Unload models to free memory
            animator.unload_models()
            
        else:
            # Use simple animation (legacy)
            progress(0.3, desc="Generating animation...")
            output_path = create_animation_video(
                source_image, 
                animation_prompt, 
                duration=3, 
                fps=24
            )
        
        elapsed_time = time.time() - start_time
        
        stats = f"""✅ **Animation Complete!**
        
| Metric | Value |
|--------|-------|
| Prompt | {animation_prompt} |
| Style | {animation_style} |
| AI Intelligence | {'Yes' if use_ai_intelligence else 'No (Simple)'} |
| Duration | 3 seconds @ 24fps |
| Processing Time | {elapsed_time:.2f}s |
| Quality | {'High (AI-enhanced)' if use_ai_intelligence else 'Standard'} |
"""
        
        progress(1.0, desc="Animation ready!")
        
        # Clear GPU memory
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            import gc
            gc.collect()
        
        return output_path, stats
        
    except Exception as e:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        import traceback
        traceback.print_exc()
        return None, f"❌ **Error:** {str(e)}"


def create_interface():
    """Create the Gradio interface"""
    
    # Custom CSS for better styling
    custom_css = """
    .gradio-container {
        font-family: 'Segoe UI', Arial, sans-serif !important;
    }
    .main-title {
        text-align: center;
        color: #2C3E50;
        margin-bottom: 10px;
    }
    .subtitle {
        text-align: center;
        color: #7F8C8D;
        font-size: 14px;
        margin-bottom: 20px;
    }
    """
    
    with gr.Blocks(css=custom_css, title="AI Image Upscaler") as demo:
        # Header
        gr.HTML("""
        <div class="main-title">
            <h1>🖼️ AI Image Upscaler</h1>
        </div>
        <div class="subtitle">
            <p>Local AI-powered image enhancement • Supports 2x-8x upscaling • Face restoration included</p>
        </div>
        """)
        
        with gr.Row():
            # Left column - Input
            with gr.Column(scale=1):
                input_image = gr.Image(
                    label="📤 Upload Image",
                    type="pil",
                    height=400
                )
                
                with gr.Accordion("🎛️ Model Settings", open=True):
                    model_choice = gr.Dropdown(
                        choices=list(MODEL_CHOICES.keys()),
                        value="🎯 Balanced (4x)",
                        label="Upscaler Model"
                    )
                    
                    scale_choice = gr.Dropdown(
                        choices=SCALE_OPTIONS,
                        value="Auto (Model Default)",
                        label="Output Scale",
                        info="Scale factor for upscaling"
                    )
                
                with gr.Accordion("📐 Target Resolution", open=False):
                    gr.Markdown("*Set a specific output resolution (can downscale 4K → 1080p)*")
                    target_resolution = gr.Dropdown(
                        choices=TARGET_RESOLUTION_OPTIONS,
                        value="None (Use Scale Factor)",
                        label="Target Resolution",
                        info="Final output size after scaling"
                    )
                    
                    with gr.Row():
                        custom_width = gr.Number(
                            label="Custom Width",
                            value=1920,
                            minimum=1,
                            maximum=8192,
                            visible=True
                        )
                        custom_height = gr.Number(
                            label="Custom Height",
                            value=1080,
                            minimum=1,
                            maximum=8192,
                            visible=True
                        )
                    
                    maintain_aspect = gr.Checkbox(
                        label="Maintain Aspect Ratio",
                        value=True,
                        info="Keep proportions when resizing"
                    )
                    
                    # Show/hide custom fields based on selection
                    def toggle_custom_fields(target_res):
                        show_custom = target_res == "Custom..."
                        return gr.update(visible=show_custom), gr.update(visible=show_custom)
                    
                    target_resolution.change(
                        fn=toggle_custom_fields,
                        inputs=[target_resolution],
                        outputs=[custom_width, custom_height]
                    )
                
                with gr.Accordion("⚙️ Enhancement Options", open=True):
                    enhance_before = gr.Checkbox(
                        label="🎨 Enhance before upscale",
                        value=True,
                        info="Improves quality before upscaling"
                    )
                    
                    face_enhance = gr.Checkbox(
                        label="👤 Face enhancement",
                        value=False,
                        info="Automatically enhance faces in the image"
                    )
                    
                    face_enhance_model = gr.Radio(
                        choices=["GFPGAN (Fast)", "CodeFormer (Realistic)"],
                        value="CodeFormer (Realistic)",
                        label="Face Enhancement Model",
                        info="CodeFormer produces more realistic results",
                        visible=True
                    )
                    
                    face_fidelity = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        value=0.7,
                        step=0.1,
                        label="🎭 Face Fidelity (CodeFormer only)",
                        info="Higher = more realistic/faithful to original. Lower = better quality but may alter identity"
                    )
                    
                    denoise_strength = gr.Slider(
                        minimum=0,
                        maximum=1,
                        value=0.3,
                        step=0.1,
                        label="🔇 Denoise Strength"
                    )
                    
                    sharpen_strength = gr.Slider(
                        minimum=0,
                        maximum=1,
                        value=0.2,
                        step=0.1,
                        label="🔪 Sharpen Strength"
                    )
                    
                    auto_color = gr.Checkbox(
                        label="🌈 Auto color correction",
                        value=False
                    )
                
                with gr.Accordion("🔧 Advanced Settings (Memory/VRAM)", open=False):
                    gr.Markdown("""
                    ⚠️ **Optimized for 8GB GPU** - Using conservative tile size.
                    """)
                    
                    tile_size = gr.Slider(
                        minimum=64,
                        maximum=512,
                        value=128,
                        step=32,
                        label="🧩 Tile Size (smaller = less VRAM)",
                        info="128px optimized for 8GB GPU"
                    )
                
                with gr.Row():
                    upscale_btn = gr.Button(
                        "🚀 Upscale Image",
                        variant="primary",
                        size="lg"
                    )
                    cancel_btn = gr.Button(
                        "🛑 Cancel",
                        variant="secondary",
                        size="lg"
                    )
            
            # Right column - Output
            with gr.Column(scale=1):
                output_image = gr.Image(
                    label="📥 Upscaled Result",
                    type="pil",
                    height=400
                )
                
                output_stats = gr.Markdown(
                    label="📊 Processing Statistics",
                    value="Upload an image and click 'Upscale Image' to begin."
                )
        
        # Cancel button handler (defined after all components)
        cancel_btn.click(
            fn=cancel_processing,
            inputs=[],
            outputs=[],
            queue=False  # Execute immediately without queuing
        )
        
        # Also cancel when new image is uploaded
        def on_image_change():
            cancel_processing()
            return None, "📤 New image loaded. Ready to process."
        
        input_image.change(
            fn=on_image_change,
            inputs=[],
            outputs=[output_image, output_stats],
            queue=False
        )
        
        # Separate Animation Section
        gr.Markdown("---")
        gr.HTML("""
        <div style="text-align: center; margin: 20px 0;">
            <h2>🎬 AI-Powered Animation Generator</h2>
            <p style="color: #7F8C8D;">Generate cinematic animations from your upscaled image using AI</p>
        </div>
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                animation_image = gr.Image(
                    label="📤 Animation Source Image (Optional - upload or use upscaled image)",
                    type="pil",
                    height=300
                )
                
                animation_prompt = gr.Textbox(
                    label="🎭 Animation Prompt",
                    placeholder="e.g., 'cinematic zoom in', 'smooth pan left', 'gentle breathing'",
                    info="Describe the animation - AI will create it intelligently",
                    lines=2
                )
                
                with gr.Row():
                    animation_mode = gr.Dropdown(
                        choices=["🎬 2D Animation (Fast)", "🤖 AI Video Generation (Slow)"],
                        value="🎬 2D Animation (Fast)",
                        label="🎯 Animation Mode"
                    )
                    
                    animation_style = gr.Dropdown(
                        choices=["Cinematic", "Smooth", "Dynamic", "Subtle", "Dramatic"],
                        value="Smooth",
                        label="🎨 Style"
                    )
                
                with gr.Row():
                    video_quality = gr.Dropdown(
                        choices=["720p (HD)", "1080p (Full HD)", "1440p (2K)", "Original"],
                        value="720p (HD)",
                        label="📺 Video Quality"
                    )
                    
                    animation_duration = gr.Dropdown(
                        choices=["5 seconds", "10 seconds"],
                        value="5 seconds",
                        label="⏱️ Duration (AI Video: 5s or 10s only)"
                    )
                
                with gr.Row():
                    motion_intensity = gr.Slider(
                        minimum=0,
                        maximum=255,
                        value=127,
                        step=1,
                        label="🌊 Motion Intensity",
                        info="Higher = more motion (for AI mode)"
                    )
                    
                    use_ai_intelligence = gr.Checkbox(
                        label="🧠 Scene Analysis",
                        value=False,
                        info="CLIP scene understanding"
                    )
                
                gr.Markdown("""
                **🎬 2D Animation (Fast):** `zoom in` • `pan left` • `breathing` • `parallax` • `rotate`

                **🤖 AI Video Generation:** Makes objects/people actually move!
                - *"person drinking coffee"* • *"wind blowing hair"* • *"cat walking"*
                - ⚠️ Requires API key from one of the providers below
                - ⚠️ Takes 1-3 minutes per clip
                """)

                with gr.Accordion("🔑 AI Video Provider Settings", open=False):
                    # Import video providers
                    from video_providers import get_video_manager, VideoProvider

                    video_manager = get_video_manager()

                    def get_provider_status():
                        """Get formatted status of all providers"""
                        providers = video_manager.get_available_providers()
                        status_lines = ["**Provider Status:**\n"]
                        for pid, name, available in providers:
                            icon = "✅" if available else "❌"
                            status_lines.append(f"- {icon} **{name}**: {'Configured' if available else 'API key needed'}")
                        return "\n".join(status_lines)

                    def get_models_for_dropdown(provider_id: str):
                        """Get models for dropdown based on provider"""
                        try:
                            provider = VideoProvider(provider_id)
                            models = video_manager.get_models_for_provider(provider)
                            return [m[1] for m in models]  # Return display names
                        except:
                            return []

                    def get_model_keys(provider_id: str):
                        """Get model keys for a provider"""
                        try:
                            provider = VideoProvider(provider_id)
                            return video_manager.get_models_for_provider(provider)
                        except:
                            return []

                    provider_status = gr.Markdown(value=get_provider_status())

                    # Provider selection - get (provider_id, display_name, available) tuples
                    provider_list = video_manager.get_available_providers()
                    current_provider = video_manager.current_provider.value

                    # Create dropdown with (display_name, provider_id) tuples so Gradio shows nice names
                    video_provider = gr.Dropdown(
                        choices=[(p[1], p[0]) for p in provider_list],  # (display_name, provider_id)
                        value=current_provider,
                        label="🎬 Video Provider",
                        info="Select which AI video service to use"
                    )

                    # Model selection (dynamic based on provider)
                    initial_models = get_models_for_dropdown(current_provider)
                    video_model = gr.Dropdown(
                        choices=initial_models,
                        value=initial_models[0] if initial_models else None,
                        label="🤖 Model",
                        info="Select model for video generation"
                    )

                    # Update models when provider changes
                    def on_provider_change(provider_name):
                        # provider_name from dropdown is already the provider ID (e.g., "replicate", "piapi")
                        provider_id = provider_name
                        models = get_models_for_dropdown(provider_id)

                        # Set provider in manager
                        try:
                            video_manager.set_provider(VideoProvider(provider_id))
                        except:
                            pass

                        # Get provider info for API key hints
                        info = video_manager.get_provider_info(VideoProvider(provider_id))

                        return gr.update(choices=models, value=models[0] if models else None)

                    video_provider.change(
                        fn=on_provider_change,
                        inputs=[video_provider],
                        outputs=[video_model]
                    )

                    # API Key input section
                    gr.Markdown("---\n**API Key Configuration:**")

                    api_key_input = gr.Textbox(
                        label="API Key",
                        placeholder="Enter your API key here...",
                        type="password",
                        info="API key for the selected provider"
                    )

                    api_secret_input = gr.Textbox(
                        label="Secret Key (Kling Official only)",
                        placeholder="For Official Kling API only",
                        type="password",
                        visible=True,
                        info="Only needed for Official Kling AI provider"
                    )

                    with gr.Row():
                        save_api_key_btn = gr.Button("💾 Save API Key", variant="primary", size="sm")
                        clear_api_key_btn = gr.Button("🗑️ Clear Key", variant="secondary", size="sm")

                    api_key_message = gr.Markdown("")

                    # Provider-specific help
                    gr.Markdown("""
**Get API Keys:**
- **Replicate**: [replicate.com/account/api-tokens](https://replicate.com/account/api-tokens)
- **FAL.ai**: [fal.ai/dashboard/keys](https://fal.ai/dashboard/keys)
- **PiAPI**: [piapi.ai/workspace](https://piapi.ai/workspace)
- **Kling Official**: [app.klingai.com/global/dev/api-key](https://app.klingai.com/global/dev/api-key)
                    """)

                    def save_provider_api_key(provider_name, api_key, secret_key):
                        if not api_key or len(api_key) < 5:
                            return get_provider_status(), "❌ Invalid API key"

                        # provider_name from dropdown is already the provider ID
                        provider_id = provider_name

                        try:
                            provider = VideoProvider(provider_id)
                            video_manager.set_api_key(provider, api_key, secret_key if secret_key else None)

                            # Also save to config file for persistence
                            config = load_config()
                            config[f"{provider_id}_api_key"] = api_key
                            if secret_key:
                                config[f"{provider_id}_secret_key"] = secret_key
                            save_config(config)

                            display_name = video_manager.get_provider_info(provider).get("name", provider_id)
                            return get_provider_status(), f"✅ API key saved for {display_name}!"
                        except Exception as e:
                            return get_provider_status(), f"❌ Error: {str(e)}"

                    def clear_provider_api_key(provider_name):
                        # provider_name from dropdown is already the provider ID
                        provider_id = provider_name

                        try:
                            provider = VideoProvider(provider_id)
                            display_name = video_manager.get_provider_info(provider).get("name", provider_id)
                            video_manager.set_api_key(provider, "", "")

                            config = load_config()
                            config.pop(f"{provider_id}_api_key", None)
                            config.pop(f"{provider_id}_secret_key", None)
                            save_config(config)

                            return get_provider_status(), f"✅ API key cleared for {display_name}"
                        except Exception as e:
                            return get_provider_status(), f"❌ Error: {str(e)}"

                    def on_model_change(provider_name, model_name):
                        """Set the selected model"""
                        # provider_name from dropdown is already the provider ID
                        provider_id = provider_name
                        try:
                            provider = VideoProvider(provider_id)
                            models = video_manager.get_models_for_provider(provider)
                            # Find model key from display name
                            model_key = next((m[0] for m in models if m[1] == model_name), None)
                            if model_key:
                                video_manager.set_model(model_key, provider)
                        except:
                            pass

                    video_model.change(
                        fn=on_model_change,
                        inputs=[video_provider, video_model],
                        outputs=[]
                    )

                    save_api_key_btn.click(
                        fn=save_provider_api_key,
                        inputs=[video_provider, api_key_input, api_secret_input],
                        outputs=[provider_status, api_key_message]
                    )

                    clear_api_key_btn.click(
                        fn=clear_provider_api_key,
                        inputs=[video_provider],
                        outputs=[provider_status, api_key_message]
                    )
                
                generate_animation_btn = gr.Button(
                    "🎬 Generate Animation",
                    variant="primary",
                    size="lg"
                )
            
            with gr.Column(scale=1):
                # Progress section for AI video generation
                gr.Markdown("### 📊 Generation Progress")
                
                ai_progress_bar = gr.Slider(
                    minimum=0,
                    maximum=100,
                    value=0,
                    label="Progress",
                    interactive=False,
                    info="AI Video Generation typically takes 1-3 minutes"
                )
                
                animation_stats = gr.Markdown(
                    label="📊 Status",
                    value="""📌 **Ready to generate!**

**Instructions:**
1. Upload an image OR upscale one above
2. Enter an animation prompt
3. Select duration (5s or 10s)
4. Click 'Generate Animation'

**AI Video Generation Info:**
- ⏱️ Takes 1-3 minutes
- 💰 ~$0.25 for 5s, ~$0.50 for 10s
- 🎬 Creates realistic motion from your prompt
"""
                )
                
                output_video = gr.Video(
                    label="🎥 AI-Generated Animation",
                    autoplay=True,
                    height=350
                )
        
        # Model descriptions
        with gr.Accordion("📖 Model Descriptions", open=False):
            gr.Markdown("""
            | Model | Best For |
            |-------|----------|
            | ✨ **Enhance Only (1x)** | No upscaling - just enhance/restore the image at original size |
            | 🎯 **Balanced (4x)** | General purpose photos, landscapes, architecture |
            | 🔍 **Detailed (4x)** | Images with fine details, textures |
            | 🎨 **Anime/Cartoon (4x)** | Anime, illustrations, digital art |
            | ⚡ **Fast (2x)** | Quick enhancement, smaller upscale |
            | 👤 **Face Enhancement** | Portrait photos, face restoration |
            | 🖼️ **PSNR-Oriented (4x)** | Maximum fidelity, less artifacts |
            
            **Tips:**
            - Use **Enhance Only** to improve quality without changing size (saves VRAM!)
            - Use **tiling** for images larger than 1024px if you run out of VRAM
            - Enable **Face enhancement** for photos with people
            - **Denoise before upscaling** prevents noise from being amplified
            - For best results on compressed images, increase denoise strength
            """)
        
        # Memory management section
        with gr.Accordion("🧹 Memory Management", open=False):
            gr.Markdown("""
            If you're experiencing **Out of Memory** errors:
            1. Click "Clear GPU Memory" below
            2. Reduce the tile size in Advanced Settings
            3. Try a smaller image first
            """)
            clear_memory_btn = gr.Button("🧹 Clear GPU Memory", variant="secondary")
            memory_status = gr.Markdown("")
            
            def clear_gpu_memory():
                try:
                    upscaler = get_engine()
                    upscaler.clear_memory()
                    import torch
                    if torch.cuda.is_available():
                        mem_free = torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated(0)
                        mem_free_gb = mem_free / (1024**3)
                        return f"✅ Memory cleared! Free VRAM: {mem_free_gb:.2f} GB"
                    return "✅ Memory cleared (CPU mode)"
                except Exception as e:
                    return f"⚠️ Error: {str(e)}"
            
            clear_memory_btn.click(fn=clear_gpu_memory, outputs=[memory_status])
        
        # Event handlers
        upscale_btn.click(
            fn=process_image,
            inputs=[
                input_image,
                model_choice,
                scale_choice,
                target_resolution,
                custom_width,
                custom_height,
                maintain_aspect,
                enhance_before,
                face_enhance,
                face_enhance_model,
                face_fidelity,
                denoise_strength,
                sharpen_strength,
                auto_color,
                tile_size
            ],
            outputs=[output_image, output_stats],
            cancels=[]  # Allow cancellation
        )
        
        # Use generator function for animation with progress bar
        generate_animation_btn.click(
            fn=generate_animation_with_preview,
            inputs=[
                animation_image,
                animation_prompt,
                animation_mode,
                animation_style,
                video_quality,
                animation_duration,
                motion_intensity,
                use_ai_intelligence
            ],
            outputs=[ai_progress_bar, animation_stats, output_video]
        )
        
        # Examples
        gr.Examples(
            examples=[
                ["🎯 Balanced (4x)", "Auto (Model Default)", True, False, 0.3, 0.2],
                ["🎨 Anime/Cartoon (4x)", "4x", True, False, 0.1, 0.3],
                ["👤 Face Enhancement", "Auto (Model Default)", True, True, 0.2, 0.1],
            ],
            inputs=[model_choice, scale_choice, enhance_before, face_enhance, denoise_strength, sharpen_strength],
            label="🎯 Quick Presets"
        )
        
        # Footer
        gr.HTML("""
        <div style="text-align: center; margin-top: 20px; color: #95A5A6; font-size: 12px;">
            <p>Powered by Real-ESRGAN, GFPGAN • Running locally on your machine</p>
            <p>No images are uploaded to any server • Your data stays private</p>
            <p><b>8GB GPU Tip:</b> Use tile size 256px or smaller to avoid OOM errors</p>
        </div>
        """)
    
    return demo


def main():
    """Launch the web interface"""
    print("\n" + "="*60)
    print("🖼️  AI Image Upscaler - Local Web Interface")
    print("="*60)
    
    # Create and launch interface
    demo = create_interface()
    
    print("\n📡 Starting web server...")
    print("🌐 Open http://localhost:7860 in your browser")
    print("📌 Press Ctrl+C to stop the server\n")
    
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,  # Set to True to create a public link
        inbrowser=True
    )


if __name__ == "__main__":
    main()
