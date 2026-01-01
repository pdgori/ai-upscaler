"""
AI Video Generator - Cloud API Integration (Replicate)
Generates AI-powered videos where YOUR uploaded image actually animates based on text prompts
Uses Kling, Wan, and other state-of-the-art image-to-video models via Replicate API

This is the ONLY way to get true prompt-guided animation of your specific image.
Local models like AnimateDiff generate NEW content, they don't animate YOUR image.
"""

import os
import cv2
import numpy as np
from typing import Optional, Callable, List, Tuple
from PIL import Image
import tempfile
import base64
import io
import time
import requests

# Fix for torch.xpu AttributeError in older PyTorch versions
try:
    import torch
    if not hasattr(torch, 'xpu'):
        class DummyXPU:
            def is_available(self):
                return False
            def device_count(self):
                return 0
        torch.xpu = DummyXPU()
except ImportError:
    pass


class ReplicateVideoGenerator:
    """
    TRUE AI Video Generation using Replicate API
    
    This actually animates YOUR uploaded image based on text prompts!
    Models like Kling and Wan can make "a woman drinking wine" from your photo.
    
    Requires: REPLICATE_API_TOKEN environment variable
    Pricing: ~$0.05-0.15 per second of video
    """
    
    # Available models with their capabilities
    MODELS = {
        "kling-v2.1": {
            "id": "kwaivgi/kling-v2.1",
            "name": "Kling v2.1 (Best Quality)",
            "description": "Best for realistic human motion, expressions, gestures",
            "price_per_sec": 0.05,
            "max_duration": 10,
            "supports_prompt": True,
        },
        "wan-2.5": {
            "id": "wan-video/wan-2.5-i2v",
            "name": "Wan 2.5 (Good Balance)",
            "description": "Good quality, supports audio sync",
            "price_per_sec": 0.05,
            "max_duration": 10,
            "supports_prompt": True,
        },
        "wan-2.2-fast": {
            "id": "wan-video/wan-2.2-i2v-fast",
            "name": "Wan 2.2 Fast (Budget)",
            "description": "Faster and cheaper, good for testing",
            "price_per_sec": 0.02,
            "max_duration": 10,
            "supports_prompt": True,
        },
    }
    
    def __init__(self, api_token: Optional[str] = None):
        """
        Initialize the Replicate Video Generator
        
        Args:
            api_token: Replicate API token (or set REPLICATE_API_TOKEN env var)
        """
        self.api_token = api_token or os.environ.get("REPLICATE_API_TOKEN")
        self.selected_model = "kling-v2.1"
        
        if self.api_token:
            print("🎬 Replicate Video Generator initialized (API key found)")
        else:
            print("⚠️ Replicate Video Generator: No API key - set REPLICATE_API_TOKEN")
    
    def is_available(self) -> bool:
        """Check if Replicate API is configured"""
        return self.api_token is not None and len(self.api_token) > 0
    
    def set_model(self, model_key: str):
        """Set the model to use for generation"""
        if model_key in self.MODELS:
            self.selected_model = model_key
            print(f"📹 Selected model: {self.MODELS[model_key]['name']}")
    
    def get_available_models(self) -> List[Tuple[str, str]]:
        """Get list of available models as (key, display_name) tuples"""
        return [(k, v["name"]) for k, v in self.MODELS.items()]
    
    def _prepare_image_for_upload(self, image: np.ndarray, max_size: int = 1280) -> str:
        """Prepare image and save to temp file for Replicate upload"""
        if isinstance(image, np.ndarray):
            # Convert BGR to RGB if needed
            if len(image.shape) == 3 and image.shape[2] == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image
            pil_image = Image.fromarray(image_rgb)
        else:
            pil_image = image
        
        # Resize if too large (prevents upload timeouts)
        width, height = pil_image.size
        if max(width, height) > max_size:
            scale = max_size / max(width, height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            pil_image = pil_image.resize((new_width, new_height), Image.LANCZOS)
            print(f"📐 Resized image from {width}x{height} to {new_width}x{new_height} for upload")
        
        # Convert to RGB mode if RGBA (JPEG doesn't support alpha)
        if pil_image.mode == 'RGBA':
            pil_image = pil_image.convert('RGB')
        
        # Save to temp file
        temp_dir = tempfile.mkdtemp()
        temp_path = os.path.join(temp_dir, "input_image.jpg")
        pil_image.save(temp_path, format="JPEG", quality=90)
        
        size_kb = os.path.getsize(temp_path) / 1024
        print(f"📦 Image saved for upload: {size_kb:.1f} KB at {temp_path}")
        
        return temp_path
    
    def _save_image_temp(self, image: np.ndarray) -> str:
        """Save image to temp file and return path"""
        if isinstance(image, np.ndarray):
            if len(image.shape) == 3 and image.shape[2] == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image
            pil_image = Image.fromarray(image_rgb)
        else:
            pil_image = image
        
        temp_dir = tempfile.mkdtemp()
        temp_path = os.path.join(temp_dir, "input_image.png")
        pil_image.save(temp_path)
        return temp_path
    
    def generate_video(
        self,
        image: np.ndarray,
        prompt: str = "the subject moves naturally",
        duration: int = 5,
        resolution: str = "720p",
        progress_callback: Optional[Callable] = None
    ) -> Optional[str]:
        """
        Generate a video from an image using Replicate API
        
        YOUR image + YOUR prompt = Animated video of YOUR image doing what you described!
        
        Args:
            image: Source image (numpy array)
            prompt: What should happen (e.g., "woman drinking wine", "person waving")
            duration: Video duration in seconds (5 or 10)
            resolution: "480p", "720p", or "1080p"
            progress_callback: Optional callback(progress, message)
            
        Returns:
            Path to downloaded video file, or None on error
        """
        if not self.is_available():
            if progress_callback:
                progress_callback(0, "❌ Replicate API key not set. Set REPLICATE_API_TOKEN environment variable.")
            print("❌ Replicate API key not configured")
            return None
        
        try:
            import replicate
        except ImportError:
            if progress_callback:
                progress_callback(0, "Installing replicate package...")
            os.system("pip install replicate")
            import replicate
        
        model_info = self.MODELS[self.selected_model]
        
        if progress_callback:
            progress_callback(0.1, f"Using {model_info['name']}...")
        
        try:
            # Prepare image - save to temp file for upload
            if progress_callback:
                progress_callback(0.15, "Preparing image for upload...")
            
            image_path = self._prepare_image_for_upload(image)
            
            # Build input parameters based on model
            if progress_callback:
                progress_callback(0.2, f"Sending to AI: '{prompt}'...")
            
            # Kling only supports 5 or 10 second durations
            if self.selected_model == "kling-v2.1":
                valid_duration = 5 if duration <= 7 else 10
            else:
                valid_duration = min(max(duration, 1), 10)
            
            # Open file for upload
            with open(image_path, "rb") as image_file:
                if self.selected_model == "kling-v2.1":
                    input_params = {
                        "prompt": prompt,
                        "start_image": image_file,
                        "duration": valid_duration,
                        "mode": "standard" if resolution in ["480p", "720p"] else "pro",
                    }
                elif "wan" in self.selected_model:
                    input_params = {
                        "prompt": prompt,
                        "image": image_file,
                        "duration": valid_duration,
                        "resolution": resolution,
                        "enable_prompt_expansion": True,
                    }
                else:
                    input_params = {
                        "prompt": prompt,
                        "image": image_file,
                        "duration": valid_duration,
                    }
                
                print(f"🚀 Calling Replicate API: {model_info['id']}")
                print(f"   Prompt: {prompt}")
                print(f"   Duration: {valid_duration}s (requested: {duration}s), Resolution: {resolution}")
                
                # Run the model
                if progress_callback:
                    progress_callback(0.3, f"AI is generating {valid_duration}s video (this takes 1-3 minutes)...")
                
                output = replicate.run(
                    model_info["id"],
                    input=input_params
                )
            
            # Clean up temp file
            try:
                os.remove(image_path)
            except:
                pass
            
            if progress_callback:
                progress_callback(0.9, "Downloading generated video...")
            
            # Handle output (could be URL or file object)
            if isinstance(output, str):
                video_url = output
            elif hasattr(output, 'url'):
                video_url = output.url
            elif hasattr(output, '__iter__'):
                # Some models return a list
                output_list = list(output)
                if output_list:
                    video_url = str(output_list[0])
                else:
                    raise ValueError("Empty output from model")
            else:
                video_url = str(output)
            
            print(f"📥 Downloading video from: {video_url[:100]}...")
            
            # Download video
            response = requests.get(video_url, stream=True)
            response.raise_for_status()
            
            temp_dir = tempfile.mkdtemp()
            output_path = os.path.join(temp_dir, "ai_generated_video.mp4")
            
            with open(output_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            if progress_callback:
                progress_callback(1.0, "✅ Video generation complete!")
            
            estimated_cost = model_info["price_per_sec"] * duration
            print(f"✅ Video saved to {output_path}")
            print(f"💰 Estimated cost: ${estimated_cost:.2f}")
            
            return output_path
            
        except Exception as e:
            error_msg = str(e)
            print(f"❌ Video generation failed: {error_msg}")
            
            if "authentication" in error_msg.lower() or "api" in error_msg.lower():
                if progress_callback:
                    progress_callback(0, "❌ API authentication failed. Check your REPLICATE_API_TOKEN.")
            elif "rate" in error_msg.lower():
                if progress_callback:
                    progress_callback(0, "❌ Rate limited. Please wait and try again.")
            else:
                if progress_callback:
                    progress_callback(0, f"❌ Error: {error_msg}")
            
            import traceback
            traceback.print_exc()
            return None


class SimplifiedVideoGenerator:
    """
    Fallback video generator using traditional CV techniques
    Parses prompts to simulate appropriate motion types
    
    This is FREE but only does geometric transforms - not true AI animation
    """
    
    def __init__(self):
        self.device = "cpu"
    
    def is_available(self) -> bool:
        return True
    
    def generate_video(
        self,
        image: np.ndarray,
        prompt: str = "",
        num_frames: int = 120,
        fps: int = 24,
        motion_intensity: float = 0.5,
        progress_callback: Optional[Callable] = None
    ) -> Optional[str]:
        """
        Generate a video using traditional CV techniques with prompt-guided motion
        
        This parses the prompt and applies appropriate motion effects:
        - "drinking" → head tilt + subtle zoom
        - "talking" → subtle mouth-area animation
        - "waving" → side-to-side motion
        - "dancing" → rhythmic sway
        etc.
        """
        import tempfile
        
        if progress_callback:
            progress_callback(0.1, f"Creating animation for: '{prompt}'...")
        
        # Convert to proper format
        if isinstance(image, Image.Image):
            image = np.array(image)
            if len(image.shape) == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        h, w = image.shape[:2]
        frames = []
        
        # Parse prompt for motion type
        motion_type = self._parse_prompt_for_motion(prompt)
        
        # Print what motion we detected
        detected = [k for k, v in motion_type.items() if v]
        if detected:
            print(f"🎭 Detected motion types: {', '.join(detected)}")
        else:
            print("🎭 Using default breathing animation")
        
        for i in range(num_frames):
            t = i / max(num_frames - 1, 1)
            frame = self._generate_motion_frame(image, t, motion_type, motion_intensity)
            frames.append(frame)
            
            if progress_callback and i % 20 == 0:
                progress_callback(0.1 + 0.8 * (i / num_frames), f"Generating frame {i+1}/{num_frames}")
        
        # Write video
        temp_dir = tempfile.mkdtemp()
        output_path = os.path.join(temp_dir, "enhanced_animation.mp4")
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        
        for frame in frames:
            video_writer.write(frame)
        
        video_writer.release()
        
        if progress_callback:
            progress_callback(1.0, "✅ Animation complete!")
        
        return output_path
    
    def _parse_prompt_for_motion(self, prompt: str) -> dict:
        """Parse prompt to determine what kind of motion to simulate"""
        prompt_lower = prompt.lower()
        
        motion = {
            'drinking': any(w in prompt_lower for w in ['drink', 'sip', 'glass', 'wine', 'cup', 'coffee', 'beer', 'tea']),
            'eating': any(w in prompt_lower for w in ['eat', 'bite', 'chew', 'food', 'meal']),
            'talking': any(w in prompt_lower for w in ['talk', 'speak', 'say', 'chat', 'conversation', 'explain']),
            'laughing': any(w in prompt_lower for w in ['laugh', 'smile', 'happy', 'joy', 'giggle']),
            'walking': any(w in prompt_lower for w in ['walk', 'run', 'step', 'jog']),
            'looking': any(w in prompt_lower for w in ['look', 'turn', 'gaze', 'watch', 'see', 'glance']),
            'waving': any(w in prompt_lower for w in ['wave', 'hand', 'gesture', 'hello', 'bye']),
            'breathing': any(w in prompt_lower for w in ['breath', 'alive', 'living', 'natural', 'subtle']),
            'dancing': any(w in prompt_lower for w in ['dance', 'sway', 'groove', 'move', 'rhythm']),
            'nodding': any(w in prompt_lower for w in ['nod', 'agree', 'yes', 'understand']),
            'thinking': any(w in prompt_lower for w in ['think', 'ponder', 'consider', 'wonder']),
        }
        
        return motion
    
    def _generate_motion_frame(
        self, 
        image: np.ndarray, 
        t: float, 
        motion_type: dict, 
        intensity: float
    ) -> np.ndarray:
        """Generate a single motion frame based on detected motion types"""
        h, w = image.shape[:2]
        frame = image.copy()
        
        # DRINKING: Head tilt down periodically + subtle zoom (bringing glass to lips)
        if motion_type.get('drinking'):
            # Create a drinking cycle: neutral -> tilt -> drink -> return
            cycle = t * 3  # 3 drink cycles in the animation
            phase = (cycle % 1.0)  # 0-1 for each cycle
            
            # Head tilt follows a smooth curve
            if phase < 0.3:  # Lifting glass
                tilt = (phase / 0.3) * 8 * intensity
            elif phase < 0.5:  # Drinking
                tilt = 8 * intensity
            else:  # Returning
                tilt = 8 * intensity * (1 - (phase - 0.5) / 0.5)
            
            center = (w // 2, int(h * 0.35))  # Head area
            M = cv2.getRotationMatrix2D(center, -tilt, 1.0)
            frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            
            # Subtle zoom during drinking
            zoom = 1.0 + (0.02 if 0.3 < phase < 0.5 else 0) * intensity
            frame = self._apply_zoom(frame, zoom)
        
        # EATING: Similar to drinking but with more jaw movement simulation
        elif motion_type.get('eating'):
            cycle = t * 4  # More cycles for chewing
            phase = (cycle % 1.0)
            
            # Jaw/head movement simulation
            tilt = np.sin(phase * np.pi * 2) * 3 * intensity
            center = (w // 2, int(h * 0.4))
            M = cv2.getRotationMatrix2D(center, tilt, 1.0)
            frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        
        # TALKING/LAUGHING: Subtle vibration + slight head movement
        elif motion_type.get('talking') or motion_type.get('laughing'):
            # Fast subtle movements to simulate speech
            jitter = np.sin(t * np.pi * 12) * 0.008 * intensity
            zoom = 1.0 + jitter
            frame = self._apply_zoom(frame, zoom)
            
            # Natural head movement while talking
            drift_x = np.sin(t * np.pi * 3) * 4 * intensity
            drift_y = np.sin(t * np.pi * 2.5) * 2 * intensity
            M = np.float32([[1, 0, drift_x], [0, 1, drift_y]])
            frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            
            # Extra bounce for laughing
            if motion_type.get('laughing'):
                bounce = np.abs(np.sin(t * np.pi * 6)) * 5 * intensity
                M = np.float32([[1, 0, 0], [0, 1, -bounce]])
                frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        
        # LOOKING/TURNING: Head rotation
        elif motion_type.get('looking'):
            angle = np.sin(t * np.pi * 2) * 12 * intensity
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        
        # WAVING: Side-to-side movement
        elif motion_type.get('waving'):
            wave = np.sin(t * np.pi * 6) * 20 * intensity
            M = np.float32([[1, 0, wave], [0, 1, 0]])
            frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            
            # Slight rotation with wave
            angle = np.sin(t * np.pi * 6) * 5 * intensity
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        
        # DANCING: Rhythmic movement with rotation
        elif motion_type.get('dancing'):
            sway_x = np.sin(t * np.pi * 4) * 25 * intensity
            sway_y = np.sin(t * np.pi * 8) * 15 * intensity
            angle = np.sin(t * np.pi * 2) * 8 * intensity
            
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            M[0, 2] += sway_x
            M[1, 2] += sway_y
            frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        
        # NODDING: Vertical head motion
        elif motion_type.get('nodding'):
            nod = np.sin(t * np.pi * 4) * 15 * intensity
            M = np.float32([[1, 0, 0], [0, 1, nod]])
            frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        
        # THINKING: Subtle tilt + slow movement
        elif motion_type.get('thinking'):
            # Slow, contemplative movement
            tilt = np.sin(t * np.pi * 1.5) * 5 * intensity
            center = (w // 2, h // 3)
            M = cv2.getRotationMatrix2D(center, tilt, 1.0)
            frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            
            # Slight zoom in (focusing)
            zoom = 1.0 + np.sin(t * np.pi) * 0.02 * intensity
            frame = self._apply_zoom(frame, zoom)
        
        # DEFAULT: Gentle breathing/living motion
        else:
            breath = np.sin(t * np.pi * 3) * 0.015 * intensity
            frame = self._apply_zoom(frame, 1.0 + breath)
            
            # Tiny natural drift
            drift = np.sin(t * np.pi * 2) * 5 * intensity
            M = np.float32([[1, 0, drift], [0, 1, drift * 0.3]])
            frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        
        return frame
    
    def _apply_zoom(self, image: np.ndarray, scale: float) -> np.ndarray:
        """Apply zoom effect centered on image"""
        h, w = image.shape[:2]
        new_h, new_w = int(h * scale), int(w * scale)
        
        if new_h <= 0 or new_w <= 0:
            return image
        
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        if scale > 1.0:
            start_y = (new_h - h) // 2
            start_x = (new_w - w) // 2
            return resized[start_y:start_y+h, start_x:start_x+w]
        else:
            pad_y = (h - new_h) // 2
            pad_x = (w - new_w) // 2
            return cv2.copyMakeBorder(
                resized, 
                pad_y, h - new_h - pad_y, 
                pad_x, w - new_w - pad_x, 
                cv2.BORDER_REFLECT
            )


# Aliases for compatibility
AIVideoGenerator = ReplicateVideoGenerator


def get_video_generator(prefer_cloud: bool = True):
    """
    Factory function to get the best available video generator
    
    Args:
        prefer_cloud: If True, try to use Replicate API first (recommended for quality)
        
    Returns:
        Video generator instance
    """
    if prefer_cloud:
        cloud_gen = ReplicateVideoGenerator()
        if cloud_gen.is_available():
            return cloud_gen
        print("⚠️ Replicate API not configured. Using fallback animation.")
        print("   For TRUE AI video generation, set REPLICATE_API_TOKEN environment variable")
        print("   Get your token at: https://replicate.com/account/api-tokens")
    
    return SimplifiedVideoGenerator()
