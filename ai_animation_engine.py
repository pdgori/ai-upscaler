"""
AI-Powered Animation Engine
Uses scene understanding and intelligent motion generation for high-quality animations
Optimized for 8GB GPU with focus on performance and visual quality
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
import json
from dataclasses import dataclass
from enum import Enum


class AnimationStyle(Enum):
    """Animation style presets"""
    CINEMATIC = "cinematic"  # Smooth, dramatic
    DYNAMIC = "dynamic"  # Fast, energetic
    SUBTLE = "subtle"  # Gentle, minimal
    DRAMATIC = "dramatic"  # Bold, impactful
    SMOOTH = "smooth"  # Fluid, continuous


@dataclass
class MotionKeyframe:
    """Represents a keyframe in the animation"""
    time: float  # 0.0 to 1.0
    transform: Dict[str, float]  # scale, rotation, translation, etc.
    easing: str = "ease_in_out"  # Easing function
    

@dataclass
class SceneAnalysis:
    """Results from scene understanding"""
    has_faces: bool = False
    has_people: bool = False
    scene_type: str = "general"  # portrait, landscape, urban, nature, etc.
    dominant_colors: List[Tuple[int, int, int]] = None
    brightness: float = 0.5
    contrast: float = 0.5
    focal_point: Tuple[int, int] = None
    depth_available: bool = False
    

class AIAnimationEngine:
    """
    Intelligent animation engine using scene understanding
    Generates high-quality motion based on natural language prompts
    """
    
    def __init__(self, use_clip: bool = True):
        """
        Initialize the AI animation engine
        
        Args:
            use_clip: Enable CLIP-based scene understanding (requires more VRAM)
        """
        self.use_clip = use_clip
        self.clip_model = None
        self.clip_processor = None
        
        # Animation quality settings
        self.interpolation_samples = 4  # Subframe interpolation for smoothness
        self.motion_blur_enabled = True
        self.temporal_smoothing = True
        
        # Scene understanding cache
        self._scene_cache = {}
        
    def load_models(self):
        """Lazy load AI models when needed"""
        if self.use_clip and self.clip_model is None:
            try:
                from transformers import CLIPProcessor, CLIPModel
                import torch
                
                print("Loading CLIP model for scene understanding...")
                self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
                self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
                
                # Move to GPU if available
                if torch.cuda.is_available():
                    self.clip_model = self.clip_model.to("cuda")
                    self.clip_model = self.clip_model.half()  # FP16 for memory efficiency
                    
                print("✓ CLIP model loaded")
            except Exception as e:
                print(f"⚠️ Could not load CLIP: {e}")
                print("Falling back to rule-based scene analysis")
                self.use_clip = False
    
    def unload_models(self):
        """Free memory by unloading models"""
        if self.clip_model is not None:
            del self.clip_model
            del self.clip_processor
            self.clip_model = None
            self.clip_processor = None
            
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                
    def analyze_scene(self, image: np.ndarray) -> SceneAnalysis:
        """
        Analyze image to understand scene content and characteristics
        
        Args:
            image: Input image (BGR format or PIL Image)
            
        Returns:
            SceneAnalysis object with detected features
        """
        # Convert PIL Image to numpy array if needed
        from PIL import Image
        if isinstance(image, Image.Image):
            image = np.array(image)
            if len(image.shape) == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        h, w = image.shape[:2]
        analysis = SceneAnalysis()
        
        # Basic image statistics
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        analysis.brightness = np.mean(gray) / 255.0
        analysis.contrast = np.std(gray) / 128.0
        
        # Detect faces (lightweight)
        try:
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            analysis.has_faces = len(faces) > 0
            
            if len(faces) > 0:
                # Use first face as focal point
                x, y, fw, fh = faces[0]
                analysis.focal_point = (x + fw//2, y + fh//2)
                analysis.scene_type = "portrait"
        except:
            pass
        
        # Dominant colors
        pixels = image.reshape(-1, 3)
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        kmeans.fit(pixels[::100])  # Sample for speed
        analysis.dominant_colors = [tuple(map(int, color)) for color in kmeans.cluster_centers_]
        
        # Focal point detection (if not face)
        if analysis.focal_point is None:
            # Use center of mass of high-contrast regions
            edges = cv2.Canny(gray, 100, 200)
            moments = cv2.moments(edges)
            if moments['m00'] != 0:
                cx = int(moments['m10'] / moments['m00'])
                cy = int(moments['m01'] / moments['m00'])
                analysis.focal_point = (cx, cy)
            else:
                analysis.focal_point = (w // 2, h // 2)
        
        # CLIP-based scene understanding (if available)
        if self.use_clip and self.clip_model is not None:
            try:
                import torch
                from PIL import Image
                
                # Convert to RGB PIL
                img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(img_rgb)
                
                # Classify scene type
                scene_types = ["portrait photo", "landscape photo", "urban scene", "nature scene", 
                              "indoor scene", "action photo", "architectural photo"]
                
                inputs = self.clip_processor(
                    text=scene_types, 
                    images=pil_img, 
                    return_tensors="pt", 
                    padding=True
                )
                
                if torch.cuda.is_available():
                    inputs = {k: v.to("cuda") for k, v in inputs.items()}
                
                with torch.no_grad():
                    outputs = self.clip_model(**inputs)
                    logits_per_image = outputs.logits_per_image
                    probs = logits_per_image.softmax(dim=1)
                    
                best_match = torch.argmax(probs).item()
                analysis.scene_type = scene_types[best_match].replace(" photo", "").replace(" scene", "")
                
            except Exception as e:
                print(f"CLIP analysis failed: {e}")
        
        return analysis
    
    def interpret_prompt(self, prompt: str, scene: SceneAnalysis) -> Dict:
        """
        Interpret natural language prompt and generate motion plan
        
        Args:
            prompt: User's animation prompt
            scene: Scene analysis results
            
        Returns:
            Motion plan dictionary with keyframes and parameters
        """
        prompt_lower = prompt.lower()
        motion_plan = {
            "type": "unknown",
            "keyframes": [],
            "duration": 3.0,
            "fps": 24,
            "style": AnimationStyle.SMOOTH.value,
            "effects": []
        }
        
        # Detect motion type and parameters
        if any(word in prompt_lower for word in ['zoom', 'dolly']):
            motion_plan["type"] = "zoom"
            
            # Intelligent zoom target
            if 'in' in prompt_lower or 'closer' in prompt_lower:
                motion_plan["zoom_factor"] = 1.3 if 'dramatic' in prompt_lower else 1.2
                motion_plan["zoom_center"] = scene.focal_point
            else:
                motion_plan["zoom_factor"] = 0.7
                motion_plan["zoom_center"] = (scene.focal_point[0] if scene.focal_point else None)
                
            # Dolly zoom (Hitchcock effect)
            if 'dolly' in prompt_lower:
                motion_plan["effects"].append("vertigo_effect")
                
        elif any(word in prompt_lower for word in ['pan', 'slide', 'track']):
            motion_plan["type"] = "pan"
            
            # Determine direction and speed
            if 'left' in prompt_lower:
                motion_plan["direction"] = (-1, 0)
            elif 'right' in prompt_lower:
                motion_plan["direction"] = (1, 0)
            elif 'up' in prompt_lower:
                motion_plan["direction"] = (0, -1)
            elif 'down' in prompt_lower:
                motion_plan["direction"] = (0, 1)
            else:
                motion_plan["direction"] = (-1, 0)  # Default left
                
            # Speed based on adjectives
            if 'slow' in prompt_lower or 'gentle' in prompt_lower:
                motion_plan["distance"] = 0.1
            elif 'fast' in prompt_lower or 'quick' in prompt_lower:
                motion_plan["distance"] = 0.25
            else:
                motion_plan["distance"] = 0.15
                
        elif any(word in prompt_lower for word in ['rotate', 'spin', 'turn']):
            motion_plan["type"] = "rotate"
            
            if 'full' in prompt_lower or '360' in prompt_lower:
                motion_plan["angle"] = 360
            elif 'half' in prompt_lower or '180' in prompt_lower:
                motion_plan["angle"] = 180
            else:
                motion_plan["angle"] = 15
                
            motion_plan["rotation_center"] = scene.focal_point
            
        elif any(word in prompt_lower for word in ['breath', 'pulse', 'beat']):
            motion_plan["type"] = "pulse"
            motion_plan["cycles"] = 3 if 'fast' in prompt_lower else 2
            motion_plan["amplitude"] = 0.05 if 'subtle' in prompt_lower else 0.03
            
        elif any(word in prompt_lower for word in ['parallax', '3d', 'depth']):
            motion_plan["type"] = "parallax"
            motion_plan["depth_layers"] = 5
            motion_plan["displacement"] = 15
            
        elif any(word in prompt_lower for word in ['fade', 'dissolve']):
            motion_plan["type"] = "fade"
            if 'in' in prompt_lower:
                motion_plan["fade_type"] = "in"
            elif 'out' in prompt_lower:
                motion_plan["fade_type"] = "out"
            else:
                motion_plan["fade_type"] = "in_out"
                
        # Detect style modifiers
        if 'cinematic' in prompt_lower or 'dramatic' in prompt_lower or 'epic' in prompt_lower:
            motion_plan["style"] = AnimationStyle.CINEMATIC.value
            motion_plan["duration"] = 4.0  # Slower for drama
            motion_plan["effects"].append("vignette")
            if scene.brightness < 0.4:
                motion_plan["effects"].append("enhance_contrast")
                
        elif 'smooth' in prompt_lower or 'gentle' in prompt_lower:
            motion_plan["style"] = AnimationStyle.SMOOTH.value
            motion_plan["duration"] = 3.5
            
        elif 'dynamic' in prompt_lower or 'energetic' in prompt_lower:
            motion_plan["style"] = AnimationStyle.DYNAMIC.value
            motion_plan["duration"] = 2.0
            motion_plan["effects"].append("motion_blur")
            
        elif 'subtle' in prompt_lower or 'minimal' in prompt_lower:
            motion_plan["style"] = AnimationStyle.SUBTLE.value
            # Reduce all motion parameters
            for key in motion_plan:
                if isinstance(motion_plan[key], (int, float)) and key != "fps":
                    motion_plan[key] = motion_plan[key] * 0.5
                    
        return motion_plan
    
    @staticmethod
    def easing_function(t: float, easing: str = "ease_in_out") -> float:
        """
        Apply easing function to time value for smooth motion
        
        Args:
            t: Time value (0.0 to 1.0)
            easing: Easing function name
            
        Returns:
            Eased time value
        """
        if easing == "linear":
            return t
        elif easing == "ease_in":
            return t * t
        elif easing == "ease_out":
            return 1 - (1 - t) ** 2
        elif easing == "ease_in_out":
            return 3 * t * t - 2 * t * t * t  # Smoothstep
        elif easing == "ease_in_cubic":
            return t ** 3
        elif easing == "ease_out_cubic":
            return 1 - (1 - t) ** 3
        elif easing == "bounce":
            if t < 0.5:
                return 2 * t * t
            else:
                return 1 - 2 * (1 - t) ** 2
        else:
            return t
            
    def generate_frames(
        self, 
        image: np.ndarray, 
        motion_plan: Dict,
        progress_callback=None
    ) -> List[np.ndarray]:
        """
        Generate animation frames based on motion plan
        
        Args:
            image: Source image
            motion_plan: Motion plan from interpret_prompt
            progress_callback: Optional callback(current, total)
            
        Returns:
            List of generated frames
        """
        h, w = image.shape[:2]
        fps = motion_plan.get("fps", 24)
        duration = motion_plan.get("duration", 3.0)
        total_frames = int(fps * duration)
        motion_type = motion_plan.get("type", "unknown")
        
        frames = []
        
        for frame_idx in range(total_frames):
            if progress_callback:
                progress_callback(frame_idx, total_frames)
                
            t = frame_idx / (total_frames - 1)  # 0.0 to 1.0
            t_eased = self.easing_function(t, "ease_in_out")
            
            frame = image.copy()
            
            # Apply motion based on type
            if motion_type == "zoom":
                frame = self._apply_zoom(frame, motion_plan, t_eased)
            elif motion_type == "pan":
                frame = self._apply_pan(frame, motion_plan, t_eased)
            elif motion_type == "rotate":
                frame = self._apply_rotation(frame, motion_plan, t_eased)
            elif motion_type == "pulse":
                frame = self._apply_pulse(frame, motion_plan, t)
            elif motion_type == "parallax":
                frame = self._apply_parallax(frame, motion_plan, t_eased)
            elif motion_type == "fade":
                frame = self._apply_fade(frame, motion_plan, t_eased)
                
            # Apply effects
            for effect in motion_plan.get("effects", []):
                frame = self._apply_effect(frame, effect, t_eased)
                
            # Temporal smoothing (reduce frame-to-frame jitter)
            if self.temporal_smoothing and len(frames) > 0:
                frame = cv2.addWeighted(frames[-1], 0.1, frame, 0.9, 0)
                
            frames.append(frame)
            
        return frames
    
    def _apply_zoom(self, image: np.ndarray, plan: Dict, t: float) -> np.ndarray:
        """Apply zoom transformation"""
        h, w = image.shape[:2]
        zoom_factor = 1.0 + (plan["zoom_factor"] - 1.0) * t
        zoom_center = plan.get("zoom_center", (w // 2, h // 2))
        
        # Calculate new dimensions
        new_w, new_h = int(w * zoom_factor), int(h * zoom_factor)
        
        # Resize with high-quality interpolation
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        
        # Center crop around focal point
        cx, cy = zoom_center
        cx_scaled = int(cx * zoom_factor)
        cy_scaled = int(cy * zoom_factor)
        
        start_x = max(0, cx_scaled - w // 2)
        start_y = max(0, cy_scaled - h // 2)
        
        # Ensure we don't go out of bounds
        start_x = min(start_x, new_w - w)
        start_y = min(start_y, new_h - h)
        
        cropped = resized[start_y:start_y + h, start_x:start_x + w]
        
        return cropped
    
    def _apply_pan(self, image: np.ndarray, plan: Dict, t: float) -> np.ndarray:
        """Apply pan transformation"""
        h, w = image.shape[:2]
        direction = plan.get("direction", (-1, 0))
        distance = plan.get("distance", 0.15)
        
        shift_x = int(w * distance * direction[0] * t)
        shift_y = int(h * distance * direction[1] * t)
        
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        panned = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        
        # Apply motion blur if enabled
        if self.motion_blur_enabled and (abs(shift_x) > 2 or abs(shift_y) > 2):
            kernel_size = 5
            kernel = np.zeros((kernel_size, kernel_size))
            if abs(shift_x) > abs(shift_y):
                kernel[kernel_size // 2, :] = 1
            else:
                kernel[:, kernel_size // 2] = 1
            kernel /= kernel_size
            panned = cv2.filter2D(panned, -1, kernel)
            
        return panned
    
    def _apply_rotation(self, image: np.ndarray, plan: Dict, t: float) -> np.ndarray:
        """Apply rotation transformation"""
        h, w = image.shape[:2]
        angle = plan.get("angle", 15) * t
        center = plan.get("rotation_center", (w // 2, h // 2))
        
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        
        return rotated
    
    def _apply_pulse(self, image: np.ndarray, plan: Dict, t: float) -> np.ndarray:
        """Apply pulsing/breathing effect"""
        cycles = plan.get("cycles", 2)
        amplitude = plan.get("amplitude", 0.03)
        
        sine_wave = np.sin(t * np.pi * 2 * cycles)
        scale = 1.0 + (sine_wave * amplitude)
        
        h, w = image.shape[:2]
        new_h, new_w = int(h * scale), int(w * scale)
        
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        
        # Center crop or pad
        if scale > 1.0:
            start_y, start_x = (new_h - h) // 2, (new_w - w) // 2
            result = resized[start_y:start_y + h, start_x:start_x + w]
        else:
            pad_y, pad_x = (h - new_h) // 2, (w - new_w) // 2
            result = cv2.copyMakeBorder(resized, pad_y, h - new_h - pad_y, 
                                       pad_x, w - new_w - pad_x, cv2.BORDER_REFLECT)
        
        return result
    
    def _apply_parallax(self, image: np.ndarray, plan: Dict, t: float) -> np.ndarray:
        """Apply parallax/3D depth effect"""
        displacement = plan.get("displacement", 15)
        
        # Simulate depth layers with different speeds
        sine_wave = np.sin(t * np.pi * 2)
        shift = int(displacement * sine_wave)
        
        h, w = image.shape[:2]
        M = np.float32([[1, 0, shift], [0, 1, shift // 2]])
        result = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        
        return result
    
    def _apply_fade(self, image: np.ndarray, plan: Dict, t: float) -> np.ndarray:
        """Apply fade effect"""
        fade_type = plan.get("fade_type", "in")
        
        if fade_type == "in":
            alpha = t
        elif fade_type == "out":
            alpha = 1.0 - t
        else:  # in_out
            alpha = np.sin(t * np.pi)
            
        result = cv2.convertScaleAbs(image, alpha=alpha, beta=0)
        return result
    
    def _apply_effect(self, image: np.ndarray, effect: str, t: float) -> np.ndarray:
        """Apply visual effects"""
        if effect == "vignette":
            h, w = image.shape[:2]
            mask = np.zeros((h, w), dtype=np.float32)
            cv2.ellipse(mask, (w // 2, h // 2), (w // 2, h // 2), 0, 0, 360, 1, -1)
            mask = cv2.GaussianBlur(mask, (0, 0), w / 4)
            mask = mask[:, :, np.newaxis]
            image = (image * mask).astype(np.uint8)
            
        elif effect == "enhance_contrast":
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            image = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
            
        elif effect == "motion_blur":
            kernel_size = 9
            kernel = np.zeros((kernel_size, kernel_size))
            kernel[kernel_size // 2, :] = 1
            kernel /= kernel_size
            image = cv2.filter2D(image, -1, kernel)
            
        return image
    
    def create_video(
        self, 
        image: np.ndarray, 
        prompt: str,
        output_path: str,
        style: str = "smooth",
        progress_callback=None
    ) -> str:
        """
        Main entry point: create animation video from image and prompt
        
        Args:
            image: Source image
            prompt: Natural language animation prompt
            output_path: Output video file path
            style: Animation style preset
            progress_callback: Progress callback function
            
        Returns:
            Path to generated video
        """
        # Convert PIL Image to numpy array if needed
        from PIL import Image
        if isinstance(image, Image.Image):
            image = np.array(image)
            if len(image.shape) == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Analyze scene
        if progress_callback:
            progress_callback(0, 100, "Analyzing scene...")
        scene = self.analyze_scene(image)
        
        # Interpret prompt
        if progress_callback:
            progress_callback(10, 100, "Interpreting prompt...")
        motion_plan = self.interpret_prompt(prompt, scene)
        
        # Generate frames
        if progress_callback:
            progress_callback(20, 100, "Generating frames...")
            
        def frame_progress(current, total):
            progress = 20 + int((current / total) * 70)
            progress_callback(progress, 100, f"Generating frame {current}/{total}")
            
        frames = self.generate_frames(image, motion_plan, frame_progress)
        
        # Encode video
        if progress_callback:
            progress_callback(90, 100, "Encoding video...")
            
        h, w = image.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = motion_plan.get("fps", 24)
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        
        for frame in frames:
            video_writer.write(frame)
            
        video_writer.release()
        
        if progress_callback:
            progress_callback(100, 100, "Complete!")
            
        return output_path
