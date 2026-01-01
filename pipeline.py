"""
Advanced Image Processing Pipeline
Multi-step enhancement with customizable workflows
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass
from enum import Enum
import json


class ProcessingStep(Enum):
    """Available processing steps"""
    DENOISE = "denoise"
    COLOR_CORRECT = "color_correct"
    SHARPEN_PRE = "sharpen_pre"
    UPSCALE = "upscale"
    FACE_ENHANCE = "face_enhance"
    SHARPEN_POST = "sharpen_post"
    ARTIFACT_REDUCE = "artifact_reduce"
    RESIZE = "resize"


@dataclass
class StepConfig:
    """Configuration for a processing step"""
    step: ProcessingStep
    enabled: bool = True
    params: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.params is None:
            self.params = {}


class ProcessingPipeline:
    """
    Customizable image processing pipeline
    Chain multiple operations for optimal results
    """
    
    # Default pipeline configurations
    PRESETS = {
        "balanced": [
            StepConfig(ProcessingStep.DENOISE, params={"strength": 0.3}),
            StepConfig(ProcessingStep.UPSCALE, params={"model": "RealESRGAN_x4plus", "scale": 4}),
            StepConfig(ProcessingStep.SHARPEN_POST, params={"strength": 0.2}),
        ],
        "quality": [
            StepConfig(ProcessingStep.DENOISE, params={"strength": 0.4}),
            StepConfig(ProcessingStep.COLOR_CORRECT),
            StepConfig(ProcessingStep.UPSCALE, params={"model": "RealESRGAN_x4plus", "scale": 2}),
            StepConfig(ProcessingStep.UPSCALE, params={"model": "RealESRGAN_x4plus", "scale": 2}),
            StepConfig(ProcessingStep.ARTIFACT_REDUCE, params={"strength": 0.3}),
            StepConfig(ProcessingStep.SHARPEN_POST, params={"strength": 0.15}),
        ],
        "anime": [
            StepConfig(ProcessingStep.DENOISE, params={"strength": 0.1}),
            StepConfig(ProcessingStep.UPSCALE, params={"model": "RealESRGAN_x4_anime", "scale": 4}),
            StepConfig(ProcessingStep.SHARPEN_POST, params={"strength": 0.3}),
        ],
        "portrait": [
            StepConfig(ProcessingStep.DENOISE, params={"strength": 0.3}),
            StepConfig(ProcessingStep.COLOR_CORRECT),
            StepConfig(ProcessingStep.UPSCALE, params={"model": "RealESRGAN_x4plus", "scale": 4}),
            StepConfig(ProcessingStep.FACE_ENHANCE),
            StepConfig(ProcessingStep.SHARPEN_POST, params={"strength": 0.1}),
        ],
        "restoration": [
            StepConfig(ProcessingStep.DENOISE, params={"strength": 0.6}),
            StepConfig(ProcessingStep.COLOR_CORRECT),
            StepConfig(ProcessingStep.UPSCALE, params={"model": "RealESRGAN_x4plus", "scale": 2}),
            StepConfig(ProcessingStep.FACE_ENHANCE),
            StepConfig(ProcessingStep.UPSCALE, params={"model": "RealESRGAN_x2plus", "scale": 2}),
            StepConfig(ProcessingStep.ARTIFACT_REDUCE, params={"strength": 0.4}),
        ],
    }
    
    def __init__(self, steps: List[StepConfig] = None, preset: str = None):
        """
        Initialize pipeline with steps or preset
        
        Args:
            steps: List of StepConfig objects
            preset: Name of preset pipeline ("balanced", "quality", "anime", "portrait", "restoration")
        """
        self.engine = None  # Lazy loading
        
        if preset:
            if preset not in self.PRESETS:
                raise ValueError(f"Unknown preset: {preset}. Available: {list(self.PRESETS.keys())}")
            self.steps = self.PRESETS[preset].copy()
        elif steps:
            self.steps = steps
        else:
            self.steps = self.PRESETS["balanced"].copy()
        
        self.callbacks: Dict[str, Callable] = {}
    
    def _get_engine(self):
        """Lazy load the upscaler engine"""
        if self.engine is None:
            from upscaler_engine import UpscalerEngine
            self.engine = UpscalerEngine()
        return self.engine
    
    def add_step(self, step: StepConfig, position: int = -1):
        """Add a processing step"""
        if position == -1:
            self.steps.append(step)
        else:
            self.steps.insert(position, step)
    
    def remove_step(self, index: int):
        """Remove a processing step by index"""
        if 0 <= index < len(self.steps):
            self.steps.pop(index)
    
    def set_callback(self, event: str, callback: Callable):
        """Set callback for events: 'step_start', 'step_end', 'progress'"""
        self.callbacks[event] = callback
    
    def _emit(self, event: str, **kwargs):
        """Emit event to callback"""
        if event in self.callbacks:
            self.callbacks[event](**kwargs)
    
    def _process_denoise(self, img: np.ndarray, params: Dict) -> np.ndarray:
        """Apply denoising"""
        from upscaler_engine import ImagePreprocessor
        strength = params.get("strength", 0.5)
        return ImagePreprocessor.denoise(img, strength)
    
    def _process_color_correct(self, img: np.ndarray, params: Dict) -> np.ndarray:
        """Apply color correction"""
        from upscaler_engine import ImagePreprocessor
        return ImagePreprocessor.auto_color_correct(img)
    
    def _process_sharpen(self, img: np.ndarray, params: Dict) -> np.ndarray:
        """Apply sharpening"""
        from upscaler_engine import ImagePreprocessor
        strength = params.get("strength", 0.5)
        return ImagePreprocessor.sharpen(img, strength)
    
    def _process_upscale(self, img: np.ndarray, params: Dict) -> np.ndarray:
        """Apply AI upscaling"""
        engine = self._get_engine()
        model = params.get("model", "RealESRGAN_x4plus")
        scale = params.get("scale", None)
        tile = params.get("tile", 0)
        
        return engine.upscale(
            img,
            model_name=model,
            output_scale=scale,
            tile_size=tile
        )
    
    def _process_face_enhance(self, img: np.ndarray, params: Dict) -> np.ndarray:
        """Apply face enhancement"""
        engine = self._get_engine()
        return engine.upscale(img, model_name="GFPGAN_v1.4")
    
    def _process_artifact_reduce(self, img: np.ndarray, params: Dict) -> np.ndarray:
        """Reduce AI artifacts"""
        from upscaler_engine import ImagePostprocessor
        strength = params.get("strength", 0.3)
        return ImagePostprocessor.reduce_artifacts(img, strength)
    
    def _process_resize(self, img: np.ndarray, params: Dict) -> np.ndarray:
        """Resize image"""
        width = params.get("width")
        height = params.get("height")
        scale = params.get("scale")
        
        if scale:
            width = int(img.shape[1] * scale)
            height = int(img.shape[0] * scale)
        
        if width and height:
            return cv2.resize(img, (width, height), interpolation=cv2.INTER_LANCZOS4)
        return img
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """
        Process image through the pipeline
        
        Args:
            image: Input image (BGR numpy array)
        
        Returns:
            Processed image (BGR numpy array)
        """
        result = image.copy()
        total_steps = len([s for s in self.steps if s.enabled])
        current_step = 0
        
        step_processors = {
            ProcessingStep.DENOISE: self._process_denoise,
            ProcessingStep.COLOR_CORRECT: self._process_color_correct,
            ProcessingStep.SHARPEN_PRE: self._process_sharpen,
            ProcessingStep.UPSCALE: self._process_upscale,
            ProcessingStep.FACE_ENHANCE: self._process_face_enhance,
            ProcessingStep.SHARPEN_POST: self._process_sharpen,
            ProcessingStep.ARTIFACT_REDUCE: self._process_artifact_reduce,
            ProcessingStep.RESIZE: self._process_resize,
        }
        
        for step_config in self.steps:
            if not step_config.enabled:
                continue
            
            self._emit("step_start", step=step_config.step.value, index=current_step)
            
            processor = step_processors.get(step_config.step)
            if processor:
                result = processor(result, step_config.params)
            
            current_step += 1
            progress = current_step / total_steps
            self._emit("progress", progress=progress)
            self._emit("step_end", step=step_config.step.value, index=current_step)
        
        return result
    
    def process_file(
        self,
        input_path: str,
        output_path: str,
        quality: int = 95
    ) -> Dict[str, Any]:
        """
        Process an image file
        
        Returns:
            Dictionary with processing info
        """
        import time
        
        start_time = time.time()
        
        # Load image
        img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Could not load image: {input_path}")
        
        original_shape = img.shape[:2]
        
        # Process
        result = self.process(img)
        
        # Save
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if output_path.suffix.lower() in ['.jpg', '.jpeg']:
            cv2.imwrite(str(output_path), result, [cv2.IMWRITE_JPEG_QUALITY, quality])
        elif output_path.suffix.lower() == '.webp':
            cv2.imwrite(str(output_path), result, [cv2.IMWRITE_WEBP_QUALITY, quality])
        else:
            cv2.imwrite(str(output_path), result)
        
        elapsed = time.time() - start_time
        output_shape = result.shape[:2]
        
        return {
            "input": str(input_path),
            "output": str(output_path),
            "original_size": f"{original_shape[1]}x{original_shape[0]}",
            "output_size": f"{output_shape[1]}x{output_shape[0]}",
            "scale_factor": round(output_shape[1] / original_shape[1], 2),
            "processing_time": round(elapsed, 2),
            "steps_executed": len([s for s in self.steps if s.enabled])
        }
    
    def to_json(self) -> str:
        """Export pipeline configuration to JSON"""
        config = {
            "steps": [
                {
                    "step": s.step.value,
                    "enabled": s.enabled,
                    "params": s.params
                }
                for s in self.steps
            ]
        }
        return json.dumps(config, indent=2)
    
    @classmethod
    def from_json(cls, json_str: str) -> "ProcessingPipeline":
        """Load pipeline configuration from JSON"""
        config = json.loads(json_str)
        steps = [
            StepConfig(
                step=ProcessingStep(s["step"]),
                enabled=s.get("enabled", True),
                params=s.get("params", {})
            )
            for s in config["steps"]
        ]
        return cls(steps=steps)
    
    def __repr__(self):
        enabled_steps = [s.step.value for s in self.steps if s.enabled]
        return f"ProcessingPipeline(steps={enabled_steps})"


def create_comparison_image(
    original: np.ndarray,
    processed: np.ndarray,
    mode: str = "side_by_side"
) -> np.ndarray:
    """
    Create a comparison image
    
    Args:
        original: Original image
        processed: Processed image
        mode: "side_by_side", "slider", or "overlay"
    
    Returns:
        Comparison image
    """
    # Resize original to match processed size
    if original.shape[:2] != processed.shape[:2]:
        original = cv2.resize(
            original,
            (processed.shape[1], processed.shape[0]),
            interpolation=cv2.INTER_LANCZOS4
        )
    
    if mode == "side_by_side":
        return np.hstack([original, processed])
    
    elif mode == "slider":
        # Vertical split in the middle
        h, w = original.shape[:2]
        result = original.copy()
        result[:, w//2:] = processed[:, w//2:]
        
        # Draw line
        cv2.line(result, (w//2, 0), (w//2, h), (255, 255, 255), 2)
        
        return result
    
    elif mode == "overlay":
        # Checkerboard pattern
        h, w = original.shape[:2]
        block_size = 64
        result = original.copy()
        
        for y in range(0, h, block_size):
            for x in range(0, w, block_size):
                if (x // block_size + y // block_size) % 2 == 0:
                    y_end = min(y + block_size, h)
                    x_end = min(x + block_size, w)
                    result[y:y_end, x:x_end] = processed[y:y_end, x:x_end]
        
        return result
    
    return processed


# Example usage
if __name__ == "__main__":
    # Create pipeline with preset
    pipeline = ProcessingPipeline(preset="quality")
    print(f"Pipeline: {pipeline}")
    
    # Export to JSON
    json_config = pipeline.to_json()
    print(f"\nConfiguration:\n{json_config}")
    
    # Add custom callback
    def on_progress(progress):
        print(f"Progress: {progress*100:.0f}%")
    
    pipeline.set_callback("progress", on_progress)
    
    print("\nAvailable presets:", list(ProcessingPipeline.PRESETS.keys()))
