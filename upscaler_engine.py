"""
AI Image Upscaler Engine
Supports multiple upscaling models: Real-ESRGAN, GFPGAN, CodeFormer
With parallel tile processing for improved performance
"""

import os
import cv2
import numpy as np
from PIL import Image
import torch
from pathlib import Path
from typing import Optional, Tuple, Union, List
import warnings
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing
warnings.filterwarnings('ignore')

# Model paths
MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(exist_ok=True)


class UpscalerEngine:
    """Main upscaler engine supporting multiple AI models"""
    
    AVAILABLE_MODELS = {
        # Real-ESRGAN models
        "RealESRGAN_x4plus": {
            "scale": 4,
            "type": "realesrgan",
            "description": "General purpose 4x upscaler (recommended for photos)",
            "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
        },
        "RealESRGAN_x2plus": {
            "scale": 2,
            "type": "realesrgan", 
            "description": "Conservative 2x upscaler",
            "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
        },
        "RealESRGAN_x4_anime": {
            "scale": 4,
            "type": "realesrgan_anime",
            "description": "Optimized for anime/illustrations",
            "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"
        },
        "RealESRNet_x4plus": {
            "scale": 4,
            "type": "realesrnet",
            "description": "Faster, less artifacts (PSNR-oriented)",
            "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth"
        },
        # Face enhancement
        "GFPGAN_v1.4": {
            "scale": 1,
            "type": "gfpgan",
            "description": "Face restoration and enhancement (good quality)",
            "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth"
        },
        "CodeFormer": {
            "scale": 1,
            "type": "codeformer",
            "description": "Face restoration (most realistic, best quality)",
            "url": "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth"
        },
    }
    
    def __init__(self, device: str = None):
        """Initialize the upscaler engine with memory optimizations"""
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        self.loaded_models = {}
        
        # Memory optimization settings
        self.tile_size = 256  # Default tile size
        self.half_precision = True  # Use FP16 on GPU
        
        # Auto-configure based on GPU VRAM
        if self.device == "cuda":
            try:
                gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                gpu_name = torch.cuda.get_device_name(0)
                print(f"🖥️  GPU: {gpu_name} ({gpu_mem:.1f} GB VRAM)")
                
                # Auto-adjust tile size based on VRAM (ultra-conservative for 8GB)
                if gpu_mem <= 4:
                    self.tile_size = 96
                    print("⚠️  Low VRAM (<4GB) - using small tiles (96px)")
                elif gpu_mem <= 6:
                    self.tile_size = 128
                    print("⚠️  Limited VRAM (4-6GB) - using medium tiles (128px)")
                elif gpu_mem <= 8:
                    self.tile_size = 128  # Ultra-conservative for 8GB GPUs
                    print("⚠️  8GB VRAM detected - using ultra-conservative tiles (128px)")
                    print("💡  Tip: Use 2x upscaling instead of 4x for large images")
                elif gpu_mem <= 12:
                    self.tile_size = 256
                    print("✓  Good VRAM (8-12GB) - using large tiles (256px)")
                else:
                    self.tile_size = 512
                    print("✓  Excellent VRAM (>12GB) - using maximum tiles (512px)")
                
                # Enable ultra-aggressive memory optimizations
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.backends.cudnn.benchmark = False  # Reduce memory overhead
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.enabled = True
                
                # Set PyTorch memory allocation config
                import os
                os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True,max_split_size_mb:64'
                os.environ['PYTORCH_NO_CUDA_MEMORY_CACHING'] = '1'
                os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
                os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'garbage_collection_threshold:0.6,max_split_size_mb:64'
                
            except Exception as e:
                print(f"⚠️  Could not detect GPU memory: {e}")
                self.tile_size = 256
        else:
            self.half_precision = False
            self.tile_size = 256
            print("💻 Using CPU - processing will be slower")
        
        print(f"🔧 Device: {self.device}, Tile size: {self.tile_size}px, FP16: {self.half_precision}")
        
        # Parallel processing settings
        self.parallel_tiles = True  # Enable parallel tile processing
        self.num_workers = min(4, multiprocessing.cpu_count())  # Number of parallel workers for CPU
        self.gpu_batch_size = 2  # Number of tiles to batch on GPU (conservative for memory)
    
    def get_available_models(self) -> dict:
        """Return list of available models with descriptions"""
        return {name: info["description"] for name, info in self.AVAILABLE_MODELS.items()}
    
    def _download_model(self, model_name: str) -> Path:
        """Download model if not present"""
        import requests
        from tqdm import tqdm
        
        if model_name not in self.AVAILABLE_MODELS:
            raise ValueError(f"Unknown model: {model_name}")
        
        model_info = self.AVAILABLE_MODELS[model_name]
        model_path = MODELS_DIR / f"{model_name}.pth"
        
        if model_path.exists():
            return model_path
        
        print(f"Downloading {model_name}...")
        url = model_info["url"]
        
        response = requests.get(url, stream=True)
        total_size = int(response.headers.get('content-length', 0))
        
        with open(model_path, 'wb') as f, tqdm(
            total=total_size, unit='B', unit_scale=True, desc=model_name
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                pbar.update(len(chunk))
        
        return model_path
    
    def _load_realesrgan(self, model_name: str):
        """Load Real-ESRGAN model with memory optimizations"""
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer
        
        model_info = self.AVAILABLE_MODELS[model_name]
        model_path = self._download_model(model_name)
        
        # Clear GPU memory before loading new model
        if self.device == "cuda":
            torch.cuda.empty_cache()
        
        # Configure model architecture based on type
        if model_info["type"] == "realesrgan_anime":
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=4)
        else:
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=model_info["scale"])
        
        # Use tile-based processing to avoid OOM
        upsampler = RealESRGANer(
            scale=model_info["scale"],
            model_path=str(model_path),
            dni_weight=None,
            model=model,
            tile=self.tile_size,  # Enable tiling for memory efficiency
            tile_pad=32,  # Padding to avoid tile seams
            pre_pad=0,
            half=self.half_precision and self.device == "cuda",  # FP16 halves memory
            device=self.device
        )
        
        print(f"✓ Loaded {model_name} (tile={self.tile_size}, half={self.half_precision})")
        return upsampler
    
    def _load_gfpgan(self):
        """Load GFPGAN model for face enhancement"""
        from gfpgan import GFPGANer
        
        model_path = self._download_model("GFPGAN_v1.4")
        
        # Also need detection model
        face_enhancer = GFPGANer(
            model_path=str(model_path),
            upscale=2,
            arch='clean',
            channel_multiplier=2,
            bg_upsampler=None,
            device=self.device
        )
        
        return face_enhancer
    
    def _load_codeformer(self):
        """Load CodeFormer model for realistic face enhancement"""
        try:
            # Try importing codeformer-pip package first
            from codeformer import CodeFormer
            from codeformer.facelib.utils.face_restoration_helper import FaceRestoreHelper
            
            model_path = self._download_model("CodeFormer")
            
            # Initialize CodeFormer
            net = CodeFormer(
                dim_embd=512,
                codebook_size=1024,
                n_head=8,
                n_layers=9,
                connect_list=['32', '64', '128', '256']
            ).to(self.device)
            
            checkpoint = torch.load(str(model_path), map_location=self.device)
            net.load_state_dict(checkpoint['params_ema'])
            net.eval()
            
            # Create face helper
            face_helper = FaceRestoreHelper(
                upscale_factor=2,
                face_size=512,
                crop_ratio=(1, 1),
                det_model='retinaface_resnet50',
                save_ext='png',
                device=self.device
            )
            
            return {'net': net, 'face_helper': face_helper}
            
        except ImportError:
            print("⚠️ CodeFormer package not installed, falling back to GFPGAN")
            return self._load_gfpgan()
    
    def _extract_tiles(self, img: np.ndarray, tile_size: int, tile_pad: int = 32) -> List[dict]:
        """
        Extract tiles from image for parallel processing
        
        Returns list of dicts with tile data and position info
        """
        h, w = img.shape[:2]
        tiles = []
        
        # Calculate number of tiles
        tiles_x = (w + tile_size - 1) // tile_size
        tiles_y = (h + tile_size - 1) // tile_size
        
        for ty in range(tiles_y):
            for tx in range(tiles_x):
                # Calculate tile boundaries with padding
                x1 = tx * tile_size
                y1 = ty * tile_size
                x2 = min(x1 + tile_size, w)
                y2 = min(y1 + tile_size, h)
                
                # Add padding (clamped to image bounds)
                x1_pad = max(0, x1 - tile_pad)
                y1_pad = max(0, y1 - tile_pad)
                x2_pad = min(w, x2 + tile_pad)
                y2_pad = min(h, y2 + tile_pad)
                
                # Extract tile with padding
                tile_data = img[y1_pad:y2_pad, x1_pad:x2_pad].copy()
                
                tiles.append({
                    'data': tile_data,
                    'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                    'x1_pad': x1_pad, 'y1_pad': y1_pad,
                    'x2_pad': x2_pad, 'y2_pad': y2_pad,
                    'idx': len(tiles)
                })
        
        return tiles
    
    def _process_tile_cpu(self, tile_info: dict, model, scale: int) -> dict:
        """Process a single tile on CPU - used for parallel processing"""
        try:
            tile_data = tile_info['data']
            
            # Process the tile
            output, _ = model.enhance(tile_data, outscale=scale)
            
            tile_info['output'] = output
            tile_info['status'] = 'success'
        except Exception as e:
            tile_info['status'] = 'error'
            tile_info['error'] = str(e)
        
        return tile_info
    
    def _assemble_tiles(self, tiles: List[dict], output_shape: Tuple[int, int, int], scale: int, tile_pad: int = 32) -> np.ndarray:
        """
        Assemble processed tiles back into a single image with blending
        """
        h, w, c = output_shape
        output = np.zeros((h * scale, w * scale, c), dtype=np.float32)
        weight_map = np.zeros((h * scale, w * scale, 1), dtype=np.float32)
        
        scaled_pad = tile_pad * scale
        
        for tile_info in tiles:
            if tile_info.get('status') != 'success' or 'output' not in tile_info:
                continue
            
            tile_output = tile_info['output']
            
            # Calculate output positions (scaled)
            x1 = tile_info['x1'] * scale
            y1 = tile_info['y1'] * scale
            x2 = tile_info['x2'] * scale
            y2 = tile_info['y2'] * scale
            
            # Calculate padding offsets
            pad_left = (tile_info['x1'] - tile_info['x1_pad']) * scale
            pad_top = (tile_info['y1'] - tile_info['y1_pad']) * scale
            pad_right = (tile_info['x2_pad'] - tile_info['x2']) * scale
            pad_bottom = (tile_info['y2_pad'] - tile_info['y2']) * scale
            
            # Extract the non-padded region from tile output
            th, tw = tile_output.shape[:2]
            tile_content = tile_output[pad_top:th-pad_bottom if pad_bottom > 0 else th,
                                       pad_left:tw-pad_right if pad_right > 0 else tw]
            
            # Create blending weight (feather edges)
            tile_h, tile_w = tile_content.shape[:2]
            blend_weight = np.ones((tile_h, tile_w, 1), dtype=np.float32)
            
            # Feather the edges for smooth blending
            feather = min(scaled_pad // 2, 16)
            if feather > 0:
                for i in range(feather):
                    alpha = i / feather
                    if pad_left > 0 and i < tile_w:
                        blend_weight[:, i, 0] *= alpha
                    if pad_right > 0 and tile_w - 1 - i >= 0:
                        blend_weight[:, tile_w - 1 - i, 0] *= alpha
                    if pad_top > 0 and i < tile_h:
                        blend_weight[i, :, 0] *= alpha
                    if pad_bottom > 0 and tile_h - 1 - i >= 0:
                        blend_weight[tile_h - 1 - i, :, 0] *= alpha
            
            # Add to output with blending
            actual_h = min(y2 - y1, tile_h)
            actual_w = min(x2 - x1, tile_w)
            
            output[y1:y1+actual_h, x1:x1+actual_w] += tile_content[:actual_h, :actual_w].astype(np.float32) * blend_weight[:actual_h, :actual_w]
            weight_map[y1:y1+actual_h, x1:x1+actual_w] += blend_weight[:actual_h, :actual_w]
        
        # Normalize by weight map
        weight_map = np.maximum(weight_map, 1e-8)  # Avoid division by zero
        output = output / weight_map
        
        return output.astype(np.uint8)
    
    def upscale_parallel(
        self,
        image: np.ndarray,
        model_name: str,
        output_scale: int = None,
        tile_size: int = None,
        progress_callback=None
    ) -> np.ndarray:
        """
        Upscale image using parallel tile processing for improved performance
        
        On CPU: Uses ThreadPoolExecutor for parallel tile processing
        On GPU: Uses the standard RealESRGAN tiling (GPU parallelism happens internally)
        
        Args:
            image: Input image (BGR numpy array)
            model_name: Model to use
            output_scale: Output scale factor
            tile_size: Tile size (None for auto)
            progress_callback: Optional callback(current, total) for progress updates
        
        Returns:
            Upscaled image
        """
        effective_tile = tile_size if tile_size else self.tile_size
        model_info = self.AVAILABLE_MODELS.get(model_name, {})
        scale = output_scale or model_info.get("scale", 4)
        
        h, w = image.shape[:2]
        
        # For GPU, use standard RealESRGAN (it handles GPU parallelism internally)
        # For CPU with many tiles, use parallel processing
        tiles_x = (w + effective_tile - 1) // effective_tile
        tiles_y = (h + effective_tile - 1) // effective_tile
        total_tiles = tiles_x * tiles_y
        
        # Only use parallel processing on CPU when there are multiple tiles
        use_parallel = self.device == "cpu" and total_tiles > 4 and self.parallel_tiles
        
        if use_parallel:
            print(f"⚡ Parallel tile processing: {total_tiles} tiles using {self.num_workers} workers")
            
            # Load model once
            model = self.load_model(model_name)
            if hasattr(model, 'tile'):
                model.tile = 0  # Disable internal tiling since we're doing it ourselves
            
            # Extract tiles
            tiles = self._extract_tiles(image, effective_tile, tile_pad=32)
            
            # Process tiles in parallel using threads
            # (Threads work well here because the GIL is released during numpy/torch operations)
            processed = 0
            
            def process_with_progress(tile_info):
                nonlocal processed
                result = self._process_tile_cpu(tile_info, model, scale)
                processed += 1
                if progress_callback:
                    progress_callback(processed, total_tiles)
                else:
                    print(f"      Tile {processed}/{total_tiles}", end='\r')
                return result
            
            with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
                processed_tiles = list(executor.map(process_with_progress, tiles))
            
            print()  # New line after progress
            
            # Assemble tiles
            output = self._assemble_tiles(processed_tiles, image.shape, scale, tile_pad=32)
            
            return output
        else:
            # Use standard RealESRGAN processing (handles tiling internally)
            model = self.load_model(model_name)
            if hasattr(model, 'tile'):
                model.tile = effective_tile
            
            output, _ = model.enhance(image, outscale=scale)
            return output

    def enhance_face_codeformer(self, image: np.ndarray, fidelity_weight: float = 0.7) -> np.ndarray:
        """
        Enhance faces using CodeFormer with fidelity control
        
        Args:
            image: Input image (BGR)
            fidelity_weight: 0.0-1.0, higher = more realistic/faithful to original
                           0.0-0.5 = better quality but may alter identity
                           0.5-1.0 = more realistic, preserves identity
        """
        model = self.load_model("CodeFormer")
        
        # If CodeFormer failed to load and fell back to GFPGAN
        if hasattr(model, 'enhance'):
            _, _, output = model.enhance(image, has_aligned=False, only_center_face=False, paste_back=True)
            return output
        
        try:
            net = model['net']
            face_helper = model['face_helper']
            
            face_helper.clean_all()
            face_helper.read_image(image)
            face_helper.get_face_landmarks_5(only_center_face=False, eye_dist_threshold=5)
            face_helper.align_warp_face()
            
            for idx, cropped_face in enumerate(face_helper.cropped_faces):
                # Normalize
                cropped_face_t = torch.from_numpy(cropped_face).permute(2, 0, 1).unsqueeze(0).float()
                cropped_face_t = cropped_face_t / 255.0
                cropped_face_t = cropped_face_t.to(self.device)
                
                with torch.no_grad():
                    output = net(cropped_face_t, w=fidelity_weight, adain=True)[0]
                    restored_face = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
                    restored_face = np.clip(restored_face * 255, 0, 255).astype(np.uint8)
                
                face_helper.add_restored_face(restored_face)
            
            face_helper.get_inverse_affine(None)
            output = face_helper.paste_faces_to_input_image()
            
            return output
            
        except Exception as e:
            print(f"⚠️ CodeFormer processing failed: {e}, falling back to GFPGAN")
            gfpgan = self._load_gfpgan()
            _, _, output = gfpgan.enhance(image, has_aligned=False, only_center_face=False, paste_back=True)
            return output

    def load_model(self, model_name: str):
        """Load a model into memory"""
        if model_name in self.loaded_models:
            return self.loaded_models[model_name]
        
        model_info = self.AVAILABLE_MODELS[model_name]
        
        if model_info["type"] in ["realesrgan", "realesrgan_anime", "realesrnet"]:
            model = self._load_realesrgan(model_name)
        elif model_info["type"] == "gfpgan":
            model = self._load_gfpgan()
        elif model_info["type"] == "codeformer":
            model = self._load_codeformer()
        else:
            raise ValueError(f"Unknown model type: {model_info['type']}")
        
        self.loaded_models[model_name] = model
        return model
    
    def unload_model(self, model_name: str):
        """Unload a model from memory"""
        if model_name in self.loaded_models:
            del self.loaded_models[model_name]
            if self.device == "cuda":
                torch.cuda.empty_cache()
            print(f"✓ Unloaded {model_name}")
    
    def clear_memory(self):
        """Clear all models and GPU memory"""
        for model_name in list(self.loaded_models.keys()):
            del self.loaded_models[model_name]
        self.loaded_models = {}
        if self.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        print("✓ Cleared all models and GPU memory")
    
    def set_tile_size(self, tile_size: int):
        """Manually set tile size (smaller = less VRAM usage)"""
        self.tile_size = tile_size
        # Reload any loaded models with new tile size
        for model_name in list(self.loaded_models.keys()):
            self.unload_model(model_name)
        print(f"✓ Tile size set to {tile_size}px - models will reload with new settings")
    
    def upscale(
        self,
        image: Union[np.ndarray, Image.Image, str, Path],
        model_name: str = "RealESRGAN_x4plus",
        output_scale: Optional[float] = None,
        face_enhance: bool = False,
        denoise_strength: float = 0.5,
        tile_size: int = None,
        use_parallel: bool = None  # None = auto-detect
    ) -> np.ndarray:
        """
        Upscale an image using the specified model
        
        Args:
            image: Input image (numpy array, PIL Image, or path)
            model_name: Name of the model to use
            output_scale: Final output scale (None = use model's native scale)
            face_enhance: Whether to apply face enhancement
            denoise_strength: Denoising strength (0-1)
            tile_size: Tile size for processing (None = use auto-detected size)
            use_parallel: Use parallel tile processing (None = auto for CPU)
        
        Returns:
            Upscaled image as numpy array (BGR format)
        """
        # Aggressive memory clearing before processing
        if self.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            import gc
            gc.collect()
        
        # Load image
        if isinstance(image, (str, Path)):
            img = cv2.imread(str(image), cv2.IMREAD_UNCHANGED)
        elif isinstance(image, Image.Image):
            img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        else:
            img = image
        
        if img is None:
            raise ValueError("Failed to load image")
        
        # Check image size and warn if very large
        h, w = img.shape[:2]
        megapixels = (h * w) / 1_000_000
        if megapixels > 4:
            print(f"⚠️  Large image ({w}x{h}, {megapixels:.1f}MP) - processing may be slow")
        
        # Update tile size if specified
        effective_tile = tile_size if tile_size else self.tile_size
        
        model_info = self.AVAILABLE_MODELS[model_name]
        
        # Determine if we should use parallel processing
        tiles_x = (w + effective_tile - 1) // effective_tile
        tiles_y = (h + effective_tile - 1) // effective_tile
        total_tiles = tiles_x * tiles_y
        
        # Auto-detect parallel mode: use on CPU when there are many tiles
        if use_parallel is None:
            use_parallel = (self.device == "cpu" and total_tiles > 4 and 
                          self.parallel_tiles and model_info["type"] not in ["gfpgan", "codeformer"])
        
        # Load model (or update its tile setting)
        if model_name in self.loaded_models:
            model = self.loaded_models[model_name]
            if hasattr(model, 'tile'):
                model.tile = effective_tile
        else:
            # Temporarily set tile size for loading
            original_tile = self.tile_size
            if tile_size:
                self.tile_size = tile_size
            model = self.load_model(model_name)
            self.tile_size = original_tile
        
        try:
            # Upscale
            if model_info["type"] == "gfpgan":
                _, _, output = model.enhance(
                    img,
                    has_aligned=False,
                    only_center_face=False,
                    paste_back=True
                )
            elif use_parallel:
                # Use parallel tile processing for CPU
                output = self.upscale_parallel(
                    img, model_name, 
                    output_scale=output_scale or model_info["scale"],
                    tile_size=effective_tile
                )
            else:
                output, _ = model.enhance(img, outscale=output_scale or model_info["scale"])
            
            # Apply face enhancement if requested
            if face_enhance and model_info["type"] != "gfpgan":
                try:
                    # Clear some memory first
                    if self.device == "cuda":
                        torch.cuda.empty_cache()
                    
                    face_model = self.load_model("GFPGAN_v1.4")
                    _, _, output = face_model.enhance(
                        output,
                        has_aligned=False,
                        only_center_face=False,
                        paste_back=True
                    )
                except Exception as e:
                    print(f"⚠️  Face enhancement failed: {e}")
            
            # Clear memory after upscaling
            if self.device == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            
            # Unload model after use to free memory (critical for 8GB GPUs)
            if model_name in self.loaded_models:
                print(f"  Unloading {model_name} to free memory...")
                self.unload_model(model_name)
            
            return output
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                # Clear all memory and try with smaller tiles
                if effective_tile > 64:
                    new_tile = effective_tile // 2
                    print(f"⚠️  OOM error - clearing memory and retrying with smaller tiles ({new_tile}px)...")
                    if self.device == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                        import gc
                        gc.collect()
                    self.unload_model(model_name)
                    return self.upscale(
                        img, model_name, output_scale, face_enhance, 
                        denoise_strength, tile_size=new_tile
                    )
            raise
        
        finally:
            # Always clear cache after processing
            if self.device == "cuda":
                torch.cuda.empty_cache()
    
    def batch_upscale(
        self,
        input_dir: Union[str, Path],
        output_dir: Union[str, Path],
        model_name: str = "RealESRGAN_x4plus",
        **kwargs
    ):
        """Batch upscale all images in a directory"""
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tiff'}
        images = [f for f in input_dir.iterdir() if f.suffix.lower() in image_extensions]
        
        results = []
        for img_path in images:
            try:
                output = self.upscale(img_path, model_name, **kwargs)
                output_path = output_dir / f"{img_path.stem}_upscaled{img_path.suffix}"
                cv2.imwrite(str(output_path), output)
                results.append({"input": str(img_path), "output": str(output_path), "status": "success"})
            except Exception as e:
                results.append({"input": str(img_path), "error": str(e), "status": "failed"})
        
        return results


class ImagePreprocessor:
    """Image preprocessing utilities"""
    
    @staticmethod
    def denoise(image: np.ndarray, strength: float = 0.5) -> np.ndarray:
        """Apply denoising filter"""
        h = int(10 * strength)
        if h > 0:
            return cv2.fastNlMeansDenoisingColored(image, None, h, h, 7, 21)
        return image
    
    @staticmethod
    def adjust_brightness_contrast(
        image: np.ndarray, 
        brightness: float = 0, 
        contrast: float = 1.0
    ) -> np.ndarray:
        """Adjust brightness and contrast"""
        return cv2.convertScaleAbs(image, alpha=contrast, beta=brightness)
    
    @staticmethod
    def sharpen(image: np.ndarray, strength: float = 0.5) -> np.ndarray:
        """Apply sharpening filter"""
        if strength <= 0:
            return image
        
        kernel = np.array([
            [-1, -1, -1],
            [-1, 9 + strength * 2, -1],
            [-1, -1, -1]
        ]) / (1 + strength * 2)
        
        return cv2.filter2D(image, -1, kernel)
    
    @staticmethod
    def auto_color_correct(image: np.ndarray) -> np.ndarray:
        """Auto color correction using histogram equalization"""
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


class ImagePostprocessor:
    """Image postprocessing utilities"""
    
    @staticmethod
    def unsharp_mask(
        image: np.ndarray,
        sigma: float = 1.0,
        strength: float = 0.5,
        threshold: int = 0
    ) -> np.ndarray:
        """Apply unsharp mask for edge enhancement"""
        blurred = cv2.GaussianBlur(image, (0, 0), sigma)
        sharpened = cv2.addWeighted(image, 1 + strength, blurred, -strength, 0)
        
        if threshold > 0:
            low_contrast_mask = np.abs(image.astype(float) - blurred.astype(float)) < threshold
            sharpened[low_contrast_mask] = image[low_contrast_mask]
        
        return sharpened
    
    @staticmethod
    def reduce_artifacts(image: np.ndarray, strength: float = 0.3) -> np.ndarray:
        """Reduce AI upscaling artifacts"""
        kernel_size = 3 if strength < 0.5 else 5
        return cv2.bilateralFilter(image, kernel_size, 75 * strength, 75 * strength)


def main():
    """Test the upscaler engine"""
    engine = UpscalerEngine()
    
    print("\nAvailable models:")
    for name, desc in engine.get_available_models().items():
        print(f"  - {name}: {desc}")
    
    print("\nUpscaler engine ready!")
    print("Use: engine.upscale(image_path, model_name) to upscale images")


if __name__ == "__main__":
    main()
