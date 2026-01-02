"""
Multi-Provider AI Video Generation System
Supports multiple cloud APIs for image-to-video generation with easy switching.

Supported Providers:
- Replicate (existing) - Uses Kling/Wan models via Replicate's infrastructure
- FAL.ai - Fast inference with Kling 2.1/2.6 models
- PiAPI - Unofficial Kling API with all versions (1.5-2.6)
- Official Kling AI - Direct access to Kuaishou's API (requires Chinese account)

Each provider has different pricing, speed, and model availability.
"""

import os
import cv2
import jwt
import time
import json
import hmac
import hashlib
import tempfile
import requests
import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, Callable, List, Tuple, Dict, Any
from PIL import Image
from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class VideoProvider(Enum):
    """Available video generation providers"""
    REPLICATE = "replicate"
    FAL_AI = "fal_ai"
    PIAPI = "piapi"
    KLING_OFFICIAL = "kling_official"


@dataclass
class VideoGenerationResult:
    """Result from video generation"""
    success: bool
    video_path: Optional[str] = None
    error_message: Optional[str] = None
    duration_seconds: float = 0
    estimated_cost: float = 0
    provider: str = ""
    model_used: str = ""


@dataclass
class ProviderModel:
    """Model configuration for a provider"""
    id: str
    name: str
    description: str
    price_per_sec: float
    max_duration: int
    supports_audio: bool = False


class BaseVideoProvider(ABC):
    """Abstract base class for video generation providers"""

    def __init__(self):
        self.models: Dict[str, ProviderModel] = {}
        self.selected_model: str = ""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable provider name"""
        pass

    @property
    @abstractmethod
    def provider_id(self) -> VideoProvider:
        """Provider enum identifier"""
        pass

    @property
    @abstractmethod
    def api_key_env_var(self) -> str:
        """Environment variable name for API key"""
        pass

    @property
    def api_key_url(self) -> str:
        """URL where users can get API key"""
        return ""

    @abstractmethod
    def is_available(self) -> bool:
        """Check if provider is configured and available"""
        pass

    @abstractmethod
    def generate_video(
        self,
        image: np.ndarray,
        prompt: str,
        duration: int = 5,
        resolution: str = "720p",
        progress_callback: Optional[Callable] = None
    ) -> VideoGenerationResult:
        """Generate video from image and prompt"""
        pass

    def get_available_models(self) -> List[Tuple[str, str]]:
        """Get list of available models as (key, display_name) tuples"""
        return [(k, v.name) for k, v in self.models.items()]

    def set_model(self, model_key: str):
        """Set the model to use for generation"""
        if model_key in self.models:
            self.selected_model = model_key
            print(f"Selected model: {self.models[model_key].name}")

    def _prepare_image(self, image: np.ndarray, max_size: int = 1280) -> str:
        """Prepare image and save to temp file, returns path"""
        if isinstance(image, np.ndarray):
            if len(image.shape) == 3 and image.shape[2] == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image
            pil_image = Image.fromarray(image_rgb)
        else:
            pil_image = image

        # Resize if too large
        width, height = pil_image.size
        if max(width, height) > max_size:
            scale = max_size / max(width, height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            pil_image = pil_image.resize((new_width, new_height), Image.LANCZOS)

        if pil_image.mode == 'RGBA':
            pil_image = pil_image.convert('RGB')

        temp_dir = tempfile.mkdtemp()
        temp_path = os.path.join(temp_dir, "input_image.jpg")
        pil_image.save(temp_path, format="JPEG", quality=90)

        return temp_path

    def _download_video(self, url: str, output_dir: str = None) -> str:
        """Download video from URL to temp file"""
        response = requests.get(url, stream=True)
        response.raise_for_status()

        if output_dir is None:
            output_dir = tempfile.mkdtemp()

        output_path = os.path.join(output_dir, "generated_video.mp4")

        with open(output_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        return output_path


# =============================================================================
# REPLICATE PROVIDER
# =============================================================================

class ReplicateProvider(BaseVideoProvider):
    """
    Replicate API provider for Kling/Wan video generation.

    Get API key at: https://replicate.com/account/api-tokens
    Pricing: ~$0.05-0.15 per second of video
    """

    def __init__(self, api_token: Optional[str] = None):
        super().__init__()
        self.api_token = api_token or os.environ.get("REPLICATE_API_TOKEN")

        self.models = {
            "kling-v2.1": ProviderModel(
                id="kwaivgi/kling-v2.1",
                name="Kling v2.1 (Best Quality)",
                description="Best for realistic human motion, expressions, gestures",
                price_per_sec=0.05,
                max_duration=10
            ),
            "wan-2.5": ProviderModel(
                id="wan-video/wan-2.5-i2v",
                name="Wan 2.5 (Good Balance)",
                description="Good quality, supports audio sync",
                price_per_sec=0.05,
                max_duration=10,
                supports_audio=True
            ),
            "wan-2.2-fast": ProviderModel(
                id="wan-video/wan-2.2-i2v-fast",
                name="Wan 2.2 Fast (Budget)",
                description="Faster and cheaper, good for testing",
                price_per_sec=0.02,
                max_duration=10
            ),
        }
        self.selected_model = "kling-v2.1"

    @property
    def provider_name(self) -> str:
        return "Replicate"

    @property
    def provider_id(self) -> VideoProvider:
        return VideoProvider.REPLICATE

    @property
    def api_key_env_var(self) -> str:
        return "REPLICATE_API_TOKEN"

    @property
    def api_key_url(self) -> str:
        return "https://replicate.com/account/api-tokens"

    def is_available(self) -> bool:
        return self.api_token is not None and len(self.api_token) > 0

    def generate_video(
        self,
        image: np.ndarray,
        prompt: str,
        duration: int = 5,
        resolution: str = "720p",
        progress_callback: Optional[Callable] = None
    ) -> VideoGenerationResult:

        if not self.is_available():
            return VideoGenerationResult(
                success=False,
                error_message=f"Replicate API key not set. Set {self.api_key_env_var} environment variable.",
                provider=self.provider_name
            )

        try:
            import replicate
        except ImportError:
            os.system("pip install replicate")
            import replicate

        model_info = self.models[self.selected_model]

        if progress_callback:
            progress_callback(0.1, f"Using {model_info.name}...")

        try:
            image_path = self._prepare_image(image)

            if progress_callback:
                progress_callback(0.2, f"Sending to AI: '{prompt}'...")

            # Kling only supports 5 or 10 second durations
            valid_duration = 5 if duration <= 7 else 10

            with open(image_path, "rb") as image_file:
                if "kling" in self.selected_model:
                    input_params = {
                        "prompt": prompt,
                        "start_image": image_file,
                        "duration": valid_duration,
                        "mode": "standard" if resolution in ["480p", "720p"] else "pro",
                    }
                else:  # Wan models
                    input_params = {
                        "prompt": prompt,
                        "image": image_file,
                        "duration": valid_duration,
                        "resolution": resolution,
                        "enable_prompt_expansion": True,
                    }

                if progress_callback:
                    progress_callback(0.3, f"AI is generating {valid_duration}s video...")

                output = replicate.run(model_info.id, input=input_params)

            # Clean up temp file
            try:
                os.remove(image_path)
            except:
                pass

            if progress_callback:
                progress_callback(0.9, "Downloading generated video...")

            # Handle output
            if isinstance(output, str):
                video_url = output
            elif hasattr(output, 'url'):
                video_url = output.url
            elif hasattr(output, '__iter__'):
                output_list = list(output)
                if output_list:
                    video_url = str(output_list[0])
                else:
                    raise ValueError("Empty output from model")
            else:
                video_url = str(output)

            video_path = self._download_video(video_url)

            return VideoGenerationResult(
                success=True,
                video_path=video_path,
                duration_seconds=valid_duration,
                estimated_cost=model_info.price_per_sec * valid_duration,
                provider=self.provider_name,
                model_used=model_info.name
            )

        except Exception as e:
            return VideoGenerationResult(
                success=False,
                error_message=str(e),
                provider=self.provider_name
            )


# =============================================================================
# FAL.AI PROVIDER
# =============================================================================

class FalAiProvider(BaseVideoProvider):
    """
    FAL.ai provider for Kling video generation.

    Get API key at: https://fal.ai/dashboard/keys
    Pricing: $0.25-0.45 per 5s video depending on model tier

    Features:
    - Fast inference times
    - Multiple Kling versions (2.1, 2.6)
    - Standard/Pro/Master tiers
    - Native audio generation support (2.6)
    """

    def __init__(self, api_key: Optional[str] = None):
        super().__init__()
        self.api_key = api_key or os.environ.get("FAL_KEY")

        self.models = {
            "kling-2.6-pro": ProviderModel(
                id="fal-ai/kling-video/v2.6/pro/image-to-video",
                name="Kling 2.6 Pro (Latest)",
                description="Latest version with native audio generation",
                price_per_sec=0.09,
                max_duration=10,
                supports_audio=True
            ),
            "kling-2.1-pro": ProviderModel(
                id="fal-ai/kling-video/v2.1/pro/image-to-video",
                name="Kling 2.1 Pro",
                description="High quality with excellent motion",
                price_per_sec=0.09,
                max_duration=10
            ),
            "kling-2.1-standard": ProviderModel(
                id="fal-ai/kling-video/v2.1/standard/image-to-video",
                name="Kling 2.1 Standard (Budget)",
                description="Cost-efficient, good quality",
                price_per_sec=0.05,
                max_duration=10
            ),
            "kling-2.1-master": ProviderModel(
                id="fal-ai/kling-video/v2.1/master/image-to-video",
                name="Kling 2.1 Master (Premium)",
                description="Top-tier quality and motion fluidity",
                price_per_sec=0.12,
                max_duration=10
            ),
        }
        self.selected_model = "kling-2.1-pro"

    @property
    def provider_name(self) -> str:
        return "FAL.ai"

    @property
    def provider_id(self) -> VideoProvider:
        return VideoProvider.FAL_AI

    @property
    def api_key_env_var(self) -> str:
        return "FAL_KEY"

    @property
    def api_key_url(self) -> str:
        return "https://fal.ai/dashboard/keys"

    def is_available(self) -> bool:
        return self.api_key is not None and len(self.api_key) > 0

    def generate_video(
        self,
        image: np.ndarray,
        prompt: str,
        duration: int = 5,
        resolution: str = "720p",
        progress_callback: Optional[Callable] = None
    ) -> VideoGenerationResult:

        if not self.is_available():
            return VideoGenerationResult(
                success=False,
                error_message=f"FAL.ai API key not set. Set {self.api_key_env_var} environment variable.",
                provider=self.provider_name
            )

        try:
            import fal_client
        except ImportError:
            os.system("pip install fal-client")
            import fal_client

        # Set API key
        os.environ["FAL_KEY"] = self.api_key

        model_info = self.models[self.selected_model]

        if progress_callback:
            progress_callback(0.1, f"Using {model_info.name}...")

        try:
            image_path = self._prepare_image(image)

            if progress_callback:
                progress_callback(0.15, "Uploading image to FAL.ai...")

            # Upload image to FAL
            image_url = fal_client.upload_file(image_path)

            if progress_callback:
                progress_callback(0.2, f"Generating video: '{prompt}'...")

            # Determine duration (5 or 10 seconds)
            valid_duration = "5" if duration <= 7 else "10"

            # Map resolution to aspect ratio
            aspect_ratio = "16:9"  # Default
            if resolution == "720p":
                aspect_ratio = "16:9"
            elif resolution == "1080p":
                aspect_ratio = "16:9"
            elif resolution == "480p":
                aspect_ratio = "4:3"

            # Build arguments
            arguments = {
                "prompt": prompt,
                "image_url": image_url,
                "duration": valid_duration,
                "aspect_ratio": aspect_ratio,
            }

            # Add audio generation for 2.6
            if "2.6" in self.selected_model and model_info.supports_audio:
                arguments["generate_audio"] = True

            # Use subscribe for async with progress
            def on_queue_update(update):
                if progress_callback and hasattr(update, 'logs'):
                    for log in update.logs:
                        progress_callback(0.5, log.get("message", "Processing..."))

            result = fal_client.subscribe(
                model_info.id,
                arguments=arguments,
                with_logs=True,
                on_queue_update=on_queue_update
            )

            # Clean up temp file
            try:
                os.remove(image_path)
            except:
                pass

            if progress_callback:
                progress_callback(0.9, "Downloading generated video...")

            # Get video URL from result
            video_url = result.get("video", {}).get("url")
            if not video_url:
                raise ValueError("No video URL in response")

            video_path = self._download_video(video_url)

            return VideoGenerationResult(
                success=True,
                video_path=video_path,
                duration_seconds=int(valid_duration),
                estimated_cost=model_info.price_per_sec * int(valid_duration),
                provider=self.provider_name,
                model_used=model_info.name
            )

        except Exception as e:
            return VideoGenerationResult(
                success=False,
                error_message=str(e),
                provider=self.provider_name
            )


# =============================================================================
# PIAPI PROVIDER
# =============================================================================

class PiApiProvider(BaseVideoProvider):
    """
    PiAPI provider for Kling video generation.

    Get API key at: https://piapi.ai/workspace
    Pricing: Varies by model version, generally $0.02-0.10 per second

    Features:
    - Access to ALL Kling versions (1.5, 1.6, 2.0, 2.1, 2.5, 2.6)
    - Camera control options
    - Competitive pricing
    - No official Kling account needed
    """

    API_ENDPOINT = "https://api.piapi.ai/api/v1/task"

    def __init__(self, api_key: Optional[str] = None):
        super().__init__()
        self.api_key = api_key or os.environ.get("PIAPI_KEY")

        self.models = {
            "kling-2.6": ProviderModel(
                id="2.6",
                name="Kling 2.6 (Latest)",
                description="Latest with native audio generation",
                price_per_sec=0.08,
                max_duration=10,
                supports_audio=True
            ),
            "kling-2.5": ProviderModel(
                id="2.5",
                name="Kling 2.5",
                description="Excellent motion quality",
                price_per_sec=0.06,
                max_duration=10
            ),
            "kling-2.1-master": ProviderModel(
                id="2.1-master",
                name="Kling 2.1 Master",
                description="Premium quality tier",
                price_per_sec=0.10,
                max_duration=10
            ),
            "kling-2.1": ProviderModel(
                id="2.1",
                name="Kling 2.1 Pro",
                description="High quality standard",
                price_per_sec=0.05,
                max_duration=10
            ),
            "kling-1.6": ProviderModel(
                id="1.6",
                name="Kling 1.6 (Budget)",
                description="Older version, lower cost",
                price_per_sec=0.03,
                max_duration=10
            ),
        }
        self.selected_model = "kling-2.1"

    @property
    def provider_name(self) -> str:
        return "PiAPI"

    @property
    def provider_id(self) -> VideoProvider:
        return VideoProvider.PIAPI

    @property
    def api_key_env_var(self) -> str:
        return "PIAPI_KEY"

    @property
    def api_key_url(self) -> str:
        return "https://piapi.ai/workspace"

    def is_available(self) -> bool:
        return self.api_key is not None and len(self.api_key) > 0

    def _upload_image_to_url(self, image_path: str) -> str:
        """Upload image to a public URL service for PiAPI to access"""
        # Use imgbb or similar free hosting
        # For now, we'll use base64 data URL if the API supports it
        # Otherwise you'd need to upload to a public hosting service

        # Try file.io for temporary hosting
        try:
            with open(image_path, 'rb') as f:
                response = requests.post(
                    'https://file.io',
                    files={'file': f}
                )
                if response.status_code == 200:
                    return response.json().get('link')
        except:
            pass

        # Fallback: use imgbb if available
        imgbb_key = os.environ.get("IMGBB_API_KEY")
        if imgbb_key:
            try:
                with open(image_path, 'rb') as f:
                    import base64
                    b64_image = base64.b64encode(f.read()).decode('utf-8')
                    response = requests.post(
                        'https://api.imgbb.com/1/upload',
                        data={'key': imgbb_key, 'image': b64_image}
                    )
                    if response.status_code == 200:
                        return response.json()['data']['url']
            except:
                pass

        raise ValueError("Could not upload image. Set IMGBB_API_KEY for image hosting.")

    def generate_video(
        self,
        image: np.ndarray,
        prompt: str,
        duration: int = 5,
        resolution: str = "720p",
        progress_callback: Optional[Callable] = None
    ) -> VideoGenerationResult:

        if not self.is_available():
            return VideoGenerationResult(
                success=False,
                error_message=f"PiAPI key not set. Set {self.api_key_env_var} environment variable.",
                provider=self.provider_name
            )

        model_info = self.models[self.selected_model]

        if progress_callback:
            progress_callback(0.1, f"Using {model_info.name}...")

        try:
            image_path = self._prepare_image(image)

            if progress_callback:
                progress_callback(0.15, "Uploading image...")

            # Upload image to get public URL
            image_url = self._upload_image_to_url(image_path)

            if progress_callback:
                progress_callback(0.2, f"Creating video task: '{prompt}'...")

            # Determine duration and mode
            valid_duration = 5 if duration <= 7 else 10
            mode = "pro" if resolution in ["1080p", "1440p"] else "std"

            # Map resolution to aspect ratio
            aspect_ratio = "16:9"
            if "portrait" in prompt.lower() or "vertical" in prompt.lower():
                aspect_ratio = "9:16"

            # Build request
            headers = {
                "X-API-Key": self.api_key,
                "Content-Type": "application/json"
            }

            payload = {
                "model": "kling",
                "task_type": "video_generation",
                "input": {
                    "prompt": prompt,
                    "image_url": image_url,
                    "duration": valid_duration,
                    "aspect_ratio": aspect_ratio,
                    "mode": mode,
                    "version": model_info.id,
                }
            }

            # Add audio for 2.6
            if model_info.supports_audio:
                payload["input"]["enable_audio"] = True

            # Create task
            response = requests.post(self.API_ENDPOINT, headers=headers, json=payload)
            response.raise_for_status()

            result = response.json()
            task_id = result.get("data", {}).get("task_id")

            if not task_id:
                raise ValueError(f"No task ID in response: {result}")

            if progress_callback:
                progress_callback(0.3, f"Task created: {task_id}. Waiting for completion...")

            # Poll for completion
            status_url = f"{self.API_ENDPOINT}/{task_id}"
            max_wait = 300  # 5 minutes max
            start_time = time.time()

            while time.time() - start_time < max_wait:
                status_response = requests.get(status_url, headers=headers)
                status_data = status_response.json().get("data", {})

                status = status_data.get("status", "")

                if status == "Completed":
                    # Get video URL from output
                    output = status_data.get("output", {})
                    video_url = output.get("video_url") or output.get("url")

                    if not video_url:
                        raise ValueError(f"No video URL in completed task: {status_data}")

                    if progress_callback:
                        progress_callback(0.9, "Downloading video...")

                    video_path = self._download_video(video_url)

                    # Clean up
                    try:
                        os.remove(image_path)
                    except:
                        pass

                    return VideoGenerationResult(
                        success=True,
                        video_path=video_path,
                        duration_seconds=valid_duration,
                        estimated_cost=model_info.price_per_sec * valid_duration,
                        provider=self.provider_name,
                        model_used=model_info.name
                    )

                elif status == "Failed":
                    error = status_data.get("error", {}).get("message", "Unknown error")
                    raise ValueError(f"Task failed: {error}")

                else:
                    # Still processing
                    elapsed = time.time() - start_time
                    progress = min(0.3 + (elapsed / max_wait) * 0.5, 0.8)
                    if progress_callback:
                        progress_callback(progress, f"Processing... ({status})")
                    time.sleep(5)

            raise TimeoutError("Video generation timed out after 5 minutes")

        except Exception as e:
            return VideoGenerationResult(
                success=False,
                error_message=str(e),
                provider=self.provider_name
            )


# =============================================================================
# OFFICIAL KLING AI PROVIDER
# =============================================================================

class KlingOfficialProvider(BaseVideoProvider):
    """
    Official Kling AI API provider (direct access to Kuaishou's API).

    Get API keys at: https://app.klingai.com/global/dev/api-key
    Requires: Access Key (AK) and Secret Key (SK) for JWT authentication

    Note: May require Chinese phone number for registration.
    Pricing: Similar to other providers, official rates from Kuaishou.
    """

    API_BASE_URL = "https://api.klingai.com"

    def __init__(self, access_key: Optional[str] = None, secret_key: Optional[str] = None):
        super().__init__()
        self.access_key = access_key or os.environ.get("KLING_ACCESS_KEY")
        self.secret_key = secret_key or os.environ.get("KLING_SECRET_KEY")

        self.models = {
            "kling-v2": ProviderModel(
                id="kling-v2",
                name="Kling v2 (Official)",
                description="Official Kling v2 from Kuaishou",
                price_per_sec=0.05,
                max_duration=10
            ),
            "kling-v1.6": ProviderModel(
                id="kling-v1.6",
                name="Kling v1.6 (Official)",
                description="Stable version from Kuaishou",
                price_per_sec=0.03,
                max_duration=10
            ),
        }
        self.selected_model = "kling-v2"

    @property
    def provider_name(self) -> str:
        return "Kling AI (Official)"

    @property
    def provider_id(self) -> VideoProvider:
        return VideoProvider.KLING_OFFICIAL

    @property
    def api_key_env_var(self) -> str:
        return "KLING_ACCESS_KEY and KLING_SECRET_KEY"

    @property
    def api_key_url(self) -> str:
        return "https://app.klingai.com/global/dev/api-key"

    def is_available(self) -> bool:
        return (
            self.access_key is not None and len(self.access_key) > 0 and
            self.secret_key is not None and len(self.secret_key) > 0
        )

    def _generate_jwt_token(self) -> str:
        """Generate JWT token for Kling API authentication"""
        now = int(time.time())
        exp = now + 1800  # 30 minutes expiration

        payload = {
            "iss": self.access_key,
            "exp": exp,
            "nbf": now - 5  # Allow 5 seconds clock skew
        }

        token = jwt.encode(payload, self.secret_key, algorithm="HS256")
        return token

    def _upload_image_base64(self, image_path: str) -> str:
        """Convert image to base64 data URL"""
        import base64
        with open(image_path, 'rb') as f:
            image_data = base64.b64encode(f.read()).decode('utf-8')
        return f"data:image/jpeg;base64,{image_data}"

    def generate_video(
        self,
        image: np.ndarray,
        prompt: str,
        duration: int = 5,
        resolution: str = "720p",
        progress_callback: Optional[Callable] = None
    ) -> VideoGenerationResult:

        if not self.is_available():
            return VideoGenerationResult(
                success=False,
                error_message=f"Kling API keys not set. Set {self.api_key_env_var} environment variables.",
                provider=self.provider_name
            )

        model_info = self.models[self.selected_model]

        if progress_callback:
            progress_callback(0.1, f"Using {model_info.name}...")

        try:
            image_path = self._prepare_image(image)

            if progress_callback:
                progress_callback(0.15, "Preparing image...")

            # Generate JWT token
            token = self._generate_jwt_token()

            headers = {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json"
            }

            # For official API, we need to use their image upload endpoint first
            # or provide a publicly accessible URL

            # Option 1: Try to upload to Kling's image endpoint
            image_base64 = self._upload_image_base64(image_path)

            if progress_callback:
                progress_callback(0.2, f"Creating video: '{prompt}'...")

            valid_duration = 5 if duration <= 7 else 10

            # Create video generation task
            payload = {
                "model": model_info.id,
                "prompt": prompt,
                "image": image_base64,
                "duration": valid_duration,
                "mode": "pro" if resolution in ["1080p", "1440p"] else "standard"
            }

            create_url = f"{self.API_BASE_URL}/v1/videos/image2video"
            response = requests.post(create_url, headers=headers, json=payload)
            response.raise_for_status()

            result = response.json()
            task_id = result.get("data", {}).get("task_id")

            if not task_id:
                raise ValueError(f"No task ID in response: {result}")

            if progress_callback:
                progress_callback(0.3, f"Task created. Generating video...")

            # Poll for completion
            status_url = f"{self.API_BASE_URL}/v1/videos/image2video/{task_id}"
            max_wait = 300
            start_time = time.time()

            while time.time() - start_time < max_wait:
                status_response = requests.get(status_url, headers=headers)
                status_data = status_response.json().get("data", {})

                status = status_data.get("task_status", "")

                if status == "succeed":
                    video_url = status_data.get("task_result", {}).get("videos", [{}])[0].get("url")

                    if not video_url:
                        raise ValueError(f"No video URL in completed task")

                    if progress_callback:
                        progress_callback(0.9, "Downloading video...")

                    video_path = self._download_video(video_url)

                    try:
                        os.remove(image_path)
                    except:
                        pass

                    return VideoGenerationResult(
                        success=True,
                        video_path=video_path,
                        duration_seconds=valid_duration,
                        estimated_cost=model_info.price_per_sec * valid_duration,
                        provider=self.provider_name,
                        model_used=model_info.name
                    )

                elif status == "failed":
                    error = status_data.get("task_status_msg", "Unknown error")
                    raise ValueError(f"Task failed: {error}")

                else:
                    elapsed = time.time() - start_time
                    progress = min(0.3 + (elapsed / max_wait) * 0.5, 0.8)
                    if progress_callback:
                        progress_callback(progress, f"Processing... ({status})")
                    time.sleep(5)

            raise TimeoutError("Video generation timed out")

        except Exception as e:
            return VideoGenerationResult(
                success=False,
                error_message=str(e),
                provider=self.provider_name
            )


# =============================================================================
# VIDEO GENERATOR MANAGER
# =============================================================================

class VideoGeneratorManager:
    """
    Manager class for switching between video generation providers.

    Usage:
        manager = VideoGeneratorManager()
        manager.set_provider(VideoProvider.FAL_AI)
        result = manager.generate_video(image, prompt)
    """

    CONFIG_FILE = Path("config/video_provider_settings.json")

    def __init__(self):
        self.providers: Dict[VideoProvider, BaseVideoProvider] = {}
        self.current_provider: VideoProvider = VideoProvider.REPLICATE

        # Initialize all providers
        self._init_providers()

        # Load saved settings
        self._load_config()

    def _init_providers(self):
        """Initialize all available providers"""
        self.providers = {
            VideoProvider.REPLICATE: ReplicateProvider(),
            VideoProvider.FAL_AI: FalAiProvider(),
            VideoProvider.PIAPI: PiApiProvider(),
            VideoProvider.KLING_OFFICIAL: KlingOfficialProvider(),
        }

    def _load_config(self):
        """Load saved provider settings"""
        try:
            if self.CONFIG_FILE.exists():
                with open(self.CONFIG_FILE, 'r') as f:
                    config = json.load(f)
                    provider_str = config.get("current_provider", "replicate")
                    self.current_provider = VideoProvider(provider_str)

                    # Load selected models for each provider
                    for provider_id, model_key in config.get("selected_models", {}).items():
                        try:
                            provider = self.providers.get(VideoProvider(provider_id))
                            if provider:
                                provider.set_model(model_key)
                        except:
                            pass
        except Exception as e:
            print(f"Could not load video provider config: {e}")

    def _save_config(self):
        """Save current provider settings"""
        try:
            self.CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)

            selected_models = {}
            for provider_id, provider in self.providers.items():
                if provider.selected_model:
                    selected_models[provider_id.value] = provider.selected_model

            config = {
                "current_provider": self.current_provider.value,
                "selected_models": selected_models
            }

            with open(self.CONFIG_FILE, 'w') as f:
                json.dump(config, f, indent=2)
        except Exception as e:
            print(f"Could not save video provider config: {e}")

    def get_available_providers(self) -> List[Tuple[str, str, bool]]:
        """
        Get list of providers with availability status.
        Returns: [(provider_id, display_name, is_available), ...]
        """
        result = []
        for provider_id, provider in self.providers.items():
            result.append((
                provider_id.value,
                provider.provider_name,
                provider.is_available()
            ))
        return result

    def set_provider(self, provider: VideoProvider):
        """Set the current provider"""
        if provider in self.providers:
            self.current_provider = provider
            self._save_config()
            print(f"Switched to provider: {self.providers[provider].provider_name}")

    def get_current_provider(self) -> BaseVideoProvider:
        """Get the current active provider"""
        return self.providers[self.current_provider]

    def set_api_key(self, provider: VideoProvider, api_key: str, secret_key: str = None):
        """Set API key for a specific provider"""
        p = self.providers.get(provider)
        if p:
            if provider == VideoProvider.KLING_OFFICIAL:
                p.access_key = api_key
                p.secret_key = secret_key
                os.environ["KLING_ACCESS_KEY"] = api_key
                if secret_key:
                    os.environ["KLING_SECRET_KEY"] = secret_key
            elif provider == VideoProvider.FAL_AI:
                p.api_key = api_key
                os.environ["FAL_KEY"] = api_key
            elif provider == VideoProvider.PIAPI:
                p.api_key = api_key
                os.environ["PIAPI_KEY"] = api_key
            else:  # Replicate
                p.api_token = api_key
                os.environ["REPLICATE_API_TOKEN"] = api_key

    def get_models_for_provider(self, provider: VideoProvider = None) -> List[Tuple[str, str]]:
        """Get available models for a provider"""
        if provider is None:
            provider = self.current_provider
        return self.providers[provider].get_available_models()

    def set_model(self, model_key: str, provider: VideoProvider = None):
        """Set model for current or specified provider"""
        if provider is None:
            provider = self.current_provider
        self.providers[provider].set_model(model_key)
        self._save_config()

    def generate_video(
        self,
        image: np.ndarray,
        prompt: str,
        duration: int = 5,
        resolution: str = "720p",
        progress_callback: Optional[Callable] = None
    ) -> VideoGenerationResult:
        """
        Generate video using the current provider.

        Args:
            image: Source image (numpy array BGR)
            prompt: What should happen in the video
            duration: Video duration in seconds (5 or 10)
            resolution: "480p", "720p", or "1080p"
            progress_callback: Optional callback(progress, message)

        Returns:
            VideoGenerationResult with success status and video path
        """
        provider = self.get_current_provider()

        if not provider.is_available():
            # Try to find an available provider
            for p_id, p in self.providers.items():
                if p.is_available():
                    print(f"Current provider unavailable, using {p.provider_name}")
                    self.current_provider = p_id
                    provider = p
                    break
            else:
                return VideoGenerationResult(
                    success=False,
                    error_message="No video generation provider is configured. Please set an API key.",
                    provider="None"
                )

        return provider.generate_video(
            image=image,
            prompt=prompt,
            duration=duration,
            resolution=resolution,
            progress_callback=progress_callback
        )

    def get_provider_info(self, provider: VideoProvider = None) -> Dict[str, Any]:
        """Get detailed information about a provider"""
        if provider is None:
            provider = self.current_provider

        p = self.providers[provider]
        return {
            "name": p.provider_name,
            "id": provider.value,
            "available": p.is_available(),
            "api_key_env": p.api_key_env_var,
            "api_key_url": p.api_key_url,
            "models": [
                {
                    "key": k,
                    "name": v.name,
                    "description": v.description,
                    "price_per_sec": v.price_per_sec,
                    "max_duration": v.max_duration,
                    "supports_audio": v.supports_audio
                }
                for k, v in p.models.items()
            ],
            "selected_model": p.selected_model
        }


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

# Global manager instance
_manager: Optional[VideoGeneratorManager] = None

def get_video_manager() -> VideoGeneratorManager:
    """Get or create the global video generator manager"""
    global _manager
    if _manager is None:
        _manager = VideoGeneratorManager()
    return _manager


def generate_video(
    image: np.ndarray,
    prompt: str,
    duration: int = 5,
    provider: str = None,
    model: str = None,
    progress_callback: Optional[Callable] = None
) -> VideoGenerationResult:
    """
    Convenience function to generate video with optional provider/model selection.

    Args:
        image: Source image (numpy array)
        prompt: What should happen in the video
        duration: 5 or 10 seconds
        provider: Provider name (replicate, fal_ai, piapi, kling_official)
        model: Model key for the provider
        progress_callback: Optional progress callback

    Returns:
        VideoGenerationResult
    """
    manager = get_video_manager()

    if provider:
        try:
            manager.set_provider(VideoProvider(provider))
        except ValueError:
            pass

    if model:
        manager.set_model(model)

    return manager.generate_video(
        image=image,
        prompt=prompt,
        duration=duration,
        progress_callback=progress_callback
    )
