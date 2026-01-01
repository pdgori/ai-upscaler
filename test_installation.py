#!/usr/bin/env python3
"""
Test script to verify AI Upscaler installation
"""

import sys
from pathlib import Path

def test_imports():
    """Test all required imports"""
    print("🔍 Testing imports...")
    
    tests = []
    
    # Core
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        tests.append(("PyTorch", True, f"CUDA: {'✅' if cuda_available else '❌'} ({torch.cuda.device_count()} GPUs)"))
    except ImportError as e:
        tests.append(("PyTorch", False, str(e)))
    
    try:
        import numpy
        tests.append(("NumPy", True, numpy.__version__))
    except ImportError as e:
        tests.append(("NumPy", False, str(e)))
    
    try:
        import cv2
        tests.append(("OpenCV", True, cv2.__version__))
    except ImportError as e:
        tests.append(("OpenCV", False, str(e)))
    
    try:
        from PIL import Image
        import PIL
        tests.append(("Pillow", True, PIL.__version__))
    except ImportError as e:
        tests.append(("Pillow", False, str(e)))
    
    # AI Models
    try:
        import basicsr
        tests.append(("BasicSR", True, "OK"))
    except ImportError as e:
        tests.append(("BasicSR", False, str(e)))
    
    try:
        import realesrgan
        tests.append(("Real-ESRGAN", True, "OK"))
    except ImportError as e:
        tests.append(("Real-ESRGAN", False, str(e)))
    
    try:
        import gfpgan
        tests.append(("GFPGAN", True, "OK"))
    except ImportError as e:
        tests.append(("GFPGAN", False, str(e)))
    
    try:
        import facexlib
        tests.append(("FaceXLib", True, "OK"))
    except ImportError as e:
        tests.append(("FaceXLib", False, str(e)))
    
    # Web interface
    try:
        import gradio
        tests.append(("Gradio", True, gradio.__version__))
    except ImportError as e:
        tests.append(("Gradio", False, str(e)))
    
    # Print results
    print("\n" + "="*50)
    print("📦 Dependency Check Results")
    print("="*50)
    
    all_passed = True
    for name, passed, info in tests:
        status = "✅" if passed else "❌"
        print(f"{status} {name}: {info}")
        if not passed:
            all_passed = False
    
    return all_passed


def test_upscaler_engine():
    """Test the upscaler engine"""
    print("\n🔍 Testing Upscaler Engine...")
    
    try:
        from upscaler_engine import UpscalerEngine
        engine = UpscalerEngine()
        
        print(f"  ✅ Engine initialized on device: {engine.device}")
        
        models = engine.get_available_models()
        print(f"  ✅ Available models: {len(models)}")
        
        for name, desc in models.items():
            print(f"     - {name}")
        
        return True
    except Exception as e:
        print(f"  ❌ Error: {e}")
        return False


def test_gradio_interface():
    """Test Gradio interface creation"""
    print("\n🔍 Testing Gradio Interface...")
    
    try:
        from app import create_interface
        demo = create_interface()
        print("  ✅ Gradio interface created successfully")
        return True
    except Exception as e:
        print(f"  ❌ Error: {e}")
        return False


def create_test_image():
    """Create a simple test image"""
    print("\n🔍 Creating test image...")
    
    try:
        import numpy as np
        from PIL import Image
        
        # Create a simple gradient image with shapes
        width, height = 256, 256
        img = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Gradient background
        for y in range(height):
            for x in range(width):
                img[y, x] = [
                    int(255 * x / width),
                    int(255 * y / height),
                    128
                ]
        
        # Add some shapes
        import cv2
        cv2.rectangle(img, (50, 50), (100, 100), (255, 255, 255), 2)
        cv2.circle(img, (180, 80), 30, (0, 255, 0), 2)
        cv2.putText(img, "TEST", (80, 180), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Save
        output_path = Path(__file__).parent / "inputs" / "test_image.png"
        output_path.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(output_path), img)
        
        print(f"  ✅ Test image created: {output_path}")
        return output_path
    except Exception as e:
        print(f"  ❌ Error: {e}")
        return None


def run_simple_upscale_test(test_image_path):
    """Run a simple upscale test"""
    print("\n🔍 Running upscale test...")
    
    try:
        from upscaler_engine import UpscalerEngine
        import cv2
        
        engine = UpscalerEngine()
        
        # Load test image
        img = cv2.imread(str(test_image_path))
        if img is None:
            print("  ❌ Could not load test image")
            return False
        
        original_shape = img.shape[:2]
        print(f"  📷 Original size: {original_shape[1]}x{original_shape[0]}")
        
        # Note: This will download the model on first run
        print("  ⏳ Upscaling (this may download the model on first run)...")
        
        output = engine.upscale(
            img,
            model_name="RealESRGAN_x4plus",
            output_scale=2  # Use 2x to be faster
        )
        
        output_shape = output.shape[:2]
        print(f"  📷 Output size: {output_shape[1]}x{output_shape[0]}")
        
        # Save output
        output_path = Path(__file__).parent / "outputs" / "test_upscaled.png"
        output_path.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(output_path), output)
        
        print(f"  ✅ Upscaled image saved: {output_path}")
        return True
        
    except Exception as e:
        print(f"  ❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("\n" + "="*60)
    print("🧪 AI Image Upscaler - Installation Test")
    print("="*60)
    
    results = []
    
    # Test 1: Imports
    results.append(("Imports", test_imports()))
    
    # Test 2: Upscaler Engine
    results.append(("Upscaler Engine", test_upscaler_engine()))
    
    # Test 3: Gradio Interface
    results.append(("Gradio Interface", test_gradio_interface()))
    
    # Test 4: Create test image
    test_image = create_test_image()
    results.append(("Create Test Image", test_image is not None))
    
    # Test 5: Simple upscale (optional, requires model download)
    print("\n" + "-"*50)
    run_upscale = input("Run upscale test? (requires model download, ~100MB) [y/N]: ").strip().lower()
    if run_upscale == 'y' and test_image:
        results.append(("Upscale Test", run_simple_upscale_test(test_image)))
    
    # Summary
    print("\n" + "="*60)
    print("📊 Test Summary")
    print("="*60)
    
    all_passed = True
    for name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {status}: {name}")
        if not passed:
            all_passed = False
    
    print()
    if all_passed:
        print("🎉 All tests passed! The upscaler is ready to use.")
        print("\nTo start the web interface, run:")
        print("  python app.py")
        print("\nTo use the command line interface:")
        print("  python cli.py --help")
    else:
        print("⚠️  Some tests failed. Please install missing dependencies:")
        print("  pip install -r requirements.txt")
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
