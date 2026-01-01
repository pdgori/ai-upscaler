"""
Test memory optimization settings
Run this to verify GPU memory management is working correctly
"""

import torch
import os
import gc

print("=" * 60)
print("AI Upscaler - Memory Optimization Test")
print("=" * 60)
print()

# Check environment variables
print("📋 Environment Variables:")
pytorch_alloc_conf = os.environ.get('PYTORCH_CUDA_ALLOC_CONF', 'Not set')
no_caching = os.environ.get('PYTORCH_NO_CUDA_MEMORY_CACHING', 'Not set')
print(f"  PYTORCH_CUDA_ALLOC_CONF: {pytorch_alloc_conf}")
print(f"  PYTORCH_NO_CUDA_MEMORY_CACHING: {no_caching}")
print()

# Check CUDA availability
print("🔍 CUDA Status:")
cuda_available = torch.cuda.is_available()
print(f"  CUDA Available: {cuda_available}")

if cuda_available:
    print(f"  CUDA Version: {torch.version.cuda}")
    print(f"  PyTorch Version: {torch.__version__}")
    print(f"  Number of GPUs: {torch.cuda.device_count()}")
    print()
    
    # GPU details
    print("🖥️  GPU Information:")
    for i in range(torch.cuda.device_count()):
        gpu_name = torch.cuda.get_device_name(i)
        gpu_memory = torch.cuda.get_device_properties(i).total_memory / (1024**3)
        print(f"  GPU {i}: {gpu_name}")
        print(f"  Total Memory: {gpu_memory:.2f} GB")
        
        # Check current memory usage
        torch.cuda.empty_cache()
        allocated = torch.cuda.memory_allocated(i) / (1024**3)
        reserved = torch.cuda.memory_reserved(i) / (1024**3)
        print(f"  Allocated: {allocated:.3f} GB")
        print(f"  Reserved: {reserved:.3f} GB")
        print()
    
    # Test memory allocation and cleanup
    print("🧪 Testing Memory Management:")
    try:
        # Allocate some tensors
        print("  Allocating test tensors...")
        tensors = []
        for i in range(3):
            t = torch.randn(1000, 1000, 100, device='cuda')
            tensors.append(t)
            allocated = torch.cuda.memory_allocated(0) / (1024**3)
            print(f"    After tensor {i+1}: {allocated:.3f} GB allocated")
        
        # Clear tensors
        print("  Clearing tensors...")
        del tensors
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        
        allocated = torch.cuda.memory_allocated(0) / (1024**3)
        reserved = torch.cuda.memory_reserved(0) / (1024**3)
        print(f"    After cleanup: {allocated:.3f} GB allocated, {reserved:.3f} GB reserved")
        print("  ✅ Memory cleanup successful!")
        print()
        
    except RuntimeError as e:
        print(f"  ❌ Error during memory test: {e}")
        print()
    
    # Test upscaler engine
    print("🚀 Testing Upscaler Engine:")
    try:
        from upscaler_engine import UpscalerEngine
        
        print("  Initializing engine...")
        engine = UpscalerEngine()
        print("  ✅ Engine initialized successfully!")
        print()
        
        print("📊 Configuration Summary:")
        print(f"  Device: {engine.device}")
        print(f"  Tile Size: {engine.tile_size}px")
        print(f"  FP16 Enabled: {engine.half_precision}")
        print()
        
        # Test model loading
        print("  Testing model load (this may download models)...")
        model = engine.load_model("RealESRGAN_x4plus")
        print("  ✅ Model loaded successfully!")
        
        # Check memory after model load
        allocated = torch.cuda.memory_allocated(0) / (1024**3)
        reserved = torch.cuda.memory_reserved(0) / (1024**3)
        print(f"  Memory after model load: {allocated:.3f} GB allocated, {reserved:.3f} GB reserved")
        
        # Clean up
        engine.clear_memory()
        allocated = torch.cuda.memory_allocated(0) / (1024**3)
        print(f"  Memory after cleanup: {allocated:.3f} GB")
        print()
        
    except Exception as e:
        print(f"  ⚠️  Warning: {e}")
        print()

else:
    print("  ⚠️  CUDA not available - running in CPU mode")
    print()

print("=" * 60)
print("Test Complete!")
print()

# Recommendations
if cuda_available:
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if gpu_memory <= 8:
        print("💡 Recommendations for your 8GB GPU:")
        print("  • Use tile sizes between 128-192px")
        print("  • Process one image at a time")
        print("  • Use 2x upscaling for large images")
        print("  • Disable face enhancement for very large images")
        print("  • Close other GPU-intensive applications")
        if pytorch_alloc_conf == 'Not set':
            print("  ⚠️  Consider setting PYTORCH_CUDA_ALLOC_CONF environment variable")
            print("     Run with: run_with_memory_optimization.bat")
    else:
        print("✅ Your GPU has sufficient memory for most operations!")

print()
