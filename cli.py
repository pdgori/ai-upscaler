#!/usr/bin/env python3
"""
AI Image Upscaler - Command Line Interface
Batch process images from command line
"""

import argparse
import sys
from pathlib import Path
from upscaler_engine import UpscalerEngine, ImagePreprocessor, ImagePostprocessor
import cv2


def main():
    parser = argparse.ArgumentParser(
        description="AI Image Upscaler CLI - Upscale images using AI models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Upscale a single image
  python cli.py -i photo.jpg -o photo_upscaled.jpg
  
  # Upscale with anime model
  python cli.py -i anime.png -o anime_4x.png -m RealESRGAN_x4_anime
  
  # Batch upscale a folder
  python cli.py -i ./input_folder -o ./output_folder --batch
  
  # Upscale with face enhancement
  python cli.py -i portrait.jpg -o portrait_enhanced.jpg --face-enhance
  
  # Use tiling for large images
  python cli.py -i large_photo.jpg -o large_upscaled.jpg --tile 512

Available models:
  - RealESRGAN_x4plus     : General purpose 4x upscaler (default)
  - RealESRGAN_x2plus     : Conservative 2x upscaler
  - RealESRGAN_x4_anime   : Optimized for anime/illustrations
  - RealESRNet_x4plus     : Faster, PSNR-oriented
  - GFPGAN_v1.4           : Face restoration
        """
    )
    
    # Required arguments
    parser.add_argument(
        "-i", "--input",
        required=True,
        help="Input image path or directory (for batch mode)"
    )
    
    parser.add_argument(
        "-o", "--output",
        required=True,
        help="Output image path or directory (for batch mode)"
    )
    
    # Model selection
    parser.add_argument(
        "-m", "--model",
        default="RealESRGAN_x4plus",
        choices=[
            "RealESRGAN_x4plus",
            "RealESRGAN_x2plus", 
            "RealESRGAN_x4_anime",
            "RealESRNet_x4plus",
            "GFPGAN_v1.4"
        ],
        help="Model to use for upscaling (default: RealESRGAN_x4plus)"
    )
    
    # Scale options
    parser.add_argument(
        "-s", "--scale",
        type=float,
        default=None,
        help="Output scale factor (default: model's native scale)"
    )
    
    # Enhancement options
    parser.add_argument(
        "--face-enhance",
        action="store_true",
        help="Apply GFPGAN face enhancement"
    )
    
    parser.add_argument(
        "--denoise",
        type=float,
        default=0.0,
        help="Denoise strength before upscaling (0-1, default: 0)"
    )
    
    parser.add_argument(
        "--sharpen",
        type=float,
        default=0.0,
        help="Sharpen strength after upscaling (0-1, default: 0)"
    )
    
    parser.add_argument(
        "--auto-color",
        action="store_true",
        help="Apply auto color correction"
    )
    
    # Performance options
    parser.add_argument(
        "--tile",
        type=int,
        default=0,
        help="Tile size for processing large images (0 = no tiling)"
    )
    
    parser.add_argument(
        "--device",
        default=None,
        choices=["cuda", "cpu"],
        help="Device to use (default: auto-detect)"
    )
    
    # Batch mode
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Batch process all images in input directory"
    )
    
    # Output format
    parser.add_argument(
        "--format",
        default=None,
        choices=["jpg", "png", "webp"],
        help="Output format (default: same as input)"
    )
    
    parser.add_argument(
        "--quality",
        type=int,
        default=95,
        help="Output quality for JPG/WebP (1-100, default: 95)"
    )
    
    # Verbosity
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Verbose output"
    )
    
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List available models and exit"
    )
    
    args = parser.parse_args()
    
    # List models mode
    if args.list_models:
        engine = UpscalerEngine()
        print("\nAvailable models:")
        print("-" * 50)
        for name, desc in engine.get_available_models().items():
            print(f"  {name}")
            print(f"    └─ {desc}")
        return 0
    
    # Validate inputs
    input_path = Path(args.input)
    output_path = Path(args.output)
    
    if args.batch:
        if not input_path.is_dir():
            print(f"Error: Input must be a directory in batch mode: {input_path}")
            return 1
        output_path.mkdir(parents=True, exist_ok=True)
    else:
        if not input_path.exists():
            print(f"Error: Input file not found: {input_path}")
            return 1
        output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Initialize engine
    print("\n🚀 Initializing AI Upscaler...")
    engine = UpscalerEngine(device=args.device)
    
    if args.verbose:
        print(f"  Device: {engine.device}")
        print(f"  Model: {args.model}")
    
    def process_single_image(img_path: Path, out_path: Path):
        """Process a single image"""
        if args.verbose:
            print(f"\n📷 Processing: {img_path}")
        
        # Load image
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"  ❌ Failed to load: {img_path}")
            return False
        
        original_shape = img.shape[:2]
        
        # Pre-processing
        if args.denoise > 0:
            if args.verbose:
                print(f"  Denoising (strength: {args.denoise})")
            img = ImagePreprocessor.denoise(img, args.denoise)
        
        if args.auto_color:
            if args.verbose:
                print("  Applying auto color correction")
            img = ImagePreprocessor.auto_color_correct(img)
        
        # Upscale
        if args.verbose:
            print(f"  Upscaling with {args.model}...")
        
        output = engine.upscale(
            img,
            model_name=args.model,
            output_scale=args.scale,
            face_enhance=args.face_enhance,
            tile_size=args.tile
        )
        
        # Post-processing
        if args.sharpen > 0:
            if args.verbose:
                print(f"  Sharpening (strength: {args.sharpen})")
            output = ImagePostprocessor.unsharp_mask(output, strength=args.sharpen)
        
        # Determine output format
        if args.format:
            out_path = out_path.with_suffix(f".{args.format}")
        
        # Save
        if out_path.suffix.lower() in ['.jpg', '.jpeg']:
            cv2.imwrite(str(out_path), output, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
        elif out_path.suffix.lower() == '.webp':
            cv2.imwrite(str(out_path), output, [cv2.IMWRITE_WEBP_QUALITY, args.quality])
        else:
            cv2.imwrite(str(out_path), output)
        
        output_shape = output.shape[:2]
        scale = output_shape[1] / original_shape[1]
        
        print(f"  ✅ Saved: {out_path} ({original_shape[1]}x{original_shape[0]} → {output_shape[1]}x{output_shape[0]}, {scale:.1f}x)")
        return True
    
    # Process
    if args.batch:
        print(f"\n📁 Batch processing: {input_path}")
        image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tiff', '.tif'}
        images = [f for f in input_path.iterdir() if f.suffix.lower() in image_extensions]
        
        if not images:
            print("No images found in input directory!")
            return 1
        
        print(f"Found {len(images)} images")
        
        success_count = 0
        for img_path in images:
            out_name = f"{img_path.stem}_upscaled{img_path.suffix}"
            out_path = output_path / out_name
            if process_single_image(img_path, out_path):
                success_count += 1
        
        print(f"\n✅ Processed {success_count}/{len(images)} images successfully")
    else:
        process_single_image(input_path, output_path)
    
    print("\n🎉 Done!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
