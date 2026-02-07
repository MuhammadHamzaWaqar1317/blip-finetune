"""
Test Fine-tuned BLIP Model

This script tests your fine-tuned BLIP model on sample images
and compares it with the base model.
"""

import os
import argparse
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from pathlib import Path
import time


def load_model(model_path: str, device: str = "cpu"):
    """Load BLIP model and processor"""
    print(f"📥 Loading model from: {model_path}")
    print(f"   Device: {device}")
    
    processor = BlipProcessor.from_pretrained(model_path)
    model = BlipForConditionalGeneration.from_pretrained(model_path)
    model = model.to(device)
    model.eval()
    
    print(f"✅ Model loaded successfully")
    return model, processor


def generate_caption(
    image_path: str,
    model: BlipForConditionalGeneration,
    processor: BlipProcessor,
    device: str = "cpu",
    max_length: int = 75,
    num_beams: int = 4
) -> tuple:
    """Generate caption for an image and measure inference time"""
    
    # Load image
    image = Image.open(image_path).convert('RGB')
    
    # Preprocess
    inputs = processor(image, return_tensors="pt").to(device)
    
    # Generate caption
    start_time = time.time()
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=True
        )
    inference_time = time.time() - start_time
    
    # Decode
    caption = processor.decode(output[0], skip_special_tokens=True)
    
    return caption, inference_time


def compare_models(
    image_path: str,
    base_model_path: str,
    finetuned_model_path: str,
    device: str = "cpu"
):
    """Compare base model vs fine-tuned model"""
    
    print(f"\n{'='*80}")
    print(f"Comparing Models on: {os.path.basename(image_path)}")
    print(f"{'='*80}\n")
    
    # Load base model
    print("🔵 Base Model:")
    base_model, base_processor = load_model(base_model_path, device)
    base_caption, base_time = generate_caption(
        image_path, base_model, base_processor, device
    )
    print(f"   Caption: {base_caption}")
    print(f"   Time: {base_time:.3f}s")
    
    # Free memory
    del base_model, base_processor
    torch.cuda.empty_cache() if device == "cuda" else None
    
    # Load fine-tuned model
    print(f"\n🟢 Fine-tuned Model:")
    ft_model, ft_processor = load_model(finetuned_model_path, device)
    ft_caption, ft_time = generate_caption(
        image_path, ft_model, ft_processor, device
    )
    print(f"   Caption: {ft_caption}")
    print(f"   Time: {ft_time:.3f}s")
    
    # Summary
    print(f"\n{'='*80}")
    print(f"Summary:")
    print(f"{'='*80}")
    print(f"Base:       {base_caption}")
    print(f"Fine-tuned: {ft_caption}")
    print(f"Time difference: {ft_time - base_time:+.3f}s")
    print(f"{'='*80}\n")


def test_model_batch(
    model_path: str,
    test_images_dir: str,
    device: str = "cpu",
    max_images: int = 10
):
    """Test model on multiple images"""
    
    print(f"\n{'='*80}")
    print(f"Testing Model: {model_path}")
    print(f"Test Images: {test_images_dir}")
    print(f"{'='*80}\n")
    
    # Load model
    model, processor = load_model(model_path, device)
    
    # Find images
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.gif'}
    image_files = []
    
    for file in os.listdir(test_images_dir):
        if Path(file).suffix.lower() in image_extensions:
            image_files.append(os.path.join(test_images_dir, file))
            if len(image_files) >= max_images:
                break
    
    if not image_files:
        print("❌ No images found in test directory")
        return
    
    print(f"Found {len(image_files)} test images\n")
    
    # Test each image
    total_time = 0
    results = []
    
    for i, image_path in enumerate(image_files, 1):
        print(f"[{i}/{len(image_files)}] {os.path.basename(image_path)}")
        
        caption, inference_time = generate_caption(
            image_path, model, processor, device
        )
        
        total_time += inference_time
        results.append({
            'image': os.path.basename(image_path),
            'caption': caption,
            'time': inference_time
        })
        
        print(f"   Caption: {caption}")
        print(f"   Time: {inference_time:.3f}s\n")
    
    # Statistics
    avg_time = total_time / len(results)
    print(f"{'='*80}")
    print(f"Statistics:")
    print(f"{'='*80}")
    print(f"Total images: {len(results)}")
    print(f"Total time: {total_time:.3f}s")
    print(f"Average time per image: {avg_time:.3f}s")
    print(f"Throughput: {1/avg_time:.2f} images/second")
    print(f"{'='*80}\n")
    
    # Save results
    output_file = "test_results.txt"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"Model: {model_path}\n")
        f.write(f"Device: {device}\n")
        f.write(f"{'='*80}\n\n")
        
        for result in results:
            f.write(f"Image: {result['image']}\n")
            f.write(f"Caption: {result['caption']}\n")
            f.write(f"Time: {result['time']:.3f}s\n\n")
        
        f.write(f"{'='*80}\n")
        f.write(f"Average inference time: {avg_time:.3f}s\n")
        f.write(f"Throughput: {1/avg_time:.2f} images/second\n")
    
    print(f"✅ Results saved to: {output_file}")


def test_inference_speed(
    model_path: str,
    test_image: str,
    device: str = "cpu",
    num_runs: int = 10,
    num_beams_list: list = [1, 2, 4, 6]
):
    """Test inference speed with different beam sizes"""
    
    print(f"\n{'='*80}")
    print(f"Inference Speed Test")
    print(f"{'='*80}\n")
    print(f"Model: {model_path}")
    print(f"Device: {device}")
    print(f"Runs per configuration: {num_runs}\n")
    
    # Load model
    model, processor = load_model(model_path, device)
    
    # Load test image
    image = Image.open(test_image).convert('RGB')
    inputs = processor(image, return_tensors="pt").to(device)
    
    # Warm up
    print("🔥 Warming up...")
    for _ in range(3):
        with torch.no_grad():
            model.generate(**inputs, max_length=75, num_beams=4)
    
    print("\n📊 Testing different beam sizes:\n")
    
    results = []
    
    for num_beams in num_beams_list:
        times = []
        
        for _ in range(num_runs):
            start_time = time.time()
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_length=75,
                    num_beams=num_beams,
                    early_stopping=True
                )
            times.append(time.time() - start_time)
        
        avg_time = sum(times) / len(times)
        min_time = min(times)
        max_time = max(times)
        
        # Get caption
        caption = processor.decode(output[0], skip_special_tokens=True)
        
        results.append({
            'num_beams': num_beams,
            'avg_time': avg_time,
            'min_time': min_time,
            'max_time': max_time,
            'caption': caption
        })
        
        print(f"Beams={num_beams}:")
        print(f"   Avg: {avg_time:.3f}s  Min: {min_time:.3f}s  Max: {max_time:.3f}s")
        print(f"   Caption: {caption}")
        print()
    
    # Recommendations
    print(f"{'='*80}")
    print(f"Recommendations:")
    print(f"{'='*80}")
    
    fastest = min(results, key=lambda x: x['avg_time'])
    best_quality = max(results, key=lambda x: x['num_beams'])
    
    print(f"⚡ Fastest: num_beams={fastest['num_beams']} ({fastest['avg_time']:.3f}s)")
    print(f"🎯 Best Quality: num_beams={best_quality['num_beams']} ({best_quality['avg_time']:.3f}s)")
    print(f"⚖️  Balanced: num_beams=4 (good quality/speed tradeoff)")
    
    if device == "cpu":
        print(f"\n💡 For CPU inference on your i5 laptop:")
        print(f"   - Use num_beams=2 for faster inference (~{results[1]['avg_time']:.2f}s)")
        print(f"   - Use num_beams=4 for better quality (~{results[2]['avg_time']:.2f}s)")
    
    print(f"{'='*80}\n")


def main():
    parser = argparse.ArgumentParser(description="Test fine-tuned BLIP model")
    
    parser.add_argument(
        "--mode",
        type=str,
        default="single",
        choices=['single', 'compare', 'batch', 'speed'],
        help="Test mode"
    )
    
    parser.add_argument(
        "--model_path",
        type=str,
        default="./blip_finetuned/best_model",
        help="Path to fine-tuned model"
    )
    
    parser.add_argument(
        "--base_model",
        type=str,
        default="Salesforce/blip-image-captioning-base",
        help="Base model for comparison"
    )
    
    parser.add_argument(
        "--image",
        type=str,
        help="Path to test image (for single/compare/speed modes)"
    )
    
    parser.add_argument(
        "--images_dir",
        type=str,
        help="Directory with test images (for batch mode)"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=['cpu', 'cuda'],
        help="Device to use (cpu or cuda)"
    )
    
    parser.add_argument(
        "--max_images",
        type=int,
        default=10,
        help="Maximum images to test in batch mode"
    )
    
    args = parser.parse_args()
    
    # Auto-detect CUDA
    if args.device == "cuda" and not torch.cuda.is_available():
        print("⚠️  CUDA not available, falling back to CPU")
        args.device = "cpu"
    
    # Run tests based on mode
    if args.mode == "single":
        if not args.image:
            print("❌ Error: --image required for single mode")
            return
        
        model, processor = load_model(args.model_path, args.device)
        caption, inference_time = generate_caption(
            args.image, model, processor, args.device
        )
        
        print(f"\n{'='*80}")
        print(f"Image: {args.image}")
        print(f"Caption: {caption}")
        print(f"Inference time: {inference_time:.3f}s")
        print(f"{'='*80}\n")
    
    elif args.mode == "compare":
        if not args.image:
            print("❌ Error: --image required for compare mode")
            return
        
        compare_models(
            args.image,
            args.base_model,
            args.model_path,
            args.device
        )
    
    elif args.mode == "batch":
        if not args.images_dir:
            print("❌ Error: --images_dir required for batch mode")
            return
        
        test_model_batch(
            args.model_path,
            args.images_dir,
            args.device,
            args.max_images
        )
    
    elif args.mode == "speed":
        if not args.image:
            print("❌ Error: --image required for speed mode")
            return
        
        test_inference_speed(
            args.model_path,
            args.image,
            args.device
        )


if __name__ == "__main__":
    main()
