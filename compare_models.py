"""
Compare Base BLIP vs Fine-tuned BLIP Model

This script compares the base BLIP model with your fine-tuned version
to evaluate the improvement from fine-tuning.

Usage:
    python compare_models.py --image path/to/image.jpg
    python compare_models.py --images_dir path/to/images --num_samples 10
"""

import os
import sys
import argparse
import time
from pathlib import Path
from typing import List, Tuple
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
from tqdm import tqdm

# Fix Windows console encoding
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')


class ModelComparator:
    """Compare base and fine-tuned BLIP models"""
    
    def __init__(
        self,
        base_model_path: str = "Salesforce/blip-image-captioning-base",
        finetuned_model_path: str = "./blip_finetuned/best_model",
        device: str = "auto"
    ):
        self.base_model_path = base_model_path
        self.finetuned_model_path = finetuned_model_path
        
        # Auto-detect device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        print(f"🖥️  Using device: {self.device}")
        
        # Load models
        self.base_model = None
        self.base_processor = None
        self.finetuned_model = None
        self.finetuned_processor = None
    
    def load_base_model(self):
        """Load the base BLIP model"""
        if self.base_model is not None:
            return
        
        print(f"\n📥 Loading base model: {self.base_model_path}")
        try:
            self.base_processor = BlipProcessor.from_pretrained(
                self.base_model_path,
                local_files_only=False
            )
            self.base_model = BlipForConditionalGeneration.from_pretrained(
                self.base_model_path,
                local_files_only=False
            )
            self.base_model = self.base_model.to(self.device)
            self.base_model.eval()
            print("✅ Base model loaded")
        except Exception as e:
            print(f"❌ Error loading base model: {e}")
            raise
    
    def load_finetuned_model(self):
        """Load the fine-tuned BLIP model"""
        if self.finetuned_model is not None:
            return
        
        print(f"\n📥 Loading fine-tuned model: {self.finetuned_model_path}")
        
        if not os.path.exists(self.finetuned_model_path):
            print(f"❌ Fine-tuned model not found at: {self.finetuned_model_path}")
            print("   Please check the path or ensure training completed successfully.")
            raise FileNotFoundError(f"Model not found: {self.finetuned_model_path}")
        
        try:
            self.finetuned_processor = BlipProcessor.from_pretrained(
                self.finetuned_model_path,
                local_files_only=True
            )
            self.finetuned_model = BlipForConditionalGeneration.from_pretrained(
                self.finetuned_model_path,
                local_files_only=True
            )
            self.finetuned_model = self.finetuned_model.to(self.device)
            self.finetuned_model.eval()
            print("✅ Fine-tuned model loaded")
        except Exception as e:
            print(f"❌ Error loading fine-tuned model: {e}")
            raise
    
    def generate_caption(
        self,
        image: Image.Image,
        model,
        processor,
        max_length: int = 75,
        num_beams: int = 4
    ) -> Tuple[str, float]:
        """Generate caption and measure inference time"""
        
        # Preprocess image
        inputs = processor(image, return_tensors="pt").to(self.device)
        
        # Generate caption with timing
        start_time = time.time()
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_length=max_length,
                num_beams=num_beams,
                early_stopping=True
            )
        inference_time = time.time() - start_time
        
        # Decode caption
        caption = processor.decode(output[0], skip_special_tokens=True)
        
        return caption.strip(), inference_time
    
    def compare_single_image(
        self,
        image_path: str,
        max_length: int = 75,
        num_beams: int = 4,
        show_image_info: bool = True
    ):
        """Compare both models on a single image"""
        
        # Load models if not loaded
        self.load_base_model()
        self.load_finetuned_model()
        
        # Load image
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"❌ Error loading image: {e}")
            return
        
        if show_image_info:
            print(f"\n{'='*80}")
            print(f"Image: {os.path.basename(image_path)}")
            print(f"Size: {image.size}")
            print(f"{'='*80}")
        
        # Generate captions
        print("\n🔵 Base Model:")
        base_caption, base_time = self.generate_caption(
            image, self.base_model, self.base_processor,
            max_length, num_beams
        )
        print(f"   Caption: {base_caption}")
        print(f"   Time: {base_time:.3f}s")
        
        print("\n🟢 Fine-tuned Model:")
        ft_caption, ft_time = self.generate_caption(
            image, self.finetuned_model, self.finetuned_processor,
            max_length, num_beams
        )
        print(f"   Caption: {ft_caption}")
        print(f"   Time: {ft_time:.3f}s")
        
        # Comparison
        print(f"\n{'='*80}")
        print("📊 Comparison:")
        print(f"{'='*80}")
        print(f"Base:       {base_caption}")
        print(f"Fine-tuned: {ft_caption}")
        print(f"Time diff:  {ft_time - base_time:+.3f}s")
        
        # Simple difference analysis
        if base_caption.lower() == ft_caption.lower():
            print("⚠️  Captions are identical")
        elif len(ft_caption) > len(base_caption):
            print("ℹ️  Fine-tuned caption is more detailed")
        else:
            print("ℹ️  Captions differ")
        
        print(f"{'='*80}\n")
        
        return {
            'image': os.path.basename(image_path),
            'base_caption': base_caption,
            'finetuned_caption': ft_caption,
            'base_time': base_time,
            'finetuned_time': ft_time
        }
    
    def compare_multiple_images(
        self,
        images_dir: str,
        num_samples: int = 10,
        max_length: int = 75,
        num_beams: int = 4
    ):
        """Compare both models on multiple images"""
        
        # Find images
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.gif'}
        image_files = []
        
        for file in os.listdir(images_dir):
            if Path(file).suffix.lower() in image_extensions:
                image_files.append(os.path.join(images_dir, file))
                if len(image_files) >= num_samples:
                    break
        
        if not image_files:
            print(f"❌ No images found in {images_dir}")
            return
        
        print(f"\n{'='*80}")
        print(f"Comparing models on {len(image_files)} images")
        print(f"{'='*80}\n")
        
        # Load models
        self.load_base_model()
        self.load_finetuned_model()
        
        results = []
        
        for i, image_path in enumerate(tqdm(image_files, desc="Processing images"), 1):
            try:
                result = self.compare_single_image(
                    image_path,
                    max_length,
                    num_beams,
                    show_image_info=False
                )
                results.append(result)
                
                # Show progress
                print(f"\n[{i}/{len(image_files)}] {os.path.basename(image_path)}")
                print(f"  Base:       {result['base_caption']}")
                print(f"  Fine-tuned: {result['finetuned_caption']}")
                
            except Exception as e:
                print(f"⚠️  Error processing {image_path}: {e}")
                continue
        
        # Summary statistics
        self.print_summary(results)
        
        # Save results
        self.save_results(results)
        
        return results
    
    def print_summary(self, results: List[dict]):
        """Print summary statistics"""
        
        if not results:
            return
        
        print(f"\n{'='*80}")
        print("📊 Summary Statistics")
        print(f"{'='*80}")
        
        # Timing stats
        avg_base_time = sum(r['base_time'] for r in results) / len(results)
        avg_ft_time = sum(r['finetuned_time'] for r in results) / len(results)
        
        print(f"\n⏱️  Average Inference Time:")
        print(f"   Base model:       {avg_base_time:.3f}s")
        print(f"   Fine-tuned model: {avg_ft_time:.3f}s")
        print(f"   Difference:       {avg_ft_time - avg_base_time:+.3f}s")
        
        # Caption length stats
        avg_base_len = sum(len(r['base_caption'].split()) for r in results) / len(results)
        avg_ft_len = sum(len(r['finetuned_caption'].split()) for r in results) / len(results)
        
        print(f"\n📏 Average Caption Length (words):")
        print(f"   Base model:       {avg_base_len:.1f}")
        print(f"   Fine-tuned model: {avg_ft_len:.1f}")
        print(f"   Difference:       {avg_ft_len - avg_base_len:+.1f}")
        
        # Count identical captions
        identical_count = sum(
            1 for r in results 
            if r['base_caption'].lower() == r['finetuned_caption'].lower()
        )
        
        print(f"\n🔄 Caption Differences:")
        print(f"   Identical:  {identical_count}/{len(results)} ({identical_count/len(results)*100:.1f}%)")
        print(f"   Different:  {len(results)-identical_count}/{len(results)} ({(len(results)-identical_count)/len(results)*100:.1f}%)")
        
        print(f"{'='*80}\n")
    
    def save_results(self, results: List[dict], output_file: str = "comparison_results.txt"):
        """Save comparison results to file"""
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("BLIP Model Comparison Results\n")
            f.write("="*80 + "\n\n")
            
            for i, result in enumerate(results, 1):
                f.write(f"[{i}] {result['image']}\n")
                f.write(f"Base:       {result['base_caption']}\n")
                f.write(f"Fine-tuned: {result['finetuned_caption']}\n")
                f.write(f"Time (base/ft): {result['base_time']:.3f}s / {result['finetuned_time']:.3f}s\n")
                f.write("\n")
        
        print(f"✅ Results saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Compare base and fine-tuned BLIP models"
    )
    
    # Model paths
    parser.add_argument(
        "--base_model",
        type=str,
        default="Salesforce/blip-image-captioning-base",
        help="Base model name or path"
    )
    parser.add_argument(
        "--finetuned_model",
        type=str,
        default="./blip_finetuned/best_model",
        help="Path to fine-tuned model"
    )
    
    # Input options (mutually exclusive)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--image",
        type=str,
        help="Path to a single image"
    )
    group.add_argument(
        "--images_dir",
        type=str,
        help="Directory containing test images"
    )
    
    # Test parameters
    parser.add_argument(
        "--num_samples",
        type=int,
        default=10,
        help="Number of images to test (for --images_dir)"
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=75,
        help="Maximum caption length"
    )
    parser.add_argument(
        "--num_beams",
        type=int,
        default=4,
        help="Number of beams for generation"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device to use"
    )
    
    args = parser.parse_args()
    
    # Create comparator
    comparator = ModelComparator(
        base_model_path=args.base_model,
        finetuned_model_path=args.finetuned_model,
        device=args.device
    )
    
    # Run comparison
    if args.image:
        # Single image comparison
        comparator.compare_single_image(
            args.image,
            max_length=args.max_length,
            num_beams=args.num_beams
        )
    else:
        # Multiple images comparison
        comparator.compare_multiple_images(
            args.images_dir,
            num_samples=args.num_samples,
            max_length=args.max_length,
            num_beams=args.num_beams
        )


if __name__ == "__main__":
    main()
