"""
Quick Test Script for Fine-tuned BLIP Model

Simple script to quickly test your fine-tuned model vs base model.
"""

import sys
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import time

# Fix Windows console encoding
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')


def test_models(image_path: str):
    """Quick test of both models"""
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}\n")
    
    # Load image
    print(f"Loading image: {image_path}")
    image = Image.open(image_path).convert('RGB')
    print(f"Image size: {image.size}\n")
    
    # Test Base Model
    print("="*60)
    print("BASE MODEL (Salesforce/blip-image-captioning-base)")
    print("="*60)
    
    print("Loading base model...")
    base_processor = BlipProcessor.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )
    base_model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    ).to(device)
    base_model.eval()
    
    inputs = base_processor(image, return_tensors="pt").to(device)
    
    print("Generating caption...")
    start = time.time()
    with torch.no_grad():
        output = base_model.generate(**inputs, max_length=75, num_beams=4)
    base_time = time.time() - start
    
    base_caption = base_processor.decode(output[0], skip_special_tokens=True)
    print(f"\nCaption: {base_caption}")
    print(f"Time: {base_time:.3f}s")
    
    # Clean up
    del base_model, base_processor
    torch.cuda.empty_cache() if device == "cuda" else None
    
    # Test Fine-tuned Model
    print("\n" + "="*60)
    print("FINE-TUNED MODEL (./blip_finetuned/best_model)")
    print("="*60)
    
    print("Loading fine-tuned model...")
    ft_processor = BlipProcessor.from_pretrained(
        "./blip_finetuned/best_model",
        local_files_only=True
    )
    ft_model = BlipForConditionalGeneration.from_pretrained(
        "./blip_finetuned/best_model",
        local_files_only=True
    ).to(device)
    ft_model.eval()
    
    inputs = ft_processor(image, return_tensors="pt").to(device)
    
    print("Generating caption...")
    start = time.time()
    with torch.no_grad():
        output = ft_model.generate(**inputs, max_length=75, num_beams=4)
    ft_time = time.time() - start
    
    ft_caption = ft_processor.decode(output[0], skip_special_tokens=True)
    print(f"\nCaption: {ft_caption}")
    print(f"Time: {ft_time:.3f}s")
    
    # Summary
    print("\n" + "="*60)
    print("COMPARISON")
    print("="*60)
    print(f"Base:       {base_caption}")
    print(f"Fine-tuned: {ft_caption}")
    print(f"\nTime difference: {ft_time - base_time:+.3f}s")
    
    if base_caption.lower() == ft_caption.lower():
        print("Result: Captions are identical")
    elif len(ft_caption) > len(base_caption):
        print("Result: Fine-tuned caption is more detailed ✓")
    else:
        print("Result: Captions differ")
    
    print("="*60)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python quick_test.py <path_to_image>")
        print("\nExample:")
        print("  python quick_test.py test_image.jpg")
        print("  python quick_test.py ../data/val/images/sample.jpg")
        sys.exit(1)
    
    test_models(sys.argv[1])
