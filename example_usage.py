"""
Complete Example: BLIP Fine-tuning Pipeline
This script demonstrates the entire workflow from data preparation to inference.
"""

import os
from pathlib import Path


def example_1_prepare_flickr8k():
    """Example 1: Prepare Flickr8k dataset"""
    print("\n" + "="*80)
    print("Example 1: Prepare Flickr8k Dataset")
    print("="*80)
    
    print("""
    Step 1: Download Flickr8k from Kaggle
    URL: https://www.kaggle.com/datasets/adityajn105/flickr8k
    
    Step 2: Extract to ./flickr8k/
    Expected structure:
        flickr8k/
            Images/
                *.jpg
            captions.txt
    
    Step 3: Run preparation script:
    """)
    
    print("Command:")
    print("python prepare_dataset.py \\")
    print("    --dataset_type flickr8k \\")
    print("    --input_dir ./flickr8k \\")
    print("    --output_dir ./data \\")
    print("    --train_split 0.9")
    
    print("\nOutput:")
    print("data/")
    print("├── train/")
    print("│   ├── images/           (7,200 images)")
    print("│   └── captions.json")
    print("└── val/")
    print("    ├── images/           (800 images)")
    print("    └── captions.json")


def example_2_finetune_basic():
    """Example 2: Basic fine-tuning"""
    print("\n" + "="*80)
    print("Example 2: Basic Fine-tuning")
    print("="*80)
    
    print("""
    Run fine-tuning with recommended settings for RTX 3090:
    """)
    
    print("Command:")
    print("python finetune_blip.py \\")
    print("    --train_data_path ./data/train \\")
    print("    --val_data_path ./data/val \\")
    print("    --output_dir ./blip_finetuned \\")
    print("    --batch_size 16 \\")
    print("    --gradient_accumulation_steps 2 \\")
    print("    --num_epochs 5 \\")
    print("    --learning_rate 5e-5 \\")
    print("    --use_fp16")
    
    print("\nExpected output:")
    print("""
    🚀 Starting training
    Epochs: 5
    Batch size: 16 x 2 = 32
    
    Epoch 1/5
    100%|████████| 225/225 [03:45<00:00, loss=2.1234]
    Val Loss: 1.9876
    ⭐ New best model!
    
    Epoch 2/5
    100%|████████| 225/225 [03:42<00:00, loss=1.8765]
    Val Loss: 1.7654
    ⭐ New best model!
    
    ...
    
    ✅ Training complete!
    Best validation loss: 1.5432
    Models saved to: ./blip_finetuned
    """)


def example_3_test_model():
    """Example 3: Test the fine-tuned model"""
    print("\n" + "="*80)
    print("Example 3: Test Fine-tuned Model")
    print("="*80)
    
    print("""
    Test your fine-tuned model and compare with base model:
    """)
    
    print("Command:")
    print("python test_finetuned_model.py \\")
    print("    --mode compare \\")
    print("    --model_path ./blip_finetuned/best_model \\")
    print("    --base_model Salesforce/blip-image-captioning-base \\")
    print("    --image test.jpg \\")
    print("    --device cuda")
    
    print("\nExpected output:")
    print("""
    Comparing Models on: test.jpg
    
    🔵 Base Model:
       Caption: A man standing in a room with a computer
       Time: 2.145s
    
    🟢 Fine-tuned Model:
       Caption: A man wearing a blue jacket standing in a modern office with computers and monitors on the desk
       Time: 2.187s
    
    Summary:
    Base:       A man standing in a room with a computer
    Fine-tuned: A man wearing a blue jacket standing in a modern office with computers and monitors on the desk
    """)


def example_4_inference_python():
    """Example 4: Python inference code"""
    print("\n" + "="*80)
    print("Example 4: Python Inference Code")
    print("="*80)
    
    print("""
    Use the fine-tuned model in your Python code:
    """)
    
    print("Python code:")
    print('''
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import torch

# Load fine-tuned model
model = BlipForConditionalGeneration.from_pretrained("./blip_finetuned/best_model")
processor = BlipProcessor.from_pretrained("./blip_finetuned/best_model")

# Use GPU if available, otherwise CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
model.eval()

# Load and process image
image = Image.open("test.jpg")
inputs = processor(image, return_tensors="pt").to(device)

# Generate caption
with torch.no_grad():
    output = model.generate(
        **inputs,
        max_length=75,
        num_beams=4,
        early_stopping=True
    )

# Decode caption
caption = processor.decode(output[0], skip_special_tokens=True)
print(f"Caption: {caption}")
    ''')


def example_5_integrate_service():
    """Example 5: Integrate with existing service"""
    print("\n" + "="*80)
    print("Example 5: Integrate with Your Service")
    print("="*80)
    
    print("""
    Update your existing blip_caption_service.py to use fine-tuned model:
    """)
    
    print("Option 1: Environment variable (recommended)")
    print("Add to .env file:")
    print('LOCAL_VISION_MODEL=./blip_finetuned/best_model')
    
    print("\nOption 2: Hardcode in service")
    print("In app/services/blip_caption_service.py, line 48:")
    print('self.model_name = "./blip_finetuned/best_model"')
    
    print("\nThat's it! Your service will now use the fine-tuned model.")
    print("\nTest it:")
    print('''
from app.services.blip_caption_service import get_blip_caption_service
from PIL import Image

service = get_blip_caption_service()
image = Image.open('test.jpg')
caption = service.generate_caption(image)
print(f'Caption: {caption}')
    ''')


def example_6_deploy_to_laptop():
    """Example 6: Deploy to i5 laptop"""
    print("\n" + "="*80)
    print("Example 6: Deploy to i5 Laptop (CPU)")
    print("="*80)
    
    print("""
    Transfer and use model on your i5 laptop:
    """)
    
    print("Step 1: On RTX 3090 machine, zip the model")
    print("Windows Explorer: Right-click blip_finetuned/best_model → Send to → Compressed folder")
    print("Or command line: tar -czf best_model.tar.gz blip_finetuned/best_model")
    
    print("\nStep 2: Transfer to laptop (USB, cloud, etc.)")
    
    print("\nStep 3: On laptop, extract")
    print("Windows Explorer: Right-click best_model.zip → Extract All")
    print("Or command line: tar -xzf best_model.tar.gz")
    
    print("\nStep 4: Install CPU PyTorch on laptop")
    print("pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu")
    print("pip install transformers pillow")
    
    print("\nStep 5: Test on laptop")
    print('''
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

# Load model (CPU)
model = BlipForConditionalGeneration.from_pretrained("./best_model")
processor = BlipProcessor.from_pretrained("./best_model")

model = model.to("cpu")
model.eval()

# Test
image = Image.open("test.jpg")
inputs = processor(image, return_tensors="pt")

with torch.no_grad():
    output = model.generate(**inputs, max_length=75, num_beams=2)  # Use 2 beams for faster CPU

caption = processor.decode(output[0], skip_special_tokens=True)
print(f"Caption: {caption}")
    ''')
    
    print("\nExpected performance on i5 laptop:")
    print("- First load: 10-20 seconds")
    print("- Inference (num_beams=2): 2-3 seconds per image")
    print("- Inference (num_beams=4): 4-5 seconds per image")
    print("- Memory usage: 2-3GB RAM")


def example_7_custom_dataset():
    """Example 7: Use custom dataset"""
    print("\n" + "="*80)
    print("Example 7: Use Your Own Custom Dataset")
    print("="*80)
    
    print("""
    Prepare your own image-caption dataset:
    """)
    
    print("Format 1: CSV file")
    print("Create dataset.csv:")
    print("""
image,caption
img001.jpg,A person typing on a laptop
img002.jpg,A red car parked in front of a building
img003.jpg,A cat sitting on a window sill
...
    """)
    
    print("\nCommand:")
    print("python prepare_dataset.py \\")
    print("    --dataset_type csv \\")
    print("    --csv_file ./dataset.csv \\")
    print("    --images_dir ./my_images \\")
    print("    --output_dir ./data_custom")
    
    print("\n" + "-"*80)
    print("\nFormat 2: Folder with text files")
    print("Create structure:")
    print("""
my_dataset/
    img001.jpg
    img001.txt  (contains: "A person typing on a laptop")
    img002.jpg
    img002.txt  (contains: "A red car parked...")
    ...
    """)
    
    print("\nCommand:")
    print("python prepare_dataset.py \\")
    print("    --dataset_type folder \\")
    print("    --input_dir ./my_dataset \\")
    print("    --output_dir ./data_custom")


def example_8_optimize_cpu():
    """Example 8: Optimize for CPU inference"""
    print("\n" + "="*80)
    print("Example 8: Optimize CPU Inference Speed")
    print("="*80)
    
    print("""
    Test different configurations to find the best speed/quality tradeoff:
    """)
    
    print("Command:")
    print("python test_finetuned_model.py \\")
    print("    --mode speed \\")
    print("    --model_path ./blip_finetuned/best_model \\")
    print("    --image test.jpg \\")
    print("    --device cpu")
    
    print("\nExpected output:")
    print("""
    Testing different beam sizes:
    
    Beams=1: Avg: 1.234s  Min: 1.201s  Max: 1.267s
             Caption: A man standing in office
    
    Beams=2: Avg: 2.456s  Min: 2.412s  Max: 2.501s
             Caption: A man wearing jacket standing in modern office
    
    Beams=4: Avg: 4.789s  Min: 4.721s  Max: 4.856s
             Caption: A man wearing blue jacket standing in modern office with computers
    
    Beams=6: Avg: 7.123s  Min: 7.034s  Max: 7.212s
             Caption: A man wearing blue jacket standing in modern office with computers on desk
    
    Recommendations:
    ⚡ Fastest: num_beams=1 (1.234s)
    🎯 Best Quality: num_beams=6 (7.123s)
    ⚖️  Balanced: num_beams=2 or 4 (good quality/speed tradeoff)
    
    💡 For CPU inference on your i5 laptop:
       - Use num_beams=2 for faster inference (~2.5s)
       - Use num_beams=4 for better quality (~4.8s)
    """)
    
    print("\nRecommendation for your i5 laptop:")
    print("Use num_beams=2 for production (2-3 seconds per image)")


def main():
    """Run all examples"""
    print("\n" + "="*80)
    print("BLIP Fine-tuning: Complete Examples")
    print("="*80)
    print("\nThis guide shows you step-by-step how to fine-tune BLIP")
    print("for your RTX 3090 and deploy on your i5 laptop.")
    
    examples = [
        example_1_prepare_flickr8k,
        example_2_finetune_basic,
        example_3_test_model,
        example_4_inference_python,
        example_5_integrate_service,
        example_6_deploy_to_laptop,
        example_7_custom_dataset,
        example_8_optimize_cpu
    ]
    
    for example in examples:
        example()
    
    print("\n" + "="*80)
    print("Summary: Quick Commands")
    print("="*80)
    
    print("""
1. Prepare data:
   python prepare_dataset.py --dataset_type flickr8k --input_dir ./flickr8k --output_dir ./data

2. Fine-tune (RTX 3090):
   python finetune_blip.py --train_data_path ./data/train --val_data_path ./data/val --batch_size 16 --num_epochs 5

3. Test:
   python test_finetuned_model.py --mode compare --model_path ./blip_finetuned/best_model --image test.jpg

4. Deploy to laptop:
   - Zip ./blip_finetuned/best_model
   - Transfer to laptop
   - Install: pip install torch --index-url https://download.pytorch.org/whl/cpu
   - Use in code (see Example 4)

Total time: ~1-2 hours
    """)
    
    print("\n" + "="*80)
    print("Next Steps")
    print("="*80)
    print("""
1. Download Flickr8k from Kaggle: https://www.kaggle.com/datasets/adityajn105/flickr8k
2. Follow Example 1 to prepare data
3. Follow Example 2 to start training
4. Follow Example 6 to deploy to laptop
5. Read FINETUNING_README.md for detailed guide
    """)
    
    print("\n✅ Good luck with your fine-tuning!\n")


if __name__ == "__main__":
    main()
