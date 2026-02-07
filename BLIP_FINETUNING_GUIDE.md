# BLIP Model Fine-tuning Guide

Complete guide for fine-tuning Salesforce/blip-image-captioning-base on your RTX 3090 for deployment on CPU (i5 laptop with 20GB RAM).

## 🎯 System Requirements

### Training Machine (RTX 3090)
- **GPU**: RTX 3090 (24GB VRAM) ✅
- **CUDA**: 11.x or 12.x
- **PyTorch**: 2.0+ with CUDA support
- **RAM**: 32GB+ recommended
- **Storage**: 50GB+ free space

### Inference Machine (i5 Laptop)
- **CPU**: Intel i5 (any generation)
- **RAM**: 20GB ✅
- **Storage**: 5GB+ for model
- **OS**: Windows/Linux/Mac

---

## 📊 Recommended Kaggle Datasets

### 1. **Flickr8k** (Recommended for Beginners)
- **Size**: 8,000 images
- **Captions**: 5 per image (40,000 total)
- **Type**: General scenes, people, animals
- **Download**: https://www.kaggle.com/datasets/adityajn105/flickr8k
- **Best for**: Quick experimentation, domain-specific tuning
- **Training time**: ~30-60 minutes on RTX 3090

**Why this?** Perfect balance of size and quality. Good for testing if fine-tuning improves your specific use case.

### 2. **Flickr30k**
- **Size**: 31,783 images
- **Captions**: 5 per image (~158k total)
- **Type**: General scenes, activities
- **Download**: https://www.kaggle.com/datasets/hsankesara/flickr-image-dataset
- **Best for**: Better generalization than Flickr8k
- **Training time**: ~2-3 hours on RTX 3090

### 3. **MS COCO Captions 2017**
- **Size**: ~118,000 training images
- **Captions**: 5 per image (590k total)
- **Type**: Everyday scenes, objects, activities
- **Download**: https://www.kaggle.com/datasets/awsaf49/coco-2017-dataset
- **Best for**: Production-quality models, diverse scenarios
- **Training time**: ~12-15 hours on RTX 3090

**Why this?** Industry standard, extremely diverse, best generalization.

### 4. **Conceptual Captions 3M** (Advanced)
- **Size**: 3.3 million images
- **Captions**: 1 per image
- **Type**: Web images, very diverse
- **Download**: https://www.kaggle.com/datasets/google-research-datasets/conceptual-captions
- **Best for**: Maximum performance, large-scale training
- **Training time**: Several days on RTX 3090

### 5. **Custom Domain Datasets**

**For Drive/Document Images:**
- **TextOCR**: https://www.kaggle.com/datasets/robikscube/textocr-dataset
- **Document Images**: https://www.kaggle.com/datasets/urbikn/sroie-datasetv2

**For Specific Domains:**
- **Medical Images**: Various datasets on Kaggle
- **Product Images**: Shopping datasets
- **Street Scenes**: BDD100K, Cityscapes

---

## 🚀 Quick Start

### Step 1: Install Dependencies

```bash
# Install PyTorch with CUDA support (for RTX 3090)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install other dependencies
pip install transformers accelerate pillow tqdm numpy wandb
```

### Step 2: Download and Prepare Dataset

#### Option A: Flickr8k (Easiest Start)

```bash
# Download from Kaggle
kaggle datasets download -d adityajn105/flickr8k
unzip flickr8k.zip -d ./data
```

Then create the data structure:
```
data/
├── train/
│   ├── images/
│   │   ├── image1.jpg
│   │   └── ...
│   └── captions.json
└── val/
    ├── images/
    │   ├── image100.jpg
    │   └── ...
    └── captions.json
```

#### Option B: Use the Dataset Preparation Script

Create `prepare_flickr8k.py`:

```python
"""
Prepare Flickr8k dataset for BLIP fine-tuning
"""
import os
import json
import shutil
from pathlib import Path

def prepare_flickr8k(
    flickr_root: str = "./flickr8k",
    output_dir: str = "./data"
):
    """
    Convert Flickr8k to BLIP training format.
    
    Expected Flickr8k structure:
    flickr8k/
        Images/
            *.jpg
        captions.txt
    """
    
    # Paths
    images_dir = os.path.join(flickr_root, "Images")
    captions_file = os.path.join(flickr_root, "captions.txt")
    
    # Read captions
    print("📖 Reading captions...")
    captions_dict = {}
    with open(captions_file, 'r', encoding='utf-8') as f:
        next(f)  # Skip header
        for line in f:
            parts = line.strip().split(',', 1)
            if len(parts) == 2:
                image_name, caption = parts
                if image_name not in captions_dict:
                    captions_dict[image_name] = []
                captions_dict[image_name].append(caption)
    
    print(f"Found {len(captions_dict)} images with captions")
    
    # Split into train/val (90/10)
    all_images = list(captions_dict.keys())
    split_idx = int(len(all_images) * 0.9)
    train_images = all_images[:split_idx]
    val_images = all_images[split_idx:]
    
    print(f"Train: {len(train_images)}, Val: {len(val_images)}")
    
    # Create output structure
    for split, images in [('train', train_images), ('val', val_images)]:
        split_dir = os.path.join(output_dir, split)
        images_out_dir = os.path.join(split_dir, "images")
        os.makedirs(images_out_dir, exist_ok=True)
        
        # Copy images and prepare captions
        captions_out = {}
        print(f"\n📁 Processing {split} set...")
        for img_name in images:
            src = os.path.join(images_dir, img_name)
            dst = os.path.join(images_out_dir, img_name)
            
            if os.path.exists(src):
                shutil.copy2(src, dst)
                # Use first caption (or combine multiple)
                captions_out[img_name] = captions_dict[img_name][0]
        
        # Save captions JSON
        captions_json_path = os.path.join(split_dir, "captions.json")
        with open(captions_json_path, 'w', encoding='utf-8') as f:
            json.dump(captions_out, f, indent=2)
        
        print(f"✅ Saved {len(captions_out)} {split} examples")
    
    print("\n✅ Dataset preparation complete!")
    print(f"Data saved to: {output_dir}")

if __name__ == "__main__":
    prepare_flickr8k(
        flickr_root="./flickr8k",
        output_dir="./data"
    )
```

Run it:
```bash
python prepare_flickr8k.py
```

### Step 3: Start Fine-tuning

**Basic Training** (Flickr8k):
```bash
python finetune_blip.py \
    --train_data_path ./data/train \
    --val_data_path ./data/val \
    --output_dir ./blip_finetuned \
    --batch_size 16 \
    --num_epochs 5 \
    --learning_rate 5e-5
```

**Advanced Training** (MS COCO, larger dataset):
```bash
python finetune_blip.py \
    --train_data_path ./coco/train \
    --val_data_path ./coco/val \
    --output_dir ./blip_finetuned_coco \
    --batch_size 24 \
    --gradient_accumulation_steps 2 \
    --num_epochs 10 \
    --learning_rate 3e-5 \
    --use_wandb
```

**Memory-Efficient Training** (if VRAM issues):
```bash
python finetune_blip.py \
    --train_data_path ./data/train \
    --val_data_path ./data/val \
    --batch_size 8 \
    --gradient_accumulation_steps 4 \
    --use_fp16
```

### Step 4: Monitor Training

The script will show:
- Training loss per batch
- Validation loss per epoch
- Learning rate schedule
- GPU memory usage

Optional: Use Weights & Biases for advanced tracking:
```bash
pip install wandb
wandb login

python finetune_blip.py \
    --train_data_path ./data/train \
    --val_data_path ./data/val \
    --use_wandb \
    --wandb_project my-blip-finetune
```

---

## 📦 Using the Fine-tuned Model

### On RTX 3090 (Training Machine)

Test your fine-tuned model:

```python
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

# Load fine-tuned model
model = BlipForConditionalGeneration.from_pretrained("./blip_finetuned/best_model")
processor = BlipProcessor.from_pretrained("./blip_finetuned/best_model")

# Test on an image
image = Image.open("test_image.jpg")
inputs = processor(image, return_tensors="pt")

output = model.generate(**inputs, max_length=75, num_beams=4)
caption = processor.decode(output[0], skip_special_tokens=True)

print(f"Caption: {caption}")
```

### Transfer to i5 Laptop (CPU Inference)

**Step 1: Copy the fine-tuned model**
```bash
# On RTX 3090 machine, zip the model
cd blip_finetuned
tar -czf best_model.tar.gz best_model/

# Transfer to laptop (USB, cloud, network)
# Then on laptop:
tar -xzf best_model.tar.gz
```

**Step 2: Update your service to use fine-tuned model**

Modify `app/services/blip_caption_service.py`:

```python
# Change line 48 to point to your fine-tuned model:
self.model_name = os.getenv(
    "LOCAL_VISION_MODEL", 
    "./blip_finetuned/best_model"  # <-- Use local path
)
```

Or use environment variable:
```bash
# In .env file
LOCAL_VISION_MODEL=./blip_finetuned/best_model
```

**Step 3: Test on CPU**

```python
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

# Force CPU
device = "cpu"

# Load model
model = BlipForConditionalGeneration.from_pretrained(
    "./blip_finetuned/best_model"
)
processor = BlipProcessor.from_pretrained(
    "./blip_finetuned/best_model"
)

model = model.to(device)
model.eval()

# Test inference
image = Image.open("test.jpg")
inputs = processor(image, return_tensors="pt").to(device)

with torch.no_grad():
    output = model.generate(**inputs, max_length=75, num_beams=4)

caption = processor.decode(output[0], skip_special_tokens=True)
print(caption)
```

---

## ⚙️ Configuration Guide

### Training Hyperparameters

| Parameter | Recommended | Notes |
|-----------|-------------|-------|
| `batch_size` | 16-24 | Higher = faster, uses more VRAM |
| `gradient_accumulation_steps` | 2-4 | Effective batch size multiplier |
| `learning_rate` | 5e-5 to 3e-5 | Start with 5e-5 |
| `num_epochs` | 5-10 | 5 for small datasets, 10+ for large |
| `warmup_steps` | 500-1000 | 10% of total steps is good |
| `max_caption_length` | 75 | BLIP default, adjust if needed |
| `use_fp16` | True | Always use on RTX 3090 |

### Memory Usage (RTX 3090 24GB)

| Batch Size | Gradient Acc | Effective BS | VRAM Usage | Speed |
|------------|--------------|--------------|------------|-------|
| 32 | 1 | 32 | ~22GB | Fastest |
| 24 | 1 | 24 | ~18GB | Fast |
| 16 | 2 | 32 | ~12GB | Balanced ⭐ |
| 12 | 4 | 48 | ~9GB | Memory-safe |
| 8 | 4 | 32 | ~6GB | Most conservative |

### CPU Inference Performance (i5 Laptop)

Expected performance on i5 with 20GB RAM:
- **Loading time**: 10-30 seconds (first load)
- **Inference time**: 2-5 seconds per image
- **Memory usage**: 2-3GB RAM
- **Batch inference**: Possible, 3-5 images at once

To optimize CPU inference:
```python
# Use fewer beams for faster inference
output = model.generate(**inputs, max_length=75, num_beams=2)  # Faster

# Or use greedy decoding (fastest)
output = model.generate(**inputs, max_length=75, do_sample=False)
```

---

## 📈 Expected Results

### Before Fine-tuning (Base Model)
- Generic captions: "A man standing in a room"
- May miss specific details
- Less accurate for domain-specific images

### After Fine-tuning (5 epochs on Flickr8k)
- More detailed: "A man wearing a blue jacket standing in a modern office"
- Better object recognition
- Improved for your specific domain

### Quality Metrics to Track
- **Validation Loss**: Should decrease over epochs
- **Manual Review**: Test on 20-30 images from your domain
- **BLEU/CIDEr Scores**: If you have reference captions

---

## 🔧 Troubleshooting

### Out of Memory (OOM) on RTX 3090

```bash
# Reduce batch size
--batch_size 8 --gradient_accumulation_steps 4

# Or try BLIP-base instead of BLIP-large
--model_name Salesforce/blip-image-captioning-base
```

### Slow Inference on CPU

```python
# Use fewer beams
num_beams=2  # Instead of 4

# Reduce max length
max_length=50  # Instead of 75

# Use torch.compile (PyTorch 2.0+)
model = torch.compile(model, mode="reduce-overhead")
```

### Model Not Loading on Laptop

Check PyTorch installation:
```bash
# CPU-only PyTorch (smaller download)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### Poor Caption Quality After Fine-tuning

- **Too few epochs**: Train longer (10+ epochs)
- **Learning rate too high**: Try 3e-5 instead of 5e-5
- **Dataset too small**: Use larger dataset (Flickr30k or COCO)
- **Dataset mismatch**: Ensure training data matches your domain

---

## 📝 Dataset Format Reference

### JSON Format (Method 1)
```json
{
  "image1.jpg": "A person walking in the park",
  "image2.jpg": "A red car on the street",
  "image3.jpg": "A cat sitting on a chair"
}
```

### List Format (Method 2)
```json
[
  {
    "image_path": "images/image1.jpg",
    "caption": "A person walking in the park"
  },
  {
    "image_path": "images/image2.jpg",
    "caption": "A red car on the street"
  }
]
```

### Directory Structure
```
data/
├── train/
│   ├── images/
│   │   ├── img001.jpg
│   │   ├── img002.jpg
│   │   └── ...
│   └── captions.json
└── val/
    ├── images/
    │   ├── img101.jpg
    │   ├── img102.jpg
    │   └── ...
    └── captions.json
```

---

## 🎓 Best Practices

### 1. Start Small
- Begin with Flickr8k to validate your pipeline
- Iterate quickly, then scale to COCO

### 2. Domain Matching
- If captioning documents → use document datasets
- If captioning products → use shopping datasets
- Generic use case → use COCO

### 3. Data Quality > Quantity
- 5,000 high-quality captions > 50,000 poor captions
- Clean and descriptive captions are crucial

### 4. Monitor Overfitting
- If train loss ↓ but val loss ↑ → overfitting
- Reduce learning rate or add regularization

### 5. Save Checkpoints
- Save every epoch (disk is cheap)
- Best model = lowest validation loss

---

## 🚀 Advanced: Using the Fine-tuned Model in Production

Update your environment:

```bash
# .env file
LOCAL_VISION_MODEL=./models/blip_finetuned/best_model
MODEL_CACHE_DIR=./model_cache
```

Your existing `blip_caption_service.py` will automatically use the fine-tuned model!

Test it:
```bash
python -c "
from app.services.blip_caption_service import get_blip_caption_service
from PIL import Image

service = get_blip_caption_service()
image = Image.open('test.jpg')
caption = service.generate_caption(image)
print(f'Caption: {caption}')
"
```

---

## 📊 Summary

| Step | Action | Time |
|------|--------|------|
| 1 | Download Flickr8k | 5 min |
| 2 | Prepare data | 5 min |
| 3 | Train on RTX 3090 | 30-60 min |
| 4 | Transfer to laptop | 5 min |
| 5 | Test CPU inference | 2 min |

**Total**: ~1 hour for first fine-tuned model!

---

## 🔗 Useful Resources

- **BLIP Paper**: https://arxiv.org/abs/2201.12086
- **Hugging Face Docs**: https://huggingface.co/docs/transformers/model_doc/blip
- **Kaggle Datasets**: https://www.kaggle.com/datasets
- **PyTorch Tutorials**: https://pytorch.org/tutorials/

---

## ❓ FAQ

**Q: Can I fine-tune on multiple GPUs?**
A: Yes! Modify the script to use `torch.nn.DataParallel` or `DistributedDataParallel`.

**Q: How much does fine-tuning improve quality?**
A: Typically 10-30% improvement on domain-specific images, measured by BLEU/CIDEr scores.

**Q: Can I use BLIP-large instead of BLIP-base?**
A: Yes! Change `model_name` to `Salesforce/blip-image-captioning-large`. It's better quality but 2x slower on CPU.

**Q: Will the fine-tuned model work on my existing service?**
A: Yes! Just change the `LOCAL_VISION_MODEL` environment variable.

**Q: How do I know if my model is better?**
A: Test on 20-30 images and compare captions side-by-side with the base model.

---

**Ready to start?** Run the quick start commands above! 🚀
