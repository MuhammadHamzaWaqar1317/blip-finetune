# 🎯 BLIP Model Fine-tuning for Your System

Complete setup for fine-tuning Salesforce/blip-image-captioning-base on **RTX 3090** and deploying on **i5 laptop (20GB RAM, CPU only)**.

---

## 📋 Table of Contents

1. [Quick Start](#quick-start)
2. [System Setup](#system-setup)
3. [Dataset Recommendations](#dataset-recommendations)
4. [Fine-tuning Process](#fine-tuning-process)
5. [Testing](#testing)
6. [Deployment to Laptop](#deployment-to-laptop)
7. [Troubleshooting](#troubleshooting)

---

## 🚀 Quick Start

### On RTX 3090 Machine (Windows)

```bash
# 1. Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install transformers accelerate pillow tqdm wandb

# 2. Download Flickr8k from Kaggle
# https://www.kaggle.com/datasets/adityajn105/flickr8k
# Extract to ./flickr8k/

# 3. Prepare data
python prepare_dataset.py --dataset_type flickr8k --input_dir ./flickr8k --output_dir ./data

# 4. Start training
python finetune_blip.py --train_data_path ./data/train --val_data_path ./data/val --output_dir ./blip_finetuned --batch_size 16 --num_epochs 5

# 5. Test the model
python test_finetuned_model.py --mode compare --model_path ./blip_finetuned/best_model --image test.jpg
```

**Total time**: ~1-2 hours (30min download + 60min training + testing)

---

## 💻 System Setup

### Training Machine (RTX 3090)

**Your Current System:**
- ✅ RTX 3090 (24GB VRAM)
- ✅ CUDA capable
- ⚠️ You mentioned TensorFlow 2.10, but BLIP requires **PyTorch** (not TensorFlow)

**Required Software:**

```bash
# Check CUDA version
nvidia-smi

# Install PyTorch with CUDA 11.8 (adjust based on your CUDA version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Or for CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install fine-tuning requirements
pip install -r requirements_finetuning.txt
```

**Verify Installation:**

```python
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
```

Expected output:
```
PyTorch version: 2.x.x
CUDA available: True
GPU: NVIDIA GeForce RTX 3090
VRAM: 24.0 GB
```

### Inference Machine (i5 Laptop)

**Your Laptop:**
- ✅ Intel i5 CPU
- ✅ 20GB RAM
- ❌ No GPU (CPU inference only)

**Required Software:**

```bash
# Install CPU-only PyTorch (smaller download, no CUDA)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install inference requirements
pip install -r requirements_inference_cpu.txt
```

---

## 📊 Dataset Recommendations (Kaggle)

### 1. 🥇 Flickr8k (RECOMMENDED FOR FIRST TIME)

**Best for**: Quick experimentation and validation

| Metric | Value |
|--------|-------|
| **Images** | 8,000 |
| **Captions** | 40,000 (5 per image) |
| **Size** | ~1GB |
| **Training Time** | 30-60 min on RTX 3090 |
| **Quality** | Good for general scenes |

**Download**: https://www.kaggle.com/datasets/adityajn105/flickr8k

**Why this?**
- Perfect size for testing your pipeline
- Fast iteration
- Good quality captions
- Will show if fine-tuning helps your use case

### 2. 🥈 Flickr30k

**Best for**: Better generalization

| Metric | Value |
|--------|-------|
| **Images** | 31,783 |
| **Captions** | 158,915 (5 per image) |
| **Size** | ~4GB |
| **Training Time** | 2-3 hours on RTX 3090 |
| **Quality** | Better than Flickr8k |

**Download**: https://www.kaggle.com/datasets/hsankesara/flickr-image-dataset

### 3. 🥇 MS COCO 2017 (BEST QUALITY)

**Best for**: Production-quality models

| Metric | Value |
|--------|-------|
| **Images** | 118,287 training |
| **Captions** | 591,435 (5 per image) |
| **Size** | ~25GB |
| **Training Time** | 12-15 hours on RTX 3090 |
| **Quality** | Industry standard |

**Download**: https://www.kaggle.com/datasets/awsaf49/coco-2017-dataset

**Why this?**
- Used in research papers
- Extremely diverse (91 object categories)
- Best generalization
- Highest quality

### 4. 🎓 Conceptual Captions 3M (ADVANCED)

**Best for**: Maximum performance

| Metric | Value |
|--------|-------|
| **Images** | 3.3 million |
| **Captions** | 3.3 million |
| **Size** | ~100GB+ |
| **Training Time** | Several days |
| **Quality** | Very diverse, web images |

**Download**: https://www.kaggle.com/datasets/google-research-datasets/conceptual-captions

### 5. 🎯 Domain-Specific Datasets

**For Drive/Document Images:**
- **TextOCR**: https://www.kaggle.com/datasets/robikscube/textocr-dataset
- **RVL-CDIP**: https://www.kaggle.com/datasets/urbikn/sroie-datasetv2

**For Other Domains:**
- Medical: Various radiology datasets
- Products: Shopping image datasets  
- Streets: BDD100K, Cityscapes
- Food: Food-101

### 📝 My Recommendation

**Start with Flickr8k**, then:
1. If results are good → use in production
2. If you need better quality → move to MS COCO
3. If domain-specific (documents, etc.) → use domain dataset

---

## 🔧 Fine-tuning Process

### Step 1: Prepare Dataset

**For Flickr8k:**

```bash
# Download from Kaggle and extract
# Expected structure:
# flickr8k/
#     Images/
#         *.jpg
#     captions.txt

# Prepare for training
python prepare_dataset.py \
    --dataset_type flickr8k \
    --input_dir ./flickr8k \
    --output_dir ./data \
    --train_split 0.9
```

**For MS COCO:**

```bash
# Download COCO 2017 train + val + annotations
# Expected structure:
# coco/
#     train2017/
#     val2017/
#     annotations/
#         captions_train2017.json
#         captions_val2017.json

python prepare_dataset.py \
    --dataset_type coco \
    --input_dir ./coco \
    --output_dir ./data_coco
```

**For Custom Dataset (CSV):**

```bash
# Your format:
# dataset.csv:
#   image,caption
#   img1.jpg,A beautiful sunset
#   img2.jpg,A cat on a chair

python prepare_dataset.py \
    --dataset_type csv \
    --csv_file ./dataset.csv \
    --images_dir ./my_images \
    --output_dir ./data_custom
```

### Step 2: Configure Training

Edit training parameters based on your needs:

**Conservative (Safe, Slower):**
```bash
python finetune_blip.py \
    --train_data_path ./data/train \
    --val_data_path ./data/val \
    --output_dir ./blip_finetuned \
    --batch_size 8 \
    --gradient_accumulation_steps 4 \
    --num_epochs 5 \
    --learning_rate 5e-5 \
    --use_fp16
```

**Balanced (Recommended):**
```bash
python finetune_blip.py \
    --train_data_path ./data/train \
    --val_data_path ./data/val \
    --output_dir ./blip_finetuned \
    --batch_size 16 \
    --gradient_accumulation_steps 2 \
    --num_epochs 5 \
    --learning_rate 5e-5 \
    --use_fp16
```

**Aggressive (Fastest, Max VRAM):**
```bash
python finetune_blip.py \
    --train_data_path ./data/train \
    --val_data_path ./data/val \
    --output_dir ./blip_finetuned \
    --batch_size 24 \
    --gradient_accumulation_steps 1 \
    --num_epochs 5 \
    --learning_rate 3e-5 \
    --use_fp16
```

**With Experiment Tracking (Weights & Biases):**
```bash
# First time: wandb login

python finetune_blip.py \
    --train_data_path ./data/train \
    --val_data_path ./data/val \
    --output_dir ./blip_finetuned \
    --batch_size 16 \
    --num_epochs 5 \
    --use_wandb \
    --wandb_project my-blip-project
```

### Step 3: Monitor Training

The script will display:
```
🚀 Starting training
Epochs: 5
Batch size: 16 x 2 = 32
Total steps: 1250

Epoch 1/5
100%|████████| 250/250 [03:45<00:00, loss=2.1234, lr=4.5e-05]
Val Loss: 1.9876
⭐ New best model!

Epoch 2/5
...
```

**What to watch:**
- ✅ Training loss should decrease steadily
- ✅ Validation loss should decrease (may plateau)
- ⚠️ If val loss increases → overfitting (stop early)

### Step 4: Training Complete

Output:
```
✅ Training complete!
Best validation loss: 1.5432
Models saved to: ./blip_finetuned

Checkpoints:
├── best_model/          ← Use this for production
├── final_model/         ← Last epoch
└── checkpoint_epoch_3/  ← Intermediate checkpoint
```

---

## 🧪 Testing

### Test Single Image

```bash
python test_finetuned_model.py \
    --mode single \
    --model_path ./blip_finetuned/best_model \
    --image test.jpg \
    --device cuda
```

### Compare Base vs Fine-tuned

```bash
python test_finetuned_model.py \
    --mode compare \
    --model_path ./blip_finetuned/best_model \
    --base_model Salesforce/blip-image-captioning-base \
    --image test.jpg \
    --device cuda
```

Output:
```
Comparing Models on: test.jpg

🔵 Base Model:
   Caption: A man standing in a room
   Time: 2.145s

🟢 Fine-tuned Model:
   Caption: A man wearing a blue jacket standing in a modern office with computers
   Time: 2.187s

Summary:
Base:       A man standing in a room
Fine-tuned: A man wearing a blue jacket standing in a modern office with computers
```

### Test Multiple Images

```bash
python test_finetuned_model.py \
    --mode batch \
    --model_path ./blip_finetuned/best_model \
    --images_dir ./test_images \
    --max_images 20 \
    --device cuda
```

### Test Inference Speed (Important for CPU!)

```bash
python test_finetuned_model.py \
    --mode speed \
    --model_path ./blip_finetuned/best_model \
    --image test.jpg \
    --device cpu
```

Output:
```
Beams=1: Avg: 1.234s  (Fastest but lower quality)
Beams=2: Avg: 2.456s  (Good balance for CPU)
Beams=4: Avg: 4.789s  (Best quality, slower)
Beams=6: Avg: 7.123s  (Overkill)

💡 For CPU inference on your i5 laptop:
   - Use num_beams=2 for faster inference (~2.5s)
   - Use num_beams=4 for better quality (~4.8s)
```

---

## 📦 Deployment to i5 Laptop

### Step 1: Transfer Model from RTX 3090 to Laptop

**On RTX 3090 machine:**

```bash
# Windows: Create a zip file
cd blip_finetuned
tar -czf best_model.tar.gz best_model

# Or use Windows Explorer to zip the "best_model" folder
```

**Transfer options:**
- USB drive
- Cloud (Google Drive, Dropbox)
- Network share
- Email (if small)

**On i5 laptop:**

```bash
# Extract
tar -xzf best_model.tar.gz

# Or use Windows Explorer to unzip
```

### Step 2: Install Dependencies on Laptop

```bash
# Install CPU-only PyTorch (smaller, faster download)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install transformers and other deps
pip install -r requirements_inference_cpu.txt
```

### Step 3: Test on Laptop

```python
# test_laptop.py
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

# Force CPU
device = "cpu"

# Load fine-tuned model
print("Loading model...")
model = BlipForConditionalGeneration.from_pretrained("./best_model")
processor = BlipProcessor.from_pretrained("./best_model")

model = model.to(device)
model.eval()

print(f"Model loaded! Using {device}")

# Test inference
image = Image.open("test.jpg")
inputs = processor(image, return_tensors="pt").to(device)

print("Generating caption...")
with torch.no_grad():
    output = model.generate(
        **inputs,
        max_length=75,
        num_beams=2,  # Use 2 for faster CPU inference
        early_stopping=True
    )

caption = processor.decode(output[0], skip_special_tokens=True)
print(f"\nCaption: {caption}")
```

Run:
```bash
python test_laptop.py
```

### Step 4: Integrate with Your Service

Update `.env` file:
```bash
LOCAL_VISION_MODEL=./blip_finetuned/best_model
MODEL_CACHE_DIR=./model_cache
```

Your `blip_caption_service.py` will automatically use the fine-tuned model! No code changes needed.

Test:
```python
from app.services.blip_caption_service import get_blip_caption_service
from PIL import Image

service = get_blip_caption_service()
image = Image.open('test.jpg')
caption = service.generate_caption(image)
print(f'Caption: {caption}')
```

### Performance on i5 Laptop

**Expected:**
- **First load**: 10-30 seconds (model loading)
- **Inference** (num_beams=2): 2-3 seconds per image
- **Inference** (num_beams=4): 4-5 seconds per image
- **Memory usage**: 2-3GB RAM
- **Batch processing**: 3-5 images simultaneously possible

**Optimization tips:**
```python
# Faster inference (lower quality)
output = model.generate(**inputs, num_beams=1, do_sample=False)

# Balanced (recommended for CPU)
output = model.generate(**inputs, num_beams=2, max_length=50)

# Best quality (slower)
output = model.generate(**inputs, num_beams=4, max_length=75)
```

---

## 🐛 Troubleshooting

### Issue 1: Out of Memory on RTX 3090

**Symptoms:**
```
RuntimeError: CUDA out of memory
```

**Solutions:**
```bash
# Option 1: Reduce batch size
python finetune_blip.py --batch_size 8 --gradient_accumulation_steps 4

# Option 2: Use gradient checkpointing
# Add to finetune_blip.py:
model.gradient_checkpointing_enable()

# Option 3: Use smaller model
--model_name Salesforce/blip-image-captioning-base  # (instead of large)
```

### Issue 2: Slow Inference on Laptop

**Symptoms:**
- Takes >10 seconds per image

**Solutions:**
```python
# Use fewer beams
num_beams=2  # Instead of 4

# Shorter captions
max_length=50  # Instead of 75

# Use torch.compile (PyTorch 2.0+)
model = torch.compile(model, mode="reduce-overhead")
```

### Issue 3: Model Not Loading on Laptop

**Symptoms:**
```
OSError: Unable to load model
```

**Solutions:**
```bash
# Verify PyTorch installation
python -c "import torch; print(torch.__version__)"

# Reinstall PyTorch CPU
pip uninstall torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Verify model files exist
ls ./best_model/
# Should see: config.json, pytorch_model.bin, preprocessor_config.json
```

### Issue 4: Poor Caption Quality After Fine-tuning

**Symptoms:**
- Captions are worse than base model
- Generic captions
- Repetitive text

**Solutions:**

1. **Train longer:**
   ```bash
   --num_epochs 10  # Instead of 5
   ```

2. **Lower learning rate:**
   ```bash
   --learning_rate 3e-5  # Instead of 5e-5
   ```

3. **Use larger dataset:**
   - Switch from Flickr8k to MS COCO

4. **Check your data:**
   - Are captions high quality?
   - Do they match your target domain?
   - Minimum 5,000 examples recommended

5. **Try different checkpoint:**
   ```bash
   # Test checkpoint from different epoch
   --model_path ./blip_finetuned/checkpoint_epoch_3
   ```

### Issue 5: "TensorFlow" Confusion

**You mentioned TensorFlow 2.10**, but BLIP is a **PyTorch model**.

If you need both:
```bash
# Install both PyTorch and TensorFlow
pip install torch torchvision  # For BLIP
pip install tensorflow==2.10   # For other projects

# They can coexist!
```

---

## 📈 Expected Results

### Before Fine-tuning (Base Model)

Example captions:
- "A person standing outside"
- "A dog on grass"
- "A car on the street"

**Characteristics:**
- Generic descriptions
- May miss specific details
- Less accurate for specialized domains

### After Fine-tuning (5 epochs, Flickr8k)

Example captions:
- "A person wearing a red jacket standing outside a brick building"
- "A golden retriever playing with a tennis ball on green grass"
- "A blue sedan parked on a residential street"

**Improvements:**
- More detailed descriptions
- Better object attributes (colors, types)
- Domain-specific accuracy
- Typical improvement: **10-30%** (measured by BLEU/CIDEr)

---

## 📚 Additional Resources

### Documentation
- **BLIP Paper**: https://arxiv.org/abs/2201.12086
- **Hugging Face BLIP**: https://huggingface.co/docs/transformers/model_doc/blip
- **PyTorch Docs**: https://pytorch.org/docs/

### Datasets
- **Kaggle**: https://www.kaggle.com/datasets
- **Papers with Code**: https://paperswithcode.com/datasets

### Tools
- **Weights & Biases**: https://wandb.ai/ (experiment tracking)
- **TensorBoard**: Built into PyTorch

---

## 🎯 Summary

| Step | Action | Time | Machine |
|------|--------|------|---------|
| 1 | Download Flickr8k | 5 min | RTX 3090 |
| 2 | Prepare dataset | 5 min | RTX 3090 |
| 3 | Fine-tune | 30-60 min | RTX 3090 |
| 4 | Test model | 5 min | RTX 3090 |
| 5 | Transfer to laptop | 5 min | Both |
| 6 | Setup inference | 10 min | i5 Laptop |
| 7 | Integrate service | 5 min | i5 Laptop |

**Total**: ~1-2 hours for complete pipeline!

---

## ❓ FAQ

**Q: Do I need TensorFlow?**
A: No, BLIP uses PyTorch. You can uninstall TensorFlow if not needed for other projects.

**Q: Can I fine-tune on Google Colab?**
A: Yes! Colab has free T4 GPUs. Upload the scripts and run.

**Q: How much better will fine-tuning be?**
A: Typically 10-30% improvement on domain-specific images. Test with Flickr8k first.

**Q: Will it work on my existing service?**
A: Yes! Just update the `LOCAL_VISION_MODEL` env variable. No code changes.

**Q: Can I use BLIP-large instead?**
A: Yes! Change `--model_name Salesforce/blip-image-captioning-large`. Better quality but 2x slower on CPU.

**Q: How often should I fine-tune?**
A: Once initially, then retrain if:
- You collect more domain-specific data
- Quality degrades on new image types
- Every 3-6 months for general maintenance

---

## 🚀 Ready to Start?

```bash
# On RTX 3090 machine:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements_finetuning.txt

# Download Flickr8k, then:
python prepare_dataset.py --dataset_type flickr8k --input_dir ./flickr8k --output_dir ./data
python finetune_blip.py --train_data_path ./data/train --val_data_path ./data/val --output_dir ./blip_finetuned --batch_size 16 --num_epochs 5

# Test it:
python test_finetuned_model.py --mode compare --model_path ./blip_finetuned/best_model --image test.jpg

# Transfer to laptop and enjoy!
```

**Good luck! 🎉**
