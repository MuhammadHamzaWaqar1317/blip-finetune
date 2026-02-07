"""
BLIP Model Fine-tuning Script for RTX 3090

This script fine-tunes Salesforce/blip-image-captioning-base on custom image-caption datasets.
Optimized for RTX 3090 (24GB VRAM) with CPU-compatible output for inference.

Hardware Requirements:
- Training: RTX 3090 with 24GB VRAM
- Inference: CPU with 20GB+ RAM (i5 laptop compatible)

Recommended Kaggle Datasets:
1. Flickr8k / Flickr30k - General image captions (8k/30k images)
2. COCO Captions - MS COCO dataset with 5 captions per image (~120k images)
3. Conceptual Captions - Large-scale dataset (3.3M images)
4. SBU Captions - 1M images with captions
"""

import os
import sys
import json
import argparse
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from transformers import (
    BlipProcessor, 
    BlipForConditionalGeneration,
    get_linear_schedule_with_warmup,
    get_cosine_schedule_with_warmup
)
from tqdm import tqdm
import numpy as np
from dataclasses import dataclass
import wandb  # Optional: for experiment tracking

# Fix Windows console encoding for emoji support
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')


@dataclass
class TrainingConfig:
    """Configuration for BLIP fine-tuning"""
    # Model settings
    model_name: str = "Salesforce/blip-image-captioning-base"
    cache_dir: str = "./model_cache"
    output_dir: str = "./blip_finetuned"
    
    # Dataset settings
    train_data_path: str = "./data/train"
    val_data_path: str = "./data/val"
    max_caption_length: int = 75
    
    # Training hyperparameters
    batch_size: int = 16  # Adjust based on VRAM (16 is good for RTX 3090)
    gradient_accumulation_steps: int = 2  # Effective batch size = 32
    num_epochs: int = 5
    learning_rate: float = 5e-5
    warmup_steps: int = 500
    max_grad_norm: float = 1.0
    
    # Optimization
    weight_decay: float = 0.01
    adam_epsilon: float = 1e-8
    scheduler_type: str = "cosine"  # "linear" or "cosine"
    
    # Mixed precision training (reduces VRAM usage)
    use_fp16: bool = True
    
    # Checkpointing
    save_steps: int = 500
    eval_steps: int = 500
    save_total_limit: int = 3  # Keep only last 3 checkpoints
    
    # Logging
    logging_steps: int = 100
    use_wandb: bool = False  # Set to True to use Weights & Biases
    wandb_project: str = "blip-finetuning"
    
    # CPU inference optimization
    save_safetensors: bool = True  # Modern checkpoint format
    
    # Random seed
    seed: int = 42


class ImageCaptionDataset(Dataset):
    """
    Dataset for image-caption pairs.
    
    Expected data format (JSON file):
    [
        {
            "image_path": "path/to/image1.jpg",
            "caption": "A description of the image"
        },
        ...
    ]
    
    OR directory structure:
    data/
        images/
            img1.jpg
            img2.jpg
        captions.json  # {"img1.jpg": "caption1", "img2.jpg": "caption2"}
    """
    
    def __init__(
        self, 
        data_path: str,
        processor: BlipProcessor,
        max_length: int = 75,
        image_folder: Optional[str] = None
    ):
        self.processor = processor
        self.max_length = max_length
        self.image_folder = image_folder or os.path.join(data_path, "images")
        
        # Load captions
        captions_file = os.path.join(data_path, "captions.json")
        if os.path.exists(captions_file):
            with open(captions_file, 'r', encoding='utf-8') as f:
                self.data = json.load(f)
        else:
            raise FileNotFoundError(f"Captions file not found: {captions_file}")
        
        # Convert dict format to list format if needed
        if isinstance(self.data, dict):
            self.data = [
                {"image_path": k, "caption": v} 
                for k, v in self.data.items()
            ]
        
        print(f"Loaded {len(self.data)} image-caption pairs from {data_path}")
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict:
        """Get a single training example"""
        item = self.data[idx]
        
        # Load image
        image_path = item['image_path']
        if not os.path.isabs(image_path):
            image_path = os.path.join(self.image_folder, image_path)
        
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return a blank image as fallback
            image = Image.new('RGB', (224, 224), color='white')
        
        caption = item['caption']
        
        # Process image
        pixel_values = self.processor(
            images=image,
            return_tensors="pt"
        ).pixel_values.squeeze(0)
        
        # Process caption (tokenize)
        caption_encoding = self.processor.tokenizer(
            caption,
            padding="max_length",
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt"
        )
        
        input_ids = caption_encoding.input_ids.squeeze(0)
        attention_mask = caption_encoding.attention_mask.squeeze(0)
        
        # Create labels (replace padding with -100 for loss calculation)
        labels = input_ids.clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        
        return {
            'pixel_values': pixel_values,
            'input_ids': input_ids,  # Original tokens for input
            'labels': labels,         # Tokens with -100 for padding (for loss)
            'attention_mask': attention_mask
        }


def set_seed(seed: int):
    """Set random seed for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)


def create_dataloaders(
    config: TrainingConfig,
    processor: BlipProcessor
) -> Tuple[DataLoader, DataLoader]:
    """Create training and validation dataloaders"""
    
    train_dataset = ImageCaptionDataset(
        data_path=config.train_data_path,
        processor=processor,
        max_length=config.max_caption_length
    )
    
    val_dataset = ImageCaptionDataset(
        data_path=config.val_data_path,
        processor=processor,
        max_length=config.max_caption_length
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    return train_loader, val_loader


def train_epoch(
    model: BlipForConditionalGeneration,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    config: TrainingConfig,
    epoch: int,
    scaler: Optional[torch.cuda.amp.GradScaler] = None
) -> float:
    """Train for one epoch"""
    
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()
    
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}")
    
    for step, batch in enumerate(progress_bar):
        # Move batch to GPU
        pixel_values = batch['pixel_values'].to(model.device)
        input_ids = batch['input_ids'].to(model.device)
        labels = batch['labels'].to(model.device)
        attention_mask = batch['attention_mask'].to(model.device)
        
        # Mixed precision training
        if config.use_fp16 and scaler is not None:
            with torch.cuda.amp.autocast():
                outputs = model(
                    pixel_values=pixel_values,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                loss = outputs.loss / config.gradient_accumulation_steps
            
            # Backward pass with gradient scaling
            scaler.scale(loss).backward()
        else:
            # Standard training
            outputs = model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            loss = outputs.loss / config.gradient_accumulation_steps
            loss.backward()
        
        total_loss += loss.item() * config.gradient_accumulation_steps
        
        # Gradient accumulation
        if (step + 1) % config.gradient_accumulation_steps == 0:
            if config.use_fp16 and scaler is not None:
                # Gradient clipping
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                
                # Optimizer step
                scaler.step(optimizer)
                scaler.update()
            else:
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()
            
            scheduler.step()
            optimizer.zero_grad()
        
        # Update progress bar
        progress_bar.set_postfix({
            'loss': f"{loss.item() * config.gradient_accumulation_steps:.4f}",
            'lr': f"{scheduler.get_last_lr()[0]:.2e}"
        })
        
        # Logging
        if config.use_wandb and step % config.logging_steps == 0:
            wandb.log({
                'train/loss': loss.item() * config.gradient_accumulation_steps,
                'train/learning_rate': scheduler.get_last_lr()[0],
                'train/epoch': epoch,
                'train/step': step
            })
    
    avg_loss = total_loss / len(train_loader)
    return avg_loss


@torch.no_grad()
def evaluate(
    model: BlipForConditionalGeneration,
    val_loader: DataLoader,
    config: TrainingConfig
) -> float:
    """Evaluate on validation set"""
    
    model.eval()
    total_loss = 0.0
    
    progress_bar = tqdm(val_loader, desc="Validation")
    
    for batch in progress_bar:
        pixel_values = batch['pixel_values'].to(model.device)
        input_ids = batch['input_ids'].to(model.device)
        labels = batch['labels'].to(model.device)
        attention_mask = batch['attention_mask'].to(model.device)
        
        if config.use_fp16:
            with torch.cuda.amp.autocast():
                outputs = model(
                    pixel_values=pixel_values,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
        else:
            outputs = model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
        
        total_loss += outputs.loss.item()
        progress_bar.set_postfix({'val_loss': f"{outputs.loss.item():.4f}"})
    
    avg_loss = total_loss / len(val_loader)
    return avg_loss


def save_checkpoint(
    model: BlipForConditionalGeneration,
    processor: BlipProcessor,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    epoch: int,
    config: TrainingConfig,
    checkpoint_name: str = "checkpoint"
):
    """Save model checkpoint"""
    
    checkpoint_dir = os.path.join(config.output_dir, checkpoint_name)
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Save model and processor (for easy loading)
    model.save_pretrained(
        checkpoint_dir,
        safe_serialization=config.save_safetensors
    )
    processor.save_pretrained(checkpoint_dir)
    
    # Save training state
    training_state = {
        'epoch': epoch,
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'config': config.__dict__
    }
    torch.save(
        training_state,
        os.path.join(checkpoint_dir, 'training_state.pt')
    )
    
    print(f"✅ Saved checkpoint to {checkpoint_dir}")


def main(config: TrainingConfig):
    """Main training function"""
    
    # Set random seed
    set_seed(config.seed)
    
    # Initialize Weights & Biases (optional)
    if config.use_wandb:
        wandb.init(
            project=config.wandb_project,
            config=config.__dict__
        )
    
    # Create output directory
    os.makedirs(config.output_dir, exist_ok=True)
    
    # Check GPU availability
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Using device: {device}")
    if device.type == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Load processor and model
    print(f"📥 Loading BLIP model: {config.model_name}")
    processor = BlipProcessor.from_pretrained(
        config.model_name,
        cache_dir=config.cache_dir,
        local_files_only=True  # Use cached files, don't download
    )
    model = BlipForConditionalGeneration.from_pretrained(
        config.model_name,
        cache_dir=config.cache_dir,
        local_files_only=True  # Use cached files, don't download
    )
    model = model.to(device)
    
    print(f"📊 Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    
    # Create dataloaders
    print("📁 Loading datasets...")
    train_loader, val_loader = create_dataloaders(config, processor)
    
    # Calculate total training steps
    total_steps = len(train_loader) // config.gradient_accumulation_steps * config.num_epochs
    
    # Setup optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        eps=config.adam_epsilon
    )
    
    # Setup scheduler
    if config.scheduler_type == "cosine":
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=config.warmup_steps,
            num_training_steps=total_steps
        )
    else:
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=config.warmup_steps,
            num_training_steps=total_steps
        )
    
    # Setup mixed precision training
    scaler = torch.cuda.amp.GradScaler() if config.use_fp16 else None
    
    print(f"\n{'='*60}")
    print(f"🚀 Starting training")
    print(f"{'='*60}")
    print(f"Epochs: {config.num_epochs}")
    print(f"Batch size: {config.batch_size} x {config.gradient_accumulation_steps} = {config.batch_size * config.gradient_accumulation_steps}")
    print(f"Learning rate: {config.learning_rate}")
    print(f"Total steps: {total_steps}")
    print(f"Mixed precision: {config.use_fp16}")
    print(f"{'='*60}\n")
    
    # Training loop
    best_val_loss = float('inf')
    
    for epoch in range(config.num_epochs):
        print(f"\n📈 Epoch {epoch + 1}/{config.num_epochs}")
        
        # Train
        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler,
            config, epoch, scaler
        )
        
        # Evaluate
        val_loss = evaluate(model, val_loader, config)
        
        print(f"\n📊 Epoch {epoch + 1} Results:")
        print(f"   Train Loss: {train_loss:.4f}")
        print(f"   Val Loss: {val_loss:.4f}")
        
        if config.use_wandb:
            wandb.log({
                'epoch': epoch + 1,
                'train/epoch_loss': train_loss,
                'val/epoch_loss': val_loss
            })
        
        # Save checkpoint if best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                model, processor, optimizer, scheduler,
                epoch, config, checkpoint_name="best_model"
            )
            print("   ⭐ New best model!")
        
        # Save periodic checkpoint
        if (epoch + 1) % 1 == 0:  # Save every epoch
            save_checkpoint(
                model, processor, optimizer, scheduler,
                epoch, config, checkpoint_name=f"checkpoint_epoch_{epoch + 1}"
            )
    
    # Save final model
    print("\n💾 Saving final model...")
    save_checkpoint(
        model, processor, optimizer, scheduler,
        config.num_epochs - 1, config, checkpoint_name="final_model"
    )
    
    print(f"\n{'='*60}")
    print(f"✅ Training complete!")
    print(f"{'='*60}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Models saved to: {config.output_dir}")
    
    if config.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune BLIP model for image captioning")
    
    # Model arguments
    parser.add_argument("--model_name", type=str, default="Salesforce/blip-image-captioning-base")
    parser.add_argument("--cache_dir", type=str, default="./model_cache")
    parser.add_argument("--output_dir", type=str, default="./blip_finetuned")
    
    # Data arguments
    parser.add_argument("--train_data_path", type=str, required=True, help="Path to training data")
    parser.add_argument("--val_data_path", type=str, required=True, help="Path to validation data")
    parser.add_argument("--max_caption_length", type=int, default=75)
    
    # Training arguments
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    parser.add_argument("--num_epochs", type=int, default=5)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--warmup_steps", type=int, default=500)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--scheduler_type", type=str, default="cosine", choices=["linear", "cosine"])
    
    # Optimization
    parser.add_argument("--use_fp16", action="store_true", default=True)
    parser.add_argument("--no_fp16", action="store_false", dest="use_fp16")
    
    # Logging
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="blip-finetuning")
    
    # Misc
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    
    # Create config from arguments
    config = TrainingConfig(**vars(args))
    
    # Run training
    main(config)
