"""
Dataset Preparation Script for BLIP Fine-tuning

Supports multiple dataset formats:
1. Flickr8k/Flickr30k
2. MS COCO
3. Custom CSV format
4. Custom folder structure

Usage:
    python prepare_dataset.py --dataset_type flickr8k --input_dir ./flickr8k --output_dir ./data
"""

import os
import sys
import json
import shutil
import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple
import random
from tqdm import tqdm

# Fix Windows console encoding for emoji support
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')


def prepare_flickr(
    input_dir: str,
    output_dir: str,
    train_split: float = 0.9
) -> None:
    """
    Prepare Flickr8k or Flickr30k dataset.
    
    Expected structure:
    flickr/
        Images/ or images/
            *.jpg
        captions.txt or Flickr8k.token.txt
    """
    print(f"📁 Preparing Flickr dataset from {input_dir}")
    
    # Find images directory
    images_dir = None
    for name in ['Images', 'images', 'Flicker8k_Dataset', 'flickr30k-images']:
        candidate = os.path.join(input_dir, name)
        if os.path.exists(candidate):
            images_dir = candidate
            break
    
    if not images_dir:
        raise FileNotFoundError("Could not find images directory in input folder")
    
    print(f"   Found images in: {images_dir}")
    
    # Find captions file
    captions_file = None
    for name in ['captions.txt', 'Flickr8k.token.txt', 'results.csv', 'results_20130124.token']:
        candidate = os.path.join(input_dir, name)
        if os.path.exists(candidate):
            captions_file = candidate
            break
    
    if not captions_file:
        raise FileNotFoundError("Could not find captions file")
    
    print(f"   Found captions in: {captions_file}")
    
    # Read captions
    captions_dict = {}
    
    # Try different caption formats
    try:
        # Format 1: image,caption (with header)
        with open(captions_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            
            # Check if first line is header
            first_line = lines[0].strip()
            start_idx = 1 if ',' in first_line and first_line.split(',')[0].lower() in ['image', 'filename'] else 0
            
            for line in lines[start_idx:]:
                line = line.strip()
                if not line:
                    continue
                
                # Try comma separator first
                if ',' in line:
                    parts = line.split(',', 1)
                elif '\t' in line:
                    parts = line.split('\t', 1)
                else:
                    continue
                
                if len(parts) == 2:
                    image_name = parts[0].strip()
                    caption = parts[1].strip()
                    
                    # Remove image number suffix if present (e.g., "image.jpg#0")
                    if '#' in image_name:
                        image_name = image_name.split('#')[0]
                    
                    # Store first caption for each image
                    if image_name not in captions_dict:
                        captions_dict[image_name] = caption
        
        print(f"   Loaded {len(captions_dict)} unique images with captions")
        
    except Exception as e:
        raise Exception(f"Failed to parse captions file: {e}")
    
    if not captions_dict:
        raise Exception("No captions found in file")
    
    # Verify images exist
    existing_images = {}
    for image_name in tqdm(captions_dict.keys(), desc="Verifying images"):
        image_path = os.path.join(images_dir, image_name)
        if os.path.exists(image_path):
            existing_images[image_name] = captions_dict[image_name]
    
    print(f"   Found {len(existing_images)} images on disk")
    
    if len(existing_images) == 0:
        raise Exception("No matching images found!")
    
    # Split into train/val
    all_images = list(existing_images.keys())
    random.shuffle(all_images)
    split_idx = int(len(all_images) * train_split)
    train_images = all_images[:split_idx]
    val_images = all_images[split_idx:]
    
    print(f"   Split: {len(train_images)} train, {len(val_images)} val")
    
    # Create output structure
    for split, images in [('train', train_images), ('val', val_images)]:
        split_dir = os.path.join(output_dir, split)
        images_out_dir = os.path.join(split_dir, "images")
        os.makedirs(images_out_dir, exist_ok=True)
        
        # Copy images and prepare captions
        captions_out = {}
        print(f"\n   📋 Processing {split} set...")
        for img_name in tqdm(images, desc=f"   Copying {split} images"):
            src = os.path.join(images_dir, img_name)
            dst = os.path.join(images_out_dir, img_name)
            
            if os.path.exists(src):
                shutil.copy2(src, dst)
                captions_out[img_name] = existing_images[img_name]
        
        # Save captions JSON
        captions_json_path = os.path.join(split_dir, "captions.json")
        with open(captions_json_path, 'w', encoding='utf-8') as f:
            json.dump(captions_out, f, indent=2, ensure_ascii=False)
        
        print(f"   ✅ Saved {len(captions_out)} {split} examples")
    
    print(f"\n✅ Flickr dataset prepared successfully!")


def prepare_coco(
    input_dir: str,
    output_dir: str,
    use_val_as_val: bool = True
) -> None:
    """
    Prepare MS COCO dataset.
    
    Expected structure:
    coco/
        train2017/
            *.jpg
        val2017/
            *.jpg
        annotations/
            captions_train2017.json
            captions_val2017.json
    """
    print(f"📁 Preparing COCO dataset from {input_dir}")
    
    # Load train annotations
    train_ann_file = os.path.join(input_dir, "annotations", "captions_train2017.json")
    if not os.path.exists(train_ann_file):
        raise FileNotFoundError(f"Train annotations not found: {train_ann_file}")
    
    with open(train_ann_file, 'r') as f:
        train_data = json.load(f)
    
    # Create image_id to filename mapping
    train_images = {img['id']: img['file_name'] for img in train_data['images']}
    
    # Create image to captions mapping (use first caption)
    train_captions = {}
    for ann in train_data['annotations']:
        img_id = ann['image_id']
        if img_id in train_images and train_images[img_id] not in train_captions:
            train_captions[train_images[img_id]] = ann['caption']
    
    print(f"   Loaded {len(train_captions)} training images")
    
    # Prepare training set
    train_split_dir = os.path.join(output_dir, "train")
    train_images_dir = os.path.join(train_split_dir, "images")
    os.makedirs(train_images_dir, exist_ok=True)
    
    print(f"\n   📋 Processing train set...")
    train_copied = {}
    source_train_dir = os.path.join(input_dir, "train2017")
    
    for img_name, caption in tqdm(train_captions.items(), desc="   Copying train images"):
        src = os.path.join(source_train_dir, img_name)
        dst = os.path.join(train_images_dir, img_name)
        
        if os.path.exists(src):
            shutil.copy2(src, dst)
            train_copied[img_name] = caption
    
    # Save train captions
    with open(os.path.join(train_split_dir, "captions.json"), 'w') as f:
        json.dump(train_copied, f, indent=2)
    
    print(f"   ✅ Saved {len(train_copied)} train examples")
    
    # Prepare validation set
    if use_val_as_val:
        val_ann_file = os.path.join(input_dir, "annotations", "captions_val2017.json")
        if os.path.exists(val_ann_file):
            with open(val_ann_file, 'r') as f:
                val_data = json.load(f)
            
            val_images = {img['id']: img['file_name'] for img in val_data['images']}
            val_captions = {}
            for ann in val_data['annotations']:
                img_id = ann['image_id']
                if img_id in val_images and val_images[img_id] not in val_captions:
                    val_captions[val_images[img_id]] = ann['caption']
            
            print(f"   Loaded {len(val_captions)} validation images")
            
            val_split_dir = os.path.join(output_dir, "val")
            val_images_dir = os.path.join(val_split_dir, "images")
            os.makedirs(val_images_dir, exist_ok=True)
            
            print(f"\n   📋 Processing val set...")
            val_copied = {}
            source_val_dir = os.path.join(input_dir, "val2017")
            
            for img_name, caption in tqdm(val_captions.items(), desc="   Copying val images"):
                src = os.path.join(source_val_dir, img_name)
                dst = os.path.join(val_images_dir, img_name)
                
                if os.path.exists(src):
                    shutil.copy2(src, dst)
                    val_copied[img_name] = caption
            
            # Save val captions
            with open(os.path.join(val_split_dir, "captions.json"), 'w') as f:
                json.dump(val_copied, f, indent=2)
            
            print(f"   ✅ Saved {len(val_copied)} val examples")
    
    print(f"\n✅ COCO dataset prepared successfully!")


def prepare_custom_csv(
    csv_file: str,
    images_dir: str,
    output_dir: str,
    image_col: str = "image",
    caption_col: str = "caption",
    train_split: float = 0.9
) -> None:
    """
    Prepare custom dataset from CSV file.
    
    CSV format:
    image,caption
    img1.jpg,A caption for image 1
    img2.jpg,A caption for image 2
    """
    print(f"📁 Preparing custom dataset from CSV: {csv_file}")
    
    # Read CSV
    captions_dict = {}
    with open(csv_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if image_col in row and caption_col in row:
                img_name = row[image_col].strip()
                caption = row[caption_col].strip()
                if img_name and caption:
                    captions_dict[img_name] = caption
    
    print(f"   Loaded {len(captions_dict)} captions from CSV")
    
    # Verify images
    existing_images = {}
    for img_name, caption in tqdm(captions_dict.items(), desc="Verifying images"):
        img_path = os.path.join(images_dir, img_name)
        if os.path.exists(img_path):
            existing_images[img_name] = caption
    
    print(f"   Found {len(existing_images)} images on disk")
    
    # Split and save
    all_images = list(existing_images.keys())
    random.shuffle(all_images)
    split_idx = int(len(all_images) * train_split)
    train_images = all_images[:split_idx]
    val_images = all_images[split_idx:]
    
    print(f"   Split: {len(train_images)} train, {len(val_images)} val")
    
    # Create output structure
    for split, images in [('train', train_images), ('val', val_images)]:
        split_dir = os.path.join(output_dir, split)
        images_out_dir = os.path.join(split_dir, "images")
        os.makedirs(images_out_dir, exist_ok=True)
        
        captions_out = {}
        print(f"\n   📋 Processing {split} set...")
        for img_name in tqdm(images, desc=f"   Copying {split} images"):
            src = os.path.join(images_dir, img_name)
            dst = os.path.join(images_out_dir, img_name)
            
            if os.path.exists(src):
                shutil.copy2(src, dst)
                captions_out[img_name] = existing_images[img_name]
        
        # Save captions
        with open(os.path.join(split_dir, "captions.json"), 'w', encoding='utf-8') as f:
            json.dump(captions_out, f, indent=2, ensure_ascii=False)
        
        print(f"   ✅ Saved {len(captions_out)} {split} examples")
    
    print(f"\n✅ Custom dataset prepared successfully!")


def prepare_custom_folder(
    input_dir: str,
    output_dir: str,
    train_split: float = 0.9
) -> None:
    """
    Prepare custom dataset from folder structure.
    
    Expected structure:
    input/
        image1.jpg
        image1.txt (contains caption)
        image2.jpg
        image2.txt
    """
    print(f"📁 Preparing custom folder dataset from {input_dir}")
    
    # Find all images
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}
    captions_dict = {}
    
    for filename in os.listdir(input_dir):
        filepath = os.path.join(input_dir, filename)
        name, ext = os.path.splitext(filename)
        
        if ext.lower() in image_extensions:
            # Look for corresponding text file
            txt_file = os.path.join(input_dir, name + '.txt')
            if os.path.exists(txt_file):
                with open(txt_file, 'r', encoding='utf-8') as f:
                    caption = f.read().strip()
                    if caption:
                        captions_dict[filename] = caption
    
    print(f"   Found {len(captions_dict)} image-caption pairs")
    
    if not captions_dict:
        raise Exception("No image-caption pairs found!")
    
    # Split and save
    all_images = list(captions_dict.keys())
    random.shuffle(all_images)
    split_idx = int(len(all_images) * train_split)
    train_images = all_images[:split_idx]
    val_images = all_images[split_idx:]
    
    print(f"   Split: {len(train_images)} train, {len(val_images)} val")
    
    # Create output structure
    for split, images in [('train', train_images), ('val', val_images)]:
        split_dir = os.path.join(output_dir, split)
        images_out_dir = os.path.join(split_dir, "images")
        os.makedirs(images_out_dir, exist_ok=True)
        
        captions_out = {}
        print(f"\n   📋 Processing {split} set...")
        for img_name in tqdm(images, desc=f"   Copying {split} images"):
            src = os.path.join(input_dir, img_name)
            dst = os.path.join(images_out_dir, img_name)
            
            if os.path.exists(src):
                shutil.copy2(src, dst)
                captions_out[img_name] = captions_dict[img_name]
        
        # Save captions
        with open(os.path.join(split_dir, "captions.json"), 'w', encoding='utf-8') as f:
            json.dump(captions_out, f, indent=2, ensure_ascii=False)
        
        print(f"   ✅ Saved {len(captions_out)} {split} examples")
    
    print(f"\n✅ Custom folder dataset prepared successfully!")


def main():
    parser = argparse.ArgumentParser(description="Prepare datasets for BLIP fine-tuning")
    
    parser.add_argument(
        "--dataset_type",
        type=str,
        required=True,
        choices=['flickr', 'flickr8k', 'flickr30k', 'coco', 'csv', 'folder'],
        help="Type of dataset to prepare"
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Input directory containing the dataset"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data",
        help="Output directory for prepared data"
    )
    parser.add_argument(
        "--train_split",
        type=float,
        default=0.9,
        help="Train/val split ratio (default: 0.9)"
    )
    
    # CSV-specific arguments
    parser.add_argument(
        "--csv_file",
        type=str,
        help="Path to CSV file (for csv dataset type)"
    )
    parser.add_argument(
        "--images_dir",
        type=str,
        help="Directory containing images (for csv dataset type)"
    )
    parser.add_argument(
        "--image_col",
        type=str,
        default="image",
        help="Column name for image filenames in CSV"
    )
    parser.add_argument(
        "--caption_col",
        type=str,
        default="caption",
        help="Column name for captions in CSV"
    )
    
    # COCO-specific
    parser.add_argument(
        "--use_val_as_val",
        action="store_true",
        default=True,
        help="Use COCO val set as validation (instead of splitting train)"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splits"
    )
    
    args = parser.parse_args()
    
    # Set random seed
    random.seed(args.seed)
    
    print(f"\n{'='*60}")
    print(f"Dataset Preparation for BLIP Fine-tuning")
    print(f"{'='*60}\n")
    
    # Prepare dataset based on type
    if args.dataset_type in ['flickr', 'flickr8k', 'flickr30k']:
        prepare_flickr(args.input_dir, args.output_dir, args.train_split)
    
    elif args.dataset_type == 'coco':
        prepare_coco(args.input_dir, args.output_dir, args.use_val_as_val)
    
    elif args.dataset_type == 'csv':
        if not args.csv_file or not args.images_dir:
            raise ValueError("--csv_file and --images_dir required for csv dataset type")
        prepare_custom_csv(
            args.csv_file, args.images_dir, args.output_dir,
            args.image_col, args.caption_col, args.train_split
        )
    
    elif args.dataset_type == 'folder':
        prepare_custom_folder(args.input_dir, args.output_dir, args.train_split)
    
    print(f"\n{'='*60}")
    print(f"✅ Dataset preparation complete!")
    print(f"{'='*60}")
    print(f"\nOutput saved to: {args.output_dir}")
    print(f"\nNext steps:")
    print(f"1. Verify the data: ls {args.output_dir}/train/images")
    print(f"2. Start training:")
    print(f"   python finetune_blip.py \\")
    print(f"       --train_data_path {args.output_dir}/train \\")
    print(f"       --val_data_path {args.output_dir}/val \\")
    print(f"       --output_dir ./blip_finetuned \\")
    print(f"       --num_epochs 5")
    print(f"\n")


if __name__ == "__main__":
    main()
