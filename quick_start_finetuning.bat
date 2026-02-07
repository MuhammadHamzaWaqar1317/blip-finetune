@echo off
REM Quick Start Script for BLIP Fine-tuning on Windows
REM This script automates the entire fine-tuning process

echo ==========================================
echo BLIP Fine-tuning Quick Start
echo ==========================================
echo.

REM Step 1: Check Python and PyTorch
echo Step 1: Checking environment...
python --version
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

if %errorlevel% neq 0 (
    echo ❌ PyTorch not installed!
    echo Install with: pip install -r requirements_finetuning.txt
    pause
    exit /b 1
)

echo.
echo ✅ Environment OK
echo.

REM Step 2: Download dataset
echo Step 2: Downloading Flickr8k dataset...
echo Please download manually from:
echo https://www.kaggle.com/datasets/adityajn105/flickr8k
echo.
echo After downloading, extract to .\flickr8k\
echo Press any key when ready...
pause >nul

REM Step 3: Prepare dataset
echo.
echo Step 3: Preparing dataset...
python prepare_dataset.py --dataset_type flickr8k --input_dir ./flickr8k --output_dir ./data --train_split 0.9

if %errorlevel% neq 0 (
    echo ❌ Dataset preparation failed!
    pause
    exit /b 1
)

echo.
echo ✅ Dataset prepared
echo.

REM Step 4: Start training
echo Step 4: Starting fine-tuning...
echo This will take approximately 30-60 minutes on RTX 3090
echo.

python finetune_blip.py --train_data_path ./data/train --val_data_path ./data/val --output_dir ./blip_finetuned --batch_size 16 --gradient_accumulation_steps 2 --num_epochs 5 --learning_rate 5e-5 --use_fp16

if %errorlevel% neq 0 (
    echo ❌ Training failed!
    pause
    exit /b 1
)

echo.
echo ✅ Training complete!
echo.

REM Step 5: Test the model
echo Step 5: Testing fine-tuned model...
echo.

REM Find a test image
for /f "delims=" %%i in ('dir /b /s ".\data\val\images\*.jpg" 2^>nul') do (
    set TEST_IMAGE=%%i
    goto :found
)

:found
if not defined TEST_IMAGE (
    echo No test image found. Please provide a test image manually.
) else (
    echo Testing on: %TEST_IMAGE%
    echo.
    python test_finetuned_model.py --mode compare --model_path ./blip_finetuned/best_model --image "%TEST_IMAGE%" --device cuda
)

echo.
echo ==========================================
echo ✅ Fine-tuning Complete!
echo ==========================================
echo.
echo Next steps:
echo 1. Test more images: python test_finetuned_model.py --mode batch --images_dir ./test_images
echo 2. Check inference speed: python test_finetuned_model.py --mode speed --image test.jpg
echo 3. Transfer to laptop: Zip the blip_finetuned\best_model folder
echo.
echo Model saved to: .\blip_finetuned\best_model\
echo.

pause
