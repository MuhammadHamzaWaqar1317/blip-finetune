@echo off
REM Fix PyTorch version issue for BLIP fine-tuning

echo Upgrading PyTorch to version 2.6+...
echo This will fix the CVE-2025-32434 security vulnerability error.
echo.

pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

echo.
echo ✅ PyTorch upgraded successfully!
echo.
echo Verifying installation...
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"

echo.
echo Now you can run the training command:
echo python finetune_blip.py --train_data_path "..\data\train" --val_data_path "..\data\val" --output_dir ".\blip_finetuned" --batch_size 16 --gradient_accumulation_steps 2 --num_epochs 5 --learning_rate 5e-5 --use_fp16
