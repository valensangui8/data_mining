#!/bin/bash
# Installation script for GPU-accelerated deep learning dependencies

echo "🚀 Installing GPU-accelerated deep learning dependencies..."

# Check if CUDA is available
if command -v nvidia-smi &> /dev/null; then
    echo "✅ NVIDIA GPU detected"
    echo "Installing PyTorch with CUDA support..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
else
    echo "⚠️  No NVIDIA GPU detected, installing CPU-only PyTorch"
    pip install torch torchvision torchaudio
fi

# Install other dependencies
echo "Installing additional dependencies..."
pip install -r requirements.txt

echo "✅ Installation complete!"
echo ""
echo "To verify GPU support, run:"
echo "python -c \"import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA devices: {torch.cuda.device_count()}')\""
