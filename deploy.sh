#!/bin/bash
# deploy.sh — Direct deploy on AMD MI300X Ubuntu droplet (no Docker)
# Run as: bash deploy.sh

set -e
echo "=============================================="
echo "  Health Diagnosis API — Deploy Script"
echo "  AMD MI300X | Ubuntu 22.04"
echo "=============================================="

# 1. System dependencies
echo "[1/6] Installing system dependencies..."
sudo apt-get update -q
sudo apt-get install -y --no-install-recommends \
    python3.11 python3.11-venv python3-pip \
    libsndfile1 ffmpeg libgomp1 curl

# 2. Virtual environment
echo "[2/6] Setting up Python virtual environment..."
python3.11 -m venv venv
source venv/bin/activate

# 3. PyTorch for ROCm (AMD)
echo "[3/6] Installing PyTorch with ROCm support..."
pip install --upgrade pip
pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/rocm6.2

# 4. Python dependencies
echo "[4/6] Installing Python dependencies..."
pip install -r requirements.txt

# 5. Pre-train all models
echo "[5/6] Training and saving ML models..."
python -c "from utils.model_trainer import train_all; train_all(force=False)"

# 6. Start server
echo "[6/6] Starting FastAPI server..."
mkdir -p logs models

# Option A: foreground (for testing)
# uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1

# Option B: background with nohup
nohup uvicorn main:app \
    --host 0.0.0.0 \
    --port 8000 \
    --workers 1 \
    --log-level info \
    --timeout-keep-alive 65 \
    > logs/uvicorn.log 2>&1 &

echo ""
echo "✓ Server started in background (PID: $!)"
echo "✓ Logs: tail -f logs/uvicorn.log"
echo "✓ API:  http://0.0.0.0:8000"
echo "✓ Docs: http://0.0.0.0:8000/docs"
echo "✓ Status: curl http://0.0.0.0:8000/status"
echo ""
echo "To stop: pkill -f uvicorn"
