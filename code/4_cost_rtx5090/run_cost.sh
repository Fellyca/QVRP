#!/usr/bin/env bash
# Menjalankan pengukuran biaya untuk semua model di latar belakang, sehingga tetap jalan
# walaupun koneksi SSH atau VS Code terputus.
#   bash run_cost.sh            -> semua model
#   bash run_cost.sh qwen2.5-7b -> satu model saja (bisa beberapa, dipisah spasi)
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
mkdir -p logs out_direct
GPU=${GPU:-0}
LOG="logs/cost_$(date +%Y%m%d_%H%M%S).log"
MODELS_ARG=""
if [ "$#" -gt 0 ]; then MODELS_ARG="--models $*"; fi
echo "Pemakaian GPU saat ini (pastikan tidak ada proses lain yang berat):"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
CUDA_VISIBLE_DEVICES=$GPU nohup python -u cost_5090.py $MODELS_ARG > "$LOG" 2>&1 &
echo "Berjalan di latar belakang dengan PID $!"
echo "Pantau progres dengan:  tail -f $(pwd)/$LOG"
