#!/usr/bin/env bash
# Membuat environment Python di folder ini (.venv) dan memasang paket yang dibutuhkan.
# Jalankan sekali dari dalam folder qvrp:  bash setup.sh
set -euo pipefail
cd "$(dirname "$0")"
source env.sh

PY=${PYTHON:-python3}
echo "Python yang dipakai: $($PY --version) ($(command -v $PY))"
if [ ! -d .venv ]; then
    if ! $PY -m venv .venv; then
        # Beberapa image Docker tidak menyertakan modul venv.
        rm -rf .venv
        apt-get update -qq && apt-get install -y -qq python3-venv
        $PY -m venv .venv
    fi
fi
source .venv/bin/activate
python -m pip install --upgrade pip wheel

# RTX 5090 (Blackwell, sm_120) butuh PyTorch dengan CUDA 12.8 atau lebih baru.
python -m pip install "torch>=2.7" torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install "transformers>=4.56,<5" "accelerate>=1.0" "bitsandbytes>=0.46" \
    "huggingface_hub>=0.34" nvidia-ml-py pandas numpy sentencepiece protobuf pillow

python - <<'EOF'
import torch, transformers, bitsandbytes
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| transformers", transformers.__version__,
      "| bitsandbytes", bitsandbytes.__version__)
assert torch.cuda.is_available(), "GPU tidak terdeteksi"
print("GPU:", torch.cuda.get_device_name(0), "| compute capability", torch.cuda.get_device_capability(0))
x = torch.randn(256, 256, device="cuda", dtype=torch.float16)
print("uji matmul di GPU OK:", float((x @ x).float().abs().mean()) > 0)
EOF
echo "Setup selesai. Semua paket ada di $(pwd)/.venv dan semua cache di $(pwd)/.cache"
