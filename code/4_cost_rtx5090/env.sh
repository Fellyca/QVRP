# Dipanggil dengan:  source env.sh
# Semua cache, file sementara, dan environment Python disimpan di dalam folder qvrp ini saja,
# supaya tidak ada yang tertulis di luar ~/felly (home server dipakai bersama).
export QVRP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export XDG_CACHE_HOME="$QVRP_DIR/.cache"
export HF_HOME="$QVRP_DIR/.cache/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1
export PIP_CACHE_DIR="$QVRP_DIR/.cache/pip"
export TORCH_HOME="$QVRP_DIR/.cache/torch"
export TRITON_CACHE_DIR="$QVRP_DIR/.cache/triton"
export CUDA_CACHE_PATH="$QVRP_DIR/.cache/nv"
export MPLCONFIGDIR="$QVRP_DIR/.cache/matplotlib"
export TMPDIR="$QVRP_DIR/tmp"
export PYTHONNOUSERSITE=1
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" "$PIP_CACHE_DIR" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR" "$TMPDIR"
# Token Hugging Face disimpan di file milik sendiri (bukan lewat huggingface-cli login).
if [ -f "$QVRP_DIR/.hf_token" ]; then
    export HF_TOKEN="$(tr -d '[:space:]' < "$QVRP_DIR/.hf_token")"
fi
if [ -d "$QVRP_DIR/.venv" ]; then
    source "$QVRP_DIR/.venv/bin/activate"
fi
