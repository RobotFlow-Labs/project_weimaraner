#!/usr/bin/env bash
# Launch WEIMARANER training with nohup+disown (survives SSH/Claude disconnect)
# Usage: bash scripts/launch_training.sh [GPU_ID] [CONFIG]
set -euo pipefail

GPU_ID="${1:-0}"
CONFIG="${2:-configs/train_cuda.toml}"
MODULE="project_weimaraner"

ARTIFACTS="/mnt/artifacts-datai"
LOG_DIR="${ARTIFACTS}/logs/${MODULE}"
mkdir -p "${LOG_DIR}"

LOGFILE="${LOG_DIR}/train_$(date +%Y%m%d_%H%M).log"
PID_FILE="${LOG_DIR}/train.pid"

echo "=== WEIMARANER Training Launch ==="
echo "GPU:    ${GPU_ID}"
echo "Config: ${CONFIG}"
echo "Log:    ${LOGFILE}"
echo ""

# Verify GPU is free
GPU_MEM=$(nvidia-smi -i "${GPU_ID}" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || echo "0")
if [ "${GPU_MEM}" -gt 500 ]; then
    echo "WARNING: GPU ${GPU_ID} already using ${GPU_MEM}MiB VRAM!"
    echo "Check with: nvidia-smi -i ${GPU_ID}"
    echo "Aborting to avoid thrashing."
    exit 1
fi

cd "$(dirname "$0")/.."
source .venv/bin/activate 2>/dev/null || {
    echo "No .venv found. Create with: uv venv .venv && source .venv/bin/activate && uv sync"
    exit 1
}

echo "Python: $(which python)"
echo "Torch:  $(python -c 'import torch; print(torch.__version__)')"
echo ""

PYTHONPATH="" CUDA_VISIBLE_DEVICES="${GPU_ID}" \
    nohup python -m anima_weimaraner.train_loop \
        --config "${CONFIG}" \
        > "${LOGFILE}" 2>&1 &
disown

PID=$!
echo "${PID}" > "${PID_FILE}"

echo "Training started!"
echo "PID:  ${PID}"
echo "Log:  ${LOGFILE}"
echo ""
echo "Monitor with:"
echo "  tail -f ${LOGFILE}"
echo "  nvidia-smi -i ${GPU_ID} -l 5"
echo ""
echo "Stop with:"
echo "  kill ${PID}"
