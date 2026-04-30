#!/bin/bash
# Train Qwen3.5 VLM Eagle3 with SGLang async inference (single-node).
#
# Defaults to Qwen/Qwen3.5-9B (dense, multimodal) — the validated baseline.
# To target a Qwen3.5 MoE variant (35B-A3B, 397B-A17B), pass a sized-up config:
#   ./examples/qwen3_5-vlm-single-node/run.sh configs/sglang_qwen3_5_vlm.yaml \
#       model.target_model_path=Qwen/Qwen3.5-35B-A3B inference.sglang.tp_size=4
#
# GPU allocation (default: 4 GPUs total, but only 3 used):
#   - 1 GPU  for inference (TP=1, full model copy)
#   - 2 GPUs for training (FSDP/DP)
#
# Usage:
#   ./examples/qwen3_5-vlm-single-node/run.sh [CONFIG_FILE] [EXTRA_ARGS...]

set -euo pipefail
set -x

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
ROOT_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
export TORCHINDUCTOR_CACHE_DIR="$ROOT_DIR/cache/compiled_kernels"
export TORCHSPEC_LOG_LEVEL=INFO

CONFIG_FILE="${1:-$ROOT_DIR/configs/sglang_qwen3_5_vlm.yaml}"
if [[ -f "$CONFIG_FILE" ]]; then
    shift 1 || true
elif [[ -f "$ROOT_DIR/$CONFIG_FILE" ]]; then
    CONFIG_FILE="$ROOT_DIR/$CONFIG_FILE"
    shift 1 || true
else
    CONFIG_FILE="$ROOT_DIR/configs/sglang_qwen3_5_vlm.yaml"
fi

IFS=',' read -ra GPU_ARRAY <<< "$CUDA_VISIBLE_DEVICES"
TOTAL_GPUS=${#GPU_ARRAY[@]}

TRAIN_GPUS=2
INFERENCE_GPUS=1

LOCAL_IP=$(python3 -c "import socket; s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(('8.8.8.8', 80)); print(s.getsockname()[0]); s.close()")

echo "=============================================="
echo "Train Qwen3.5 VLM Eagle3 (SGLang async inference)"
echo "=============================================="
echo "Config: $CONFIG_FILE"
echo "Total GPUs: $TOTAL_GPUS (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"
echo "  - Training GPUs: $TRAIN_GPUS (FSDP/DP)"
echo "  - Inference GPUs: $INFERENCE_GPUS (TP=$INFERENCE_GPUS, full model per engine)"
echo "Local IP: $LOCAL_IP"
echo "Extra args: $*"
echo "=============================================="

python3 -m torchspec.train_entry \
    --config "$CONFIG_FILE" \
    training.training_num_gpus_per_node="$TRAIN_GPUS" \
    inference.inference_num_gpus="$INFERENCE_GPUS" \
    inference.inference_num_gpus_per_engine="$INFERENCE_GPUS" \
    inference.inference_num_gpus_per_node="$TOTAL_GPUS" \
    inference.sglang.tp_size="$INFERENCE_GPUS" \
    "$@"

echo "=============================================="
echo "Training completed!"
echo "=============================================="
