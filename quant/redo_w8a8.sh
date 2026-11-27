#!/usr/bin/env bash
set -euo pipefail
GPU=$1; PORT=$2; SIZE=$3; s=$(echo "$SIZE" | tr 'A-Z' 'a-z')
cd "$(dirname "$0")/.."
rm -rf models/Qwen3.5-$SIZE-W8A8 results/chartqa/$s-w8a8-3090*
CUDA_VISIBLE_DEVICES=$GPU .venv-quant/bin/python quant/quantize.py --model models/Qwen3.5-$SIZE --scheme W8A8 > results/logs/quant-$s-W8A8.log 2>&1
eval/eval_vllm.sh $GPU $PORT models/Qwen3.5-$SIZE-W8A8 $s-w8a8-3090
