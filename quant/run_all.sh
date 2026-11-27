#!/usr/bin/env bash
# usage: quant/run_all.sh <gpu> <port> <size>   e.g. quant/run_all.sh 2 8010 0.8B
set -euo pipefail
GPU=$1; PORT=$2; SIZE=$3
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
s=$(echo "$SIZE" | tr 'A-Z' 'a-z')
for SCHEME in W4A16 W8A8; do
  CUDA_VISIBLE_DEVICES=$GPU .venv-quant/bin/python quant/quantize.py \
    --model models/Qwen3.5-$SIZE --scheme $SCHEME > results/logs/quant-$s-$SCHEME.log 2>&1
  eval/eval_vllm.sh $GPU $PORT models/Qwen3.5-$SIZE-$SCHEME "$s-$(echo $SCHEME | tr 'A-Z' 'a-z')-3090"
done
