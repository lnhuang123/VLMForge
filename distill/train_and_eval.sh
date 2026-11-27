#!/usr/bin/env bash
# SFT, then ChartQA eval of the final checkpoint with vLLM (same script as every other row).
# usage: distill/train_and_eval.sh <gpu> <size> <data> <port>
set -euo pipefail
GPU=$1; SIZE=$2; DATA=$3; PORT=$4
cd "$(dirname "$0")/.."
s=$(echo "$SIZE" | tr 'A-Z' 'a-z')
distill/sft.sh $GPU $SIZE $DATA > /dev/null
CK=$(ls -d ckpt/sft-$s-$DATA/v*/checkpoint-* | sort -V | tail -1)
echo "checkpoint: $CK"
eval/eval_vllm.sh $GPU $PORT "$CK" $s-sft-$DATA-3090
echo "TRAIN+EVAL DONE $s $DATA"
