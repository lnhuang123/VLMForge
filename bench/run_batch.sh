#!/usr/bin/env bash
# Run the pending ChartQA evals on one machine with two free GPUs.
# usage: bench/run_batch.sh <gpu_vllm> <gpu_gguf>
set -uo pipefail
GV=$1; GG=$2
cd "$(dirname "$0")/.."
free_mib() { nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits; }
for g in $GV $GG; do
  [ "$(free_mib $g)" -lt 2000 ] || { echo "GPU $g busy ($(free_mib $g) MiB), abort"; exit 1; }
done
(
  eval/eval_vllm.sh $GV 8010 models/Qwen3.5-0.8B-W8A8 0.8b-w8a8-3090
  eval/eval_vllm.sh $GV 8010 models/Qwen3.5-2B-W8A8 2b-w8a8-3090
) > results/logs/batch-vllm.log 2>&1 &
(
  G=models/gguf
  eval/eval_gguf.sh $GG 8020 $G/qwen35-0.8b-Q4_K_M.gguf $G/mmproj-qwen35-0.8b-f16.gguf 0.8b-q4km-3090
  eval/eval_gguf.sh $GG 8020 $G/qwen35-2b-Q4_K_M.gguf $G/mmproj-qwen35-2b-f16.gguf 2b-q4km-3090
) > results/logs/batch-gguf.log 2>&1 &
wait
echo BATCH DONE
