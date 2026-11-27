#!/usr/bin/env bash
# Offline distillation data: Qwen3.5-9B answers on ChartQA *train* (resumable).
#   1) short answers, all 28,299 questions (non-thinking, same prompt as eval)
#   2) thinking-mode answers, human subset only (7,398; where the student gap is)
# Records keep pred + correct vs. ground truth, so rejection sampling is a filter later.
# usage: distill/gen_teacher.sh <gpu>
set -uo pipefail
GPU=$1
cd "$(dirname "$0")/.."
source .venv-serve/bin/activate
PORT=$((8060 + GPU)); URL=http://localhost:$PORT/v1
# 9B fits a 24 GB card only without CUDA graphs and with a smaller batch
CUDA_VISIBLE_DEVICES=$GPU vllm serve models/Qwen3.5-9B --served-model-name m --port $PORT \
  --max-model-len 5120 --limit-mm-per-prompt '{"image":1}' --gpu-memory-utilization 0.95 \
  --enforce-eager --max-num-seqs 16 --max-num-batched-tokens 4096 > results/logs/teacher-9b.log 2>&1 &
S=$!
trap 'kill $S 2>/dev/null' EXIT
for _ in $(seq 1 120); do curl -s --noproxy '*' localhost:$PORT/v1/models >/dev/null && break; sleep 5; done
python eval/chartqa.py --base-url $URL --model m --split train --tag teacher-9b-train-short \
  --concurrency 32 > results/logs/teacher-short.log 2>&1
python eval/chartqa.py --base-url $URL --model m --split train --subset human --thinking \
  --max-tokens 3072 --tag teacher-9b-train-think --concurrency 32 > results/logs/teacher-think.log 2>&1
echo TEACHER DONE
