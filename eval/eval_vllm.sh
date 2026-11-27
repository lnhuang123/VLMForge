#!/usr/bin/env bash
# Start a vLLM server for one model, run ChartQA accuracy + latency, stop the server.
# usage: eval/eval_vllm.sh <gpu> <port> <model_dir> <tag> [extra vllm args...]
set -euo pipefail
GPU=$1; PORT=$2; MODEL=$3; TAG=$4; shift 4
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
source .venv-serve/bin/activate
LOG=results/logs/vllm-$TAG.log; mkdir -p results/logs
CUDA_VISIBLE_DEVICES=$GPU vllm serve "$MODEL" --served-model-name m --port "$PORT" \
  --max-model-len 8192 --limit-mm-per-prompt '{"image":1}' --gpu-memory-utilization 0.85 "$@" \
  > "$LOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do
  curl -s --noproxy '*' "localhost:$PORT/v1/models" >/dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "server died, see $LOG"; exit 1; }
  sleep 5
done
URL=http://localhost:$PORT/v1
python eval/chartqa.py --base-url $URL --model m --tag "$TAG" --concurrency 32
python eval/chartqa.py --base-url $URL --model m --tag "$TAG-lat" --limit 50 --concurrency 1
grep "Model loading took" "$LOG" | tail -1 > "results/chartqa/$TAG.mem.txt" || true
