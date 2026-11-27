#!/usr/bin/env bash
# Start llama-server for a GGUF + mmproj, run ChartQA accuracy + latency, stop the server.
# usage: eval/eval_gguf.sh <gpu> <port> <model.gguf> <mmproj.gguf> <tag> [extra llama-server args...]
set -euo pipefail
GPU=$1; PORT=$2; MODEL=$3; MMPROJ=$4; TAG=$5; shift 5
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
BIN=third_party/llama.cpp/build/bin
LOG=results/logs/llama-$TAG.log; mkdir -p results/logs
NP=8
CUDA_VISIBLE_DEVICES=$GPU $BIN/llama-server -m "$MODEL" --mmproj "$MMPROJ" --port "$PORT" \
  -ngl 99 --jinja -np $NP -c $((NP * 4096)) --temp 0 "$@" > "$LOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do
  curl -s --noproxy '*' "localhost:$PORT/health" | grep -q ok && break
  kill -0 $SERVER 2>/dev/null || { echo "server died, see $LOG"; exit 1; }
  sleep 3
done
source .venv-serve/bin/activate
URL=http://localhost:$PORT/v1
python eval/chartqa.py --base-url $URL --model m --tag "$TAG" --concurrency $NP
python eval/chartqa.py --base-url $URL --model m --tag "$TAG-lat" --limit 50 --concurrency 1
