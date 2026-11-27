#!/usr/bin/env bash
# Ablation 1: image resolution cap (max_pixels) vs accuracy and TTFT, deployment format (Q4_K_M).
# Resizing is client-side in eval/chartqa.py, so one server per model covers every level.
# usage: bench/ablation_res.sh <gpu> <machine-tag>
set -uo pipefail
GPU=$1; M=$2
cd "$(dirname "$0")/.."
source .venv-serve/bin/activate
PORT=$((8050 + GPU)); URL=http://localhost:$PORT/v1
LEVELS="0 262144 147456 102400 65536 36864"   # native, 512^2 384^2 320^2 256^2 192^2
# native is re-run here so every TTFT on the curve is measured under the same load
for s in 2b 0.8b; do
  CUDA_VISIBLE_DEVICES=$GPU third_party/llama.cpp/build/bin/llama-server \
    -m models/gguf/qwen35-$s-Q4_K_M.gguf --mmproj models/gguf/mmproj-qwen35-$s-f16.gguf \
    --port $PORT -ngl 99 --jinja -np 8 -c 32768 --temp 0 > results/logs/abl-res-$s.log 2>&1 &
  S=$!
  for _ in $(seq 1 120); do curl -s --noproxy '*' localhost:$PORT/health | grep -q ok && break; sleep 3; done
  for mp in $LEVELS; do
    if [ "$mp" = 0 ]; then side=native; MP=""; else side=$(python3 -c "print(int($mp**0.5))"); MP="--max-pixels $mp"; fi
    T=abl-res-$s-q4km-$side
    python eval/chartqa.py --base-url $URL --model m --tag $T $MP --concurrency 8 >/dev/null
    python eval/chartqa.py --base-url $URL --model m --tag $T-$M-lat $MP --limit 50 --concurrency 1 >/dev/null
    echo "$T done"
  done
  kill $S; wait $S 2>/dev/null
done
echo ABL DONE
