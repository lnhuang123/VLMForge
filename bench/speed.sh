#!/usr/bin/env bash
# Latency for every format on ONE GPU of ONE machine, so rows are comparable.
#   TTFT:   first 50 ChartQA test questions, concurrency 1   -> <tag>-lat
#   decode: first 20 questions, 256 forced tokens (ignore_eos) -> <tag>-dec
# usage: bench/speed.sh <gpu> <machine-tag>
set -uo pipefail
GPU=$1; M=$2
cd "$(dirname "$0")/.."
source .venv-serve/bin/activate
PORT=$((8040 + GPU))
URL=http://localhost:$PORT/v1

wait_up() { for _ in $(seq 1 120); do curl -s --noproxy '*' "$1" | grep -qE 'ok|data' && return 0; kill -0 $2 2>/dev/null || return 1; sleep 3; done; return 1; }
measure() {
  python eval/chartqa.py --base-url $URL --model m --tag "$1-lat" --limit 50 --concurrency 1 >/dev/null
  python eval/chartqa.py --base-url $URL --model m --tag "$1-dec" --limit 20 --concurrency 1 --decode-bench >/dev/null
}
vllm_run() {  # model_dir tag
  CUDA_VISIBLE_DEVICES=$GPU vllm serve "$1" --served-model-name m --port $PORT --max-model-len 8192 \
    --limit-mm-per-prompt '{"image":1}' --gpu-memory-utilization 0.85 > results/logs/speed-$2.log 2>&1 &
  local S=$!; wait_up "localhost:$PORT/v1/models" $S && measure "$2" || echo "$2 failed"
  kill $S; wait $S 2>/dev/null
}
gguf_run() {  # model mmproj tag
  CUDA_VISIBLE_DEVICES=$GPU third_party/llama.cpp/build/bin/llama-server -m "$1" --mmproj "$2" \
    --port $PORT -ngl 99 --jinja -np 1 -c 8192 --temp 0 > results/logs/speed-$3.log 2>&1 &
  local S=$!; wait_up "localhost:$PORT/health" $S && measure "$3" || echo "$3 failed"
  kill $S; wait $S 2>/dev/null
}
G=models/gguf
for s in 0.8B 2B; do
  l=$(echo $s | tr 'A-Z' 'a-z')
  vllm_run models/Qwen3.5-$s        $l-bf16-$M
  vllm_run models/Qwen3.5-$s-W4A16  $l-w4a16-$M
  vllm_run models/Qwen3.5-$s-W8A8   $l-w8a8-$M
  gguf_run $G/qwen35-$l-Q4_K_M.gguf $G/mmproj-qwen35-$l-f16.gguf $l-q4km-$M
done
echo SPEED DONE
