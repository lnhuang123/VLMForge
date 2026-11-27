#!/usr/bin/env bash
# Control: unquantized F16 GGUF through llama.cpp, to separate engine/template effects
# from quantization effects in the Q4_K_M rows. Waits for the resolution ablation to finish.
# usage: bench/gguf_f16_control.sh <gpu>
set -uo pipefail
GPU=$1
cd "$(dirname "$0")/.."
until grep -q "ABL DONE" results/logs/abl.log 2>/dev/null; do sleep 60; done
G=models/gguf
for s in 2b 0.8b; do
  eval/eval_gguf.sh $GPU 8070 $G/qwen35-$s-f16.gguf $G/mmproj-qwen35-$s-f16.gguf $s-ggufF16-3090
done
echo F16 DONE
