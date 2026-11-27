#!/usr/bin/env bash
# 1) eval 0.8B SFT Q4_K_M (GPU 0)  2) 2B full SFT on GPU 0,1 (ZeRO-3) + eval
set -uo pipefail
cd "$(dirname "$0")/.."
G=models/gguf
eval/eval_gguf.sh 0 8020 $G/qwen35-0.8b-sft-gt-Q4_K_M.gguf $G/mmproj-qwen35-0.8b-sft-gt-f16.gguf 0.8b-sft-gt-q4km-3090
echo "STEP1 DONE"
distill/sft.sh 0,1 2B gt > /dev/null 2>&1
CK=$(ls -d ckpt/sft-2b-gt/v*/checkpoint-* | sort -V | tail -1)
echo "checkpoint: $CK"
eval/eval_vllm.sh 0 8010 "$CK" 2b-sft-gt-3090
echo "CHAIN DONE"
