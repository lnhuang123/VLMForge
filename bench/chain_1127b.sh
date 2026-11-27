#!/usr/bin/env bash
# 1) OPD smoke (GPU 0 student, GPU 1 teacher)  2) 2B full SFT on GPU 0,1 + eval
set -uo pipefail
cd "$(dirname "$0")/.."
INIT=$(ls -d ckpt/sft-0.8b-gt/v*/checkpoint-* | sort -V | tail -1)
timeout 3000 distill/opd.sh 0 1 "$INIT" smoke-opd --max_steps 3 --save_strategy no > /dev/null 2>&1
echo "OPD smoke exit=$?"
rm -rf ckpt/sft-2b-gt
distill/sft.sh 0,1 2B gt > /dev/null 2>&1
CK=$(ls -d ckpt/sft-2b-gt/v*/checkpoint-* | sort -V | tail -1)
echo "checkpoint: $CK"
[ -n "$CK" ] && eval/eval_vllm.sh 0 8010 "$CK" 2b-sft-gt-3090
echo "CHAIN DONE"
