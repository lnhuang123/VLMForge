#!/usr/bin/env bash
# After the 2B SFT chain: two 0.8B GRPO runs in parallel, then eval each.
#   GPU 0: from the SFT checkpoint   GPU 1: from the base model (RL only)
set -uo pipefail
cd "$(dirname "$0")/.."
until grep -q "TRAIN+EVAL DONE" results/logs/sft2b-chain.log 2>/dev/null; do
  pgrep -f bench/sft2b.sh >/dev/null || break
  sleep 60
done
SFT=$(ls -d ckpt/sft-0.8b-gt/v*/checkpoint-* | sort -V | tail -1)
run() {  # gpu init name port
  distill/grpo.sh $1 "$2" $3 --max_steps 500 --save_strategy steps --save_steps 500 > /dev/null 2>&1
  CK=$(ls -d ckpt/$3/v*/checkpoint-* 2>/dev/null | sort -V | tail -1)
  echo "$3 checkpoint: $CK"
  [ -n "$CK" ] && eval/eval_vllm.sh $1 $4 "$CK" 0.8b-$3-3090
}
run 0 "$SFT" grpo-from-sft 8010 &
run 1 models/Qwen3.5-0.8B grpo-from-base 8011 &
wait
echo "GRPO DONE"
