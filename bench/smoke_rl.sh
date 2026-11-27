#!/usr/bin/env bash
# After chain_1127 finishes: 3-step smoke tests of GRPO (GPU 0) and OPD (student GPU 0, teacher GPU 1).
set -uo pipefail
cd "$(dirname "$0")/.."
until grep -q "CHAIN DONE" results/logs/chain_1127.log 2>/dev/null; do
  pgrep -f chain_1127.sh >/dev/null || { echo "chain exited without CHAIN DONE"; break; }
  sleep 60
done
INIT=$(ls -d ckpt/sft-0.8b-gt/v*/checkpoint-* | sort -V | tail -1)
timeout 2400 distill/grpo.sh 0 "$INIT" smoke-grpo --max_steps 3 --save_strategy no > /dev/null 2>&1
echo "GRPO exit=$?"
timeout 3000 distill/opd.sh 0 1 "$INIT" smoke-opd --max_steps 3 --save_strategy no > /dev/null 2>&1
echo "OPD exit=$?"
echo "SMOKE DONE"
