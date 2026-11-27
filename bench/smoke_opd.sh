#!/usr/bin/env bash
# OPD 3-step smoke test once chain_1127b (2B SFT) has finished.
set -uo pipefail
cd "$(dirname "$0")/.."
until grep -q "CHAIN DONE" results/logs/chain_1127b.log 2>/dev/null; do sleep 60; done
INIT=$(ls -d ckpt/sft-0.8b-gt/v*/checkpoint-* | sort -V | tail -1)
timeout 3000 distill/opd.sh 0 1 "$INIT" smoke-opd --max_steps 3 --save_strategy no > /dev/null 2>&1
echo "OPD smoke exit=$?"
