#!/usr/bin/env bash
# Full-parameter SFT of a Qwen3.5 student on ChartQA train with ms-swift (vision encoder frozen).
# usage: distill/sft.sh <gpus> <size: 0.8B|2B> <data: gt|teacher> [extra swift args...]
#   <gpus> is one id ("0") or a comma list ("0,1"); with several GPUs, DeepSpeed ZeRO-3 is used
#   and per-device batch x grad-accum x n_gpu is kept at 32.
# output: ckpt/sft-<size>-<data>/  (final weights in the last checkpoint-* dir)
set -euo pipefail
GPU=$1; SIZE=$2; DATA=$3; shift 3
cd "$(dirname "$0")/.."
# DeepSpeed (cpu_adam) and vLLM JIT-compile ops with ninja from the venv
export PATH=$PWD/.venv-train/bin:$PATH
s=$(echo "$SIZE" | tr 'A-Z' 'a-z')
OUT=ckpt/sft-$s-$DATA
mkdir -p "$OUT" results/logs

NGPU=$(echo "$GPU" | tr ',' '\n' | wc -l)
# effective batch = BS x ACC x NGPU = 32. Multi-GPU (2B on 24 GB cards) needs BS=2 to fit.
BS=4; DS=()
if [ "$NGPU" -gt 1 ]; then BS=2; DS=(--deepspeed ${ZERO:-zero3_offload}); fi  # plain zero3 OOMs for 2B on 24 GB
ACC=$((32 / BS / NGPU))
CUDA_VISIBLE_DEVICES=$GPU NPROC_PER_NODE=$NGPU .venv-train/bin/swift sft \
  --model models/Qwen3.5-$SIZE \
  --dataset data/sft/$DATA.jsonl \
  --tuner_type full \
  --freeze_vit true --freeze_aligner false \
  --torch_dtype bfloat16 \
  --attn_impl flash_attn \
  --num_train_epochs 1 \
  --per_device_train_batch_size $BS \
  --gradient_accumulation_steps $ACC --padding_free true "${DS[@]}" \
  --learning_rate 1e-5 \
  --lr_scheduler_type cosine --warmup_ratio 0.03 \
  --weight_decay 0.0 \
  --max_length 2048 \
  --gradient_checkpointing true \
  --split_dataset_ratio 0 \
  --save_strategy epoch --save_only_model true --save_total_limit 1 \
  --logging_steps 10 \
  --dataloader_num_workers 4 --dataset_num_proc 8 \
  --seed 42 \
  --output_dir "$OUT" \
  "$@" 2>&1 | tee "results/logs/sft-$s-$DATA.log"
