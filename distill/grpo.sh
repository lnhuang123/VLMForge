#!/usr/bin/env bash
# GRPO on ChartQA train prompts, reward = relaxed accuracy (distill/plugin.py). Single GPU,
# rollouts with vLLM colocated on the same card. Starts from an SFT checkpoint by default.
# usage: distill/grpo.sh <gpu> <init_model_dir> <run-name> [extra swift args...]
set -euo pipefail
GPU=$1; INIT=$2; NAME=$3; shift 3
cd "$(dirname "$0")/.."
mkdir -p ckpt/$NAME results/logs

CUDA_VISIBLE_DEVICES=$GPU NPROC_PER_NODE=1 .venv-train/bin/swift rlhf \
  --rlhf_type grpo \
  --model "$INIT" \
  --dataset data/sft/rl.jsonl \
  --external_plugins distill/plugin.py \
  --reward_funcs chartqa_acc \
  --tuner_type full --freeze_vit true --freeze_aligner false \
  --torch_dtype bfloat16 --attn_impl flash_attn \
  --use_vllm true --vllm_mode colocate --vllm_gpu_memory_utilization 0.35 \
  --vllm_max_model_len 4096 --sleep_level 1 \
  --num_generations 8 --temperature 1.0 --max_completion_length 64 \
  --per_device_train_batch_size 8 --gradient_accumulation_steps 4 \
  --learning_rate 1e-6 --warmup_ratio 0.03 --lr_scheduler_type cosine \
  --beta 0.0 --epsilon 0.2 \
  --num_train_epochs 1 \
  --gradient_checkpointing true \
  --max_length 2048 --split_dataset_ratio 0 \
  --save_strategy epoch --save_only_model true --save_total_limit 1 \
  --logging_steps 5 --log_completions true \
  --dataloader_num_workers 4 --dataset_num_proc 8 --seed 42 \
  --output_dir ckpt/$NAME \
  "$@" 2>&1 | tee results/logs/$NAME.log
