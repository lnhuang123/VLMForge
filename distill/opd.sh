#!/usr/bin/env bash
# On-policy distillation (GKD with lmbda=1): the student samples answers, the 9B teacher
# scores every student token (top-k logprobs from a separate vLLM server), the student
# minimizes the divergence. Two GPUs: teacher server on one, student training on the other.
# usage: distill/opd.sh <student_gpu> <teacher_gpu> <init_model_dir> <run-name> [extra swift args...]
set -euo pipefail
SG=$1; TG=$2; INIT=$3; NAME=$4; shift 4
cd "$(dirname "$0")/.."
mkdir -p ckpt/$NAME results/logs
TPORT=$((8100 + TG)); TOPK=20

# teacher: ms-swift's own vLLM server (`swift rollout`): the GKD client posts to its /infer/ endpoint
# and needs prompt top-k logprobs, which plain `vllm serve` does not expose there.
# 9B fits a 24 GB card only without CUDA graphs; prompt top-k logprobs materialize full-vocab
# logits for every prompt token, so keep few sequences in flight and leave headroom (0.85).
# PATH: vLLM JIT-compiles kernels with ninja from the venv.
PATH=$PWD/.venv-train/bin:$PATH CUDA_VISIBLE_DEVICES=$TG setsid .venv-train/bin/swift rollout \
  --model models/Qwen3.5-9B --infer_backend vllm --port $TPORT \
  --vllm_gpu_memory_utilization 0.85 --vllm_max_model_len 5120 --vllm_enforce_eager true \
  --vllm_max_num_seqs 4 --vllm_limit_mm_per_prompt '{"image":1}' \
  --max_logprobs $TOPK > results/logs/$NAME-teacher.log 2>&1 &
T=$!
# own process group, so the vLLM EngineCore child is killed too (it outlives a plain kill $T)
trap 'kill -- -$T 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do curl -s --noproxy '*' -o /dev/null -w '%{http_code}' localhost:$TPORT/health/ | grep -q 200 && break; sleep 5; done
export no_proxy=localhost,127.0.0.1 NO_PROXY=localhost,127.0.0.1

CUDA_VISIBLE_DEVICES=$SG NPROC_PER_NODE=1 .venv-train/bin/swift rlhf \
  --rlhf_type gkd \
  --model "$INIT" \
  --teacher_model_server http://localhost:$TPORT \
  --gkd_logits_topk $TOPK \
  --lmbda 1.0 --beta 1.0 \
  --dataset data/sft/rl.jsonl \
  --tuner_type full --freeze_vit true --freeze_aligner false \
  --torch_dtype bfloat16 --attn_impl flash_attn \
  --use_vllm true --vllm_mode colocate --vllm_gpu_memory_utilization 0.35 \
  --vllm_max_model_len 4096 --sleep_level 1 \
  --temperature 1.0 --max_completion_length 64 \
  --per_device_train_batch_size 8 --gradient_accumulation_steps 4 \
  --learning_rate 1e-6 --warmup_ratio 0.03 --lr_scheduler_type cosine \
  --num_train_epochs 1 \
  --gradient_checkpointing true \
  --max_length 2048 --split_dataset_ratio 0 \
  --save_strategy epoch --save_only_model true --save_total_limit 1 \
  --logging_steps 5 \
  --dataloader_num_workers 4 --dataset_num_proc 8 --seed 42 \
  --output_dir ckpt/$NAME \
  "$@" 2>&1 | tee results/logs/$NAME.log
