#!/usr/bin/env bash
# HF checkpoint -> GGUF F16 + mmproj F16 + Q4_K_M (llama.cpp 5220a2d). CPU only.
# usage: quant/to_gguf.sh <hf_dir> <name>     e.g. quant/to_gguf.sh ckpt/.../checkpoint-766 qwen35-0.8b-sft-gt
set -euo pipefail
SRC=$1; NAME=$2
cd "$(dirname "$0")/.."
LC=third_party/llama.cpp; O=models/gguf
.venv-serve/bin/python $LC/convert_hf_to_gguf.py "$SRC" --outtype f16 --outfile $O/$NAME-f16.gguf
.venv-serve/bin/python $LC/convert_hf_to_gguf.py "$SRC" --mmproj --outtype f16 --outfile $O/mmproj-$NAME-f16.gguf
$LC/build/bin/llama-quantize $O/$NAME-f16.gguf $O/$NAME-Q4_K_M.gguf Q4_K_M
ls -la $O/*$NAME*
