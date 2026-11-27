"""Post-training quantization of Qwen3.5 small VLMs with llm-compressor (GPTQ).

Calibration uses ChartQA *train* images + question + ground-truth answer, so the
activations seen during calibration match the downstream task (never the test set).

    CUDA_VISIBLE_DEVICES=2 .venv-quant/bin/python quant/quantize.py \
        --model models/Qwen3.5-2B --scheme W4A16
Output: models/<name>-<scheme>/  (compressed-tensors, loadable by vLLM)

Kept in BF16 (following the official Qwen3.5 examples): vision encoder, lm_head,
embeddings, and the Gated-DeltaNet linear-attention blocks.
"""

from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ChartQA" / "data"
PROMPT = "{query}\nAnswer the question using a single word or phrase."  # same as eval

IGNORE = [
    "re:.*lm_head",
    "re:.*visual.*",
    "re:.*embed_tokens$",
    "re:.*linear_attn.*",
]


def calib_rows(n: int, seed: int) -> pd.DataFrame:
    df = pd.concat([pd.read_parquet(f) for f in sorted(DATA.glob("train-*.parquet"))],
                   ignore_index=True)
    # balanced human / augmented questions
    parts = [g.sample(n // 2, random_state=seed) for _, g in df.groupby("human_or_machine")]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def build_dataset(processor, rows: pd.DataFrame, max_pixels: int) -> Dataset:
    def gen():
        for r in rows.itertuples():
            img = Image.open(io.BytesIO(r.image["bytes"])).convert("RGB")
            if img.width * img.height > max_pixels:
                s = (max_pixels / (img.width * img.height)) ** 0.5
                img = img.resize((int(img.width * s), int(img.height * s)), Image.BICUBIC)
            messages = [
                {"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": PROMPT.format(query=r.query)}]},
                {"role": "assistant", "content": [{"type": "text", "text": str(r.label[0])}]},
            ]
            text = processor.apply_chat_template(messages, tokenize=False)
            enc = processor(text=[text], images=[img], padding=False)
            yield {k: v[0] if k in ("input_ids", "attention_mask") else v
                   for k, v in enc.items()}

    return Dataset.from_generator(gen)


def collate(batch):
    assert len(batch) == 1
    out = {}
    for k, v in batch[0].items():
        t = torch.tensor(v)
        out[k] = t.unsqueeze(0) if k in ("input_ids", "attention_mask") else t
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--scheme", choices=["W4A16", "W8A8"], required=True)
    p.add_argument("--n-calib", type=int, default=256)
    p.add_argument("--max-pixels", type=int, default=1024 * 1024)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    src = Path(args.model)
    dst = src.parent / f"{src.name}-{args.scheme}"
    t0 = time.time()

    model = Qwen3_5ForConditionalGeneration.from_pretrained(src, dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(src)
    ds = build_dataset(processor, calib_rows(args.n_calib, args.seed), args.max_pixels)

    # W8A8 is per-channel; vLLM rejects activation ordering for non-group strategies.
    extra = {"actorder": None} if args.scheme == "W8A8" else {}
    recipe = GPTQModifier(targets="Linear", scheme=args.scheme, ignore=IGNORE, **extra)
    oneshot(
        model=model,
        processor=processor,
        dataset=ds,
        recipe=recipe,
        max_seq_length=4096,
        num_calibration_samples=args.n_calib,
        data_collator=collate,
        sequential_targets=["Qwen3_5DecoderLayer"],
    )

    model.save_pretrained(dst, save_compressed=True)
    processor.save_pretrained(dst)
    meta = {"source": str(src), "scheme": args.scheme, "n_calib": args.n_calib,
            "calib": "ChartQA train (balanced human/augmented), question + gt answer",
            "max_pixels": args.max_pixels, "ignore": IGNORE,
            "minutes": round((time.time() - t0) / 60, 1)}
    (dst / "quant_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
