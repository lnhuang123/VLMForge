"""ChartQA evaluation against any OpenAI-compatible endpoint (vLLM, llama-server).

The same script, prompt, image resizing and scoring are used for every backend and
precision format, so rows in the Pareto table are directly comparable.

Accuracy run (concurrent):
    python eval/chartqa.py --base-url http://localhost:8000/v1 --model qwen35-2b \
        --tag 2b-bf16-3090 --concurrency 32
Latency run (sequential, fixed 50 charts):
    python eval/chartqa.py ... --tag 2b-bf16-3090-lat --limit 50 --concurrency 1

Results: results/chartqa/<tag>.jsonl (one line per question, resumable)
         results/chartqa/<tag>.summary.json
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import math
import statistics
import sys
import time
from pathlib import Path

import pandas as pd
from openai import AsyncOpenAI, DefaultAsyncHttpxClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ChartQA" / "data"
PROMPT = "{query}\nAnswer the question using a single word or phrase."


# scoring lives in eval/metric.py (shared with the GRPO reward)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from metric import normalize, relaxed_correct  # noqa: E402,F401


# ---------------------------------------------------------------- data

def load_split(split: str) -> pd.DataFrame:
    files = sorted(DATA.glob(f"{split}-*.parquet"))
    if not files:
        raise SystemExit(f"no parquet for split {split!r} in {DATA}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["qid"] = range(len(df))
    return df


def encode_image(raw: bytes, max_pixels: int | None) -> tuple[str, tuple[int, int]]:
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    if max_pixels and img.width * img.height > max_pixels:
        s = math.sqrt(max_pixels / (img.width * img.height))
        img = img.resize((max(28, int(img.width * s)), max(28, int(img.height * s))),
                         Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode(), img.size


# ---------------------------------------------------------------- inference

async def ask(client, args, row) -> dict:
    b64, size = encode_image(row.image["bytes"], args.max_pixels)
    messages = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        {"type": "text", "text": PROMPT.format(query=row.query)},
    ]}]
    extra = {} if args.thinking else {"chat_template_kwargs": {"enable_thinking": False}}
    if args.decode_bench:
        # fixed-length generation so decode tok/s is measured over many tokens
        extra["ignore_eos"] = True
    t0 = time.perf_counter()
    t_first = None
    text, usage = [], None
    stream = await client.chat.completions.create(
        model=args.model, messages=messages, temperature=0, max_tokens=args.max_tokens,
        stream=True, stream_options={"include_usage": True}, extra_body=extra)
    async for chunk in stream:
        if chunk.usage:
            usage = chunk.usage
        if chunk.choices and chunk.choices[0].delta.content:
            if t_first is None:
                t_first = time.perf_counter()
            text.append(chunk.choices[0].delta.content)
    t_end = time.perf_counter()
    pred = "".join(text)
    labels = [str(x) for x in row.label]
    n_out = usage.completion_tokens if usage else None
    ttft = (t_first - t0) if t_first else None
    decode = None
    if t_first and n_out and n_out > 1 and t_end > t_first:
        decode = (n_out - 1) / (t_end - t_first)
    return {
        "qid": int(row.qid), "split": "human" if row.human_or_machine == 0 else "augmented",
        "query": row.query, "label": labels, "pred": pred,
        "correct": any(relaxed_correct(pred, l) for l in labels),
        "image_size": list(size),
        "prompt_tokens": usage.prompt_tokens if usage else None,
        "completion_tokens": n_out,
        "ttft_ms": ttft * 1000 if ttft else None, "decode_tok_s": decode,
        "total_ms": (t_end - t0) * 1000,
    }


async def run(args):
    out = ROOT / "results" / "chartqa" / f"{args.tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["qid"] for l in out.open() if l.strip()}
    df = load_split(args.split)
    if args.subset != "all":
        df = df[df.human_or_machine == (0 if args.subset == "human" else 1)]
    if args.limit:
        df = df.iloc[: args.limit]
    todo = [r for r in df.itertuples() if r.qid not in done]
    print(f"{len(df)} questions, {len(done)} already done, {len(todo)} to run -> {out}")

    # trust_env=False: local endpoints must not go through the shell's HTTP/SOCKS proxy
    client = AsyncOpenAI(base_url=args.base_url, api_key="x", timeout=600,
                         http_client=DefaultAsyncHttpxClient(trust_env=False))
    sem = asyncio.Semaphore(args.concurrency)
    n = 0

    async def worker(row):
        nonlocal n
        async with sem:
            for attempt in range(3):
                try:
                    return await ask(client, args, row)
                except Exception as e:  # noqa: BLE001 - retry transient server errors
                    if attempt == 2:
                        print(f"qid {row.qid} failed: {e}")
                        return None
                    await asyncio.sleep(2 ** attempt)

    with out.open("a") as f:
        for coro in asyncio.as_completed([worker(r) for r in todo]):
            rec = await coro
            if rec is None:
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            if n % 100 == 0:
                print(f"  {n}/{len(todo)}")

    summarize(out, args)


def summarize(path: Path, args) -> dict:
    recs = [json.loads(l) for l in path.open() if l.strip()]
    if args.limit:
        recs = [r for r in recs if r["qid"] < args.limit]
    if args.subset != "all":
        recs = [r for r in recs if r["split"] == args.subset]

    def acc(rs):
        return round(100 * sum(r["correct"] for r in rs) / len(rs), 2) if rs else None

    def med(key):
        v = [r[key] for r in recs if r.get(key)]
        return round(statistics.median(v), 1) if v else None

    s = {
        "tag": args.tag, "model": args.model, "base_url": args.base_url,
        "max_pixels": args.max_pixels, "thinking": args.thinking,
        "concurrency": args.concurrency, "n": len(recs),
        "relaxed_acc": acc(recs),
        "acc_human": acc([r for r in recs if r["split"] == "human"]),
        "acc_augmented": acc([r for r in recs if r["split"] == "augmented"]),
        "median_ttft_ms": med("ttft_ms"), "median_decode_tok_s": med("decode_tok_s"),
        "median_prompt_tokens": med("prompt_tokens"),
        "note": "latency only meaningful when concurrency == 1",
    }
    path.with_suffix(".summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model", required=True, help="served model name")
    p.add_argument("--tag", required=True, help="result file name, e.g. 2b-w4a16-3090")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=0, help="first N questions only")
    p.add_argument("--subset", choices=["all", "human", "augmented"], default="all")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--max-pixels", type=int, default=None,
                   help="client-side resize cap (w*h); same input for every backend")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--thinking", action="store_true", help="enable thinking mode")
    p.add_argument("--decode-bench", action="store_true",
                   help="ignore EOS and generate --max-tokens tokens (speed only; accuracy is meaningless)")
    args = p.parse_args()
    if args.decode_bench and args.max_tokens == 64:
        args.max_tokens = 256
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
