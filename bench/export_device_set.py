"""Export a fixed on-device test set as ready-to-send llama-server request bodies.

The device then needs only bash + curl (bench/run_device.sh): no Python, no image
processing, and no Wi-Fi in the measured path.

    python3 bench/export_device_set.py            # -> device_set/  (copy to the device)

Contents
  device_set/req/<level>/<qid>.json   ChartQA questions, level in native / 512 / 384
  device_set/req/decode/<i>.json      5 fixed-length decode requests (256 tokens, ignore_eos)
  device_set/questions.jsonl          qid, split, query, label (used by parse_device.py)
  device_set/run_device.sh            the device runner (copied from bench/)
"""

from __future__ import annotations

import base64
import io
import json
import math
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "device_set"
PROMPT = "{query}\nAnswer the question using a single word or phrase."  # same as eval
LEVELS = {"native": None, "512": 512 * 512, "384": 384 * 384}
N_PER_SPLIT = 25  # 25 human + 25 augmented


def encode(raw: bytes, max_pixels: int | None) -> str:
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    if max_pixels and img.width * img.height > max_pixels:
        s = math.sqrt(max_pixels / (img.width * img.height))
        img = img.resize((max(28, int(img.width * s)), max(28, int(img.height * s))), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def body(b64: str, text: str, max_tokens: int, ignore_eos: bool = False) -> dict:
    d = {
        "model": "m", "temperature": 0, "max_tokens": max_tokens, "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": text}]}],
    }
    if ignore_eos:
        d["ignore_eos"] = True
    return d


def main():
    df = pd.read_parquet(next((ROOT / "data/ChartQA/data").glob("test-*.parquet")))
    df["qid"] = range(len(df))
    # first N of each split: deterministic, and the same qids exist in every server-side result file
    rows = pd.concat([g.head(N_PER_SPLIT) for _, g in df.groupby("human_or_machine")])

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    with (OUT / "questions.jsonl").open("w") as f:
        for r in rows.itertuples():
            f.write(json.dumps({"qid": int(r.qid), "split": "human" if r.human_or_machine == 0 else "augmented",
                                "query": r.query, "label": [str(x) for x in r.label]}, ensure_ascii=False) + "\n")

    for level, mp in LEVELS.items():
        d = OUT / "req" / level
        d.mkdir(parents=True)
        for r in rows.itertuples():
            b = body(encode(r.image["bytes"], mp), PROMPT.format(query=r.query), 64)
            (d / f"{r.qid:04d}.json").write_text(json.dumps(b))

    d = OUT / "req" / "decode"
    d.mkdir(parents=True)
    for i, r in enumerate(rows.head(5).itertuples()):
        b = body(encode(r.image["bytes"], None), "Describe this chart in detail.", 256, ignore_eos=True)
        (d / f"{i}.json").write_text(json.dumps(b))

    shutil.copy(ROOT / "bench" / "run_device.sh", OUT / "run_device.sh")
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6
    print(f"wrote {OUT} ({len(rows)} questions x {len(LEVELS)} levels + 5 decode, {size:.0f} MB)")


if __name__ == "__main__":
    main()
