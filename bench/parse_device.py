"""Summarize on-device runs produced by run_device.sh.

    python3 bench/parse_device.py device_set/results/android-2b-t4 [more run dirs...]

For each level: accuracy on the 50 questions (and the same 50 on the 3090 for reference),
median prompt tokens, prompt time (= image encode + prefill, from llama-server timings),
wall time per request. From decode.jsonl: decode tok/s over 256 forced tokens.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
from metric import relaxed_correct  # noqa: E402

GPU_REF = {"2b": "abl-res-2b-q4km-{lvl}", "0.8b": "abl-res-0.8b-q4km-{lvl}"}


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open() if l.strip()] if p.exists() else []


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 1) if xs else None


def gpu_acc(size: str | None, lvl: str, qids: set[int]) -> float | None:
    if not size:
        return None
    p = ROOT / "results" / "chartqa" / (GPU_REF[size].format(lvl=lvl) + ".jsonl")
    rs = [r for r in load_jsonl(p) if r["qid"] in qids]
    return round(100 * sum(r["correct"] for r in rs) / len(rs), 1) if rs else None


def summarize(run: Path):
    qs = {q["qid"]: q for q in load_jsonl(run.parent.parent / "questions.jsonl")}
    size = "0.8b" if "0.8b" in run.name else "2b" if "2b" in run.name else None
    print(f"\n## {run.name}\n")
    dev = (run / "device.txt").read_text().splitlines()[:4] if (run / "device.txt").exists() else []
    for l in dev:
        print(f"    {l[:120]}")
    print("\n| 分辨率 | n | 设备精度 | 3090 同题精度 | 输入 token | prompt (ms) | 单题总耗时 (ms) | 解码 (tok/s) |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for lvl in ("native", "512", "384"):
        recs = [r for r in load_jsonl(run / f"{lvl}.jsonl") if r.get("resp")]
        if not recs:
            continue
        ok, pt, pn, wall, dec = [], [], [], [], []
        for r in recs:
            qid = int(r["file"].split(".")[0])
            ans = r["resp"]["choices"][0]["message"]["content"]
            ok.append(any(relaxed_correct(ans, l) for l in qs[qid]["label"]))
            t = r["resp"].get("timings", {})
            pt.append(t.get("prompt_ms")); pn.append(t.get("prompt_n")); wall.append(r["wall_ms"])
        acc = round(100 * sum(ok) / len(ok), 1)
        ref = gpu_acc(size, lvl, set(int(r["file"].split(".")[0]) for r in recs))
        print(f"| {lvl} | {len(recs)} | {acc} | {ref} | {med(pn)} | {med(pt)} | {med(wall)} | — |")
    d = [r["resp"]["timings"] for r in load_jsonl(run / "decode.jsonl") if r.get("resp")]
    if d:
        print(f"| decode | {len(d)} | — | — | {med([x['prompt_n'] for x in d])} | "
              f"{med([x['prompt_ms'] for x in d])} | — | {med([x['predicted_per_second'] for x in d])} "
              f"（{med([x['predicted_n'] for x in d])} tokens） |")
    th = run / "thermal.txt"
    if th.exists():
        print("\n温度记录：" + "；".join(th.read_text().split("\n")).strip("；"))


if __name__ == "__main__":
    for a in sys.argv[1:]:
        summarize(Path(a))
