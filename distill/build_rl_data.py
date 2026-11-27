"""Prompt-only dataset for GRPO / on-policy distillation (ChartQA train).

    python3 distill/build_rl_data.py [--n 4000]

Writes data/sft/rl.jsonl: user turn only, image path, and `solution` (JSON list of labels,
used by the GRPO reward; ignored by GKD). Sampled 2:1 human:augmented, because the
remaining gap to the 9B teacher is almost entirely on human-written questions.
Requires data/sft/gt.jsonl (distill/build_sft_data.py) for image paths.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SFT = ROOT / "data" / "sft"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=4000)
    p.add_argument("--seed", type=int, default=1)  # differs from SFT shuffles on purpose
    args = p.parse_args()

    rows = [json.loads(l) for l in (SFT / "gt.jsonl").open()]
    random.seed(args.seed)
    human = [r for r in rows if r["split"] == "human"]
    aug = [r for r in rows if r["split"] == "augmented"]
    nh = min(len(human), args.n * 2 // 3)
    picked = random.sample(human, nh) + random.sample(aug, args.n - nh)
    random.shuffle(picked)

    with (SFT / "rl.jsonl").open("w") as f:
        for r in picked:
            user = r["messages"][0]
            f.write(json.dumps({"messages": [user], "images": r["images"],
                                "solution": json.dumps([r["messages"][1]["content"]]),
                                "split": r["split"]}, ensure_ascii=False) + "\n")
    print(f"wrote {SFT / 'rl.jsonl'}: {nh} human + {args.n - nh} augmented")


if __name__ == "__main__":
    main()
