"""Build ms-swift SFT datasets from ChartQA train.

    .venv-serve/bin/python distill/build_sft_data.py

Writes (images exported once to data/ChartQA/train_images/<qid>.png):
  data/sft/gt.jsonl         ground-truth answers, all 28,299 questions        (control)
  data/sft/teacher.jsonl    9B short answers, only where the teacher is right  (rejection-sampled distillation)
  data/sft/stats.json

Prompt is identical to eval/chartqa.py so train and test formats match.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ChartQA" / "data"
IMG = ROOT / "data" / "ChartQA" / "train_images"
OUT = ROOT / "data" / "sft"
TEACHER = ROOT / "results" / "chartqa" / "teacher-9b-train-short.jsonl"
PROMPT = "{query}\nAnswer the question using a single word or phrase."


def clean(pred: str) -> str:
    if "</think>" in pred:
        pred = pred.rsplit("</think>", 1)[1]
    return pred.strip()


def sample(img: Path, query: str, answer: str, split: str) -> dict:
    return {"messages": [{"role": "user", "content": "<image>" + PROMPT.format(query=query)},
                         {"role": "assistant", "content": answer}],
            "images": [str(img)], "split": split}


def main():
    df = pd.concat([pd.read_parquet(f) for f in sorted(DATA.glob("train-*.parquet"))], ignore_index=True)
    df["qid"] = range(len(df))  # same numbering as eval/chartqa.py load_split("train")
    IMG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    teacher = {(r := json.loads(l))["qid"]: r for l in TEACHER.open() if l.strip()}

    n_gt = n_t = 0
    with (OUT / "gt.jsonl").open("w") as fg, (OUT / "teacher.jsonl").open("w") as ft:
        for r in df.itertuples():
            p = IMG / f"{r.qid}.png"
            if not p.exists():
                p.write_bytes(r.image["bytes"])
            split = "human" if r.human_or_machine == 0 else "augmented"
            fg.write(json.dumps(sample(p, r.query, str(r.label[0]), split), ensure_ascii=False) + "\n")
            n_gt += 1
            t = teacher.get(r.qid)
            if t and t["correct"] and clean(t["pred"]):
                ft.write(json.dumps(sample(p, r.query, clean(t["pred"]), split), ensure_ascii=False) + "\n")
                n_t += 1

    differ = sum(1 for k, t in teacher.items()
                 if t["correct"] and clean(t["pred"]) != str(df.label[k][0]))
    stats = {"gt": n_gt, "teacher_kept": n_t, "teacher_total": len(teacher),
             "teacher_correct_but_text_differs_from_gt": differ}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
