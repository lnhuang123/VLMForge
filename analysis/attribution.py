"""Ablation 3: what kind of questions does quantization break?

For each quantized format, compare against BF16 of the same size on the same 2500
ChartQA test questions and classify every error with a rule-based heuristic:

  format     answer is numerically/semantically right but scored wrong
             (x100 / /100 scale, unit or extra words, label contained in a longer answer)
  reasoning  question needs arithmetic or comparison (difference, sum, average, ratio, ...)
  retrieval  question asks to read a value / label directly off the chart

The rules are a first pass; a random sample of quantization-induced errors is written to
CSV for manual checking (column `manual` left blank).

    python3 analysis/attribution.py
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "chartqa"
OUT = ROOT / "analysis"

PAIRS = {  # (baseline, quantized)
    "2B W8A8": ("2b-bf16-3090", "2b-w8a8-3090"),
    "2B W4A16": ("2b-bf16-3090", "2b-w4a16-3090"),
    "2B Q4_K_M": ("2b-bf16-3090", "2b-q4km-3090"),
    "0.8B W8A8": ("0.8b-bf16-3090", "0.8b-w8a8-3090"),
    "0.8B W4A16": ("0.8b-bf16-3090", "0.8b-w4a16-3090"),
    "0.8B Q4_K_M": ("0.8b-bf16-3090", "0.8b-q4km-3090"),
}

REASONING = re.compile(
    r"\b(difference|differ|sum|total|add|average|mean|median|ratio|times|percent(age)? change|"
    r"gap|product|subtract|minus|plus|combined|increase|decrease|more than|less than|"
    r"higher than|lower than|greater|exceed|how many (bars|lines|colors|categories|years|countries)|"
    r"sum of|divide|multiply|twice|half|third|quarter|fraction|equal|same as|mode|rank|"
    r"highest and|lowest and|larger|smaller|bigger)\b",
    re.I,
)


def num(s: str) -> float | None:
    s = s.strip().replace(",", "").replace("$", "").rstrip("%").strip().rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def clean(pred: str) -> str:
    if "</think>" in pred:
        pred = pred.rsplit("</think>", 1)[1]
    return pred.strip().strip("*").strip().rstrip(".").strip()


def is_format_error(pred: str, label: str) -> bool:
    p, t = num(pred), num(label)
    if p is not None and t is not None and t != 0:
        for k in (100, 0.01, 1000, 0.001):
            if abs(p * k - t) / abs(t) <= 0.05:
                return True
        return False
    if t is not None and p is None:
        # e.g. "14 items", "about 14", "14 million"
        m = re.search(r"-?\d[\d,]*\.?\d*", pred)
        return bool(m) and num(m.group()) is not None and abs(num(m.group()) - t) <= 0.05 * abs(t or 1)
    pl, tl = pred.lower(), label.lower()
    return tl != pl and (tl in pl or pl in tl) and min(len(tl), len(pl)) >= 2


def classify(rec: dict) -> str:
    pred, label = clean(rec["pred"]), str(rec["label"][0])
    if is_format_error(pred, label):
        return "format"
    return "reasoning" if REASONING.search(rec["query"]) else "retrieval"


def load(tag: str) -> dict[int, dict]:
    return {(r := json.loads(l))["qid"]: r for l in (RES / f"{tag}.jsonl").open() if l.strip()}


def pct(c: Counter, k: str) -> str:
    n = sum(c.values())
    return f"{c[k]} ({100 * c[k] / n:.0f}%)" if n else "0"


def main():
    random.seed(0)
    lines = ["# 消融 3：量化掉点归因（规则初分）", "",
             "规则：`format` = 答案对但格式/量纲不符（×100、带单位、多余词）；"
             "`reasoning` = 题目要计算或比较；`retrieval` = 直接读数或读标签。"
             "详见 `analysis/attribution.py`。人工复核样本：`analysis/attribution_sample.csv`。", "",
             "## 量化新增的错题（BF16 对、量化后错）", "",
             "| 格式 | 新错 | 新对 | 净掉题 | format | reasoning | retrieval | 新错中 human 占比 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    base_rows = []
    sample = []
    for name, (b, q) in PAIRS.items():
        B, Q = load(b), load(q)
        broke = [Q[k] for k in B if B[k]["correct"] and not Q[k]["correct"]]
        fixed = [k for k in B if not B[k]["correct"] and Q[k]["correct"]]
        c = Counter(classify(r) for r in broke)
        human = sum(r["split"] == "human" for r in broke)
        lines.append(f"| {name} | {len(broke)} | {len(fixed)} | {len(broke) - len(fixed)} | "
                     f"{pct(c, 'format')} | {pct(c, 'reasoning')} | {pct(c, 'retrieval')} | "
                     f"{100 * human / max(1, len(broke)):.0f}% |")
        if name in ("2B W4A16", "2B Q4_K_M"):
            for r in random.sample(broke, min(50, len(broke))):
                sample.append({"format": name, "qid": r["qid"], "split": r["split"],
                               "query": r["query"], "label": r["label"][0],
                               "bf16_pred": clean(B[r["qid"]]["pred"]), "quant_pred": clean(r["pred"]),
                               "auto": classify(r), "manual": ""})
        if b not in [x[0] for x in base_rows]:
            errs = [r for r in B.values() if not r["correct"]]
            base_rows.append((b, Counter(classify(r) for r in errs), len(errs)))

    lines += ["", "## 对照：BF16 本身的全部错题", "",
              "| 模型 | 错题数 | format | reasoning | retrieval |", "| --- | --- | --- | --- | --- |"]
    for b, c, n in base_rows:
        lines.append(f"| {b} | {n} | {pct(c, 'format')} | {pct(c, 'reasoning')} | {pct(c, 'retrieval')} |")

    lines += ["", "## 题型分布（全部 2500 题，供参考）", ""]
    allq = load("2b-bf16-3090").values()
    c = Counter("reasoning" if REASONING.search(r["query"]) else "retrieval" for r in allq)
    lines.append(f"reasoning 题 {c['reasoning']}，retrieval 题 {c['retrieval']}。")

    # per-item rates: does quantization hit reasoning questions harder than the model's own weakness predicts?
    lines += ["", "## 按题型的出错率（每类题中有多少比例出错）", "",
              "| 格式 | reasoning：BF16 错误率 | reasoning：量化新错率 | retrieval：BF16 错误率 | retrieval：量化新错率 | 新错率之比（R/T）| BF16 错误率之比 |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, (b, q) in PAIRS.items():
        B, Q = load(b), load(q)
        typ = {k: ("reasoning" if REASONING.search(r["query"]) else "retrieval") for k, r in B.items()}
        n = Counter(typ.values())
        be = Counter(typ[k] for k in B if not B[k]["correct"])
        ne = Counter(typ[k] for k in B if B[k]["correct"] and not Q[k]["correct"])
        r = lambda c, t: 100 * c[t] / n[t]
        lines.append(f"| {name} | {r(be,'reasoning'):.1f}% | {r(ne,'reasoning'):.1f}% | {r(be,'retrieval'):.1f}% | "
                     f"{r(ne,'retrieval'):.1f}% | {r(ne,'reasoning')/max(r(ne,'retrieval'),1e-9):.1f}× | "
                     f"{r(be,'reasoning')/r(be,'retrieval'):.1f}× |")

    lines += ["", "## 结论（2026-11-26，规则初分，待人工复核）", "",
              "1. **量化没有专门伤推理题。** 量化后变错的题里推理题占 55–62%，看起来很多；"
              "但 BF16 自己的错题里推理题也占 57%。按每题算，推理题被量化弄错的概率是读数题的 3 倍左右，"
              "和 BF16 本身两类题错误率的比值（3.1 倍）几乎一样。也就是说，量化弄错的是模型本来就没把握的边缘题，"
              "并没有改变出错的结构。",
              "2. **掉点集中在人工题**：量化后变错的题有 74–86% 来自 human 子集，而 human 只占全部题目的一半。",
              "3. **W8A8 是净零**：新错和新对的题数相当（2B：22 对 28），说明这只是噪声。",
              "4. **2B Q4_K_M 有一种量化特有的格式错误：把百分数答成小数**（标准答案 41，模型答 0.41）。"
              "2500 题里有 12 题，重跑一遍仍是 12 题；BF16（vLLM）2 题，不量化的 GGUF F16（llama.cpp）1 题，"
              "W4A16 和 W8A8 各 1 题，0.8B Q4_K_M 0 题。F16 对照的精度也和 BF16 一样（79.80 对 79.68），"
              "所以这不是推理引擎或对话模板的问题，而是 Q4_K_M 量化把 2B 的输出格式带偏了。"
              "它占了 2B Q4_K_M 净掉题（32 题）的大约三分之一。"
              "用后处理（检测到小数且题目问百分比时乘以 100）或在提示词里要求按图上的单位作答，可以白捡回约 0.4 分。"]

    (OUT / "attribution.md").write_text("\n".join(lines) + "\n")
    with (OUT / "attribution_sample.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sample[0].keys()))
        w.writeheader()
        w.writerows(sample)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
