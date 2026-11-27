"""ChartQA relaxed accuracy. Standard library only, so training plugins can import it."""

from __future__ import annotations

import math
import re


def _to_float(s: str) -> float | None:
    s = s.strip().replace(",", "").replace("$", "")
    s = s.rstrip("%").strip()
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def normalize(ans: str) -> str:
    ans = ans.strip()
    if "</think>" in ans:  # thinking mode: the template may omit the opening <think>
        ans = ans.rsplit("</think>", 1)[1]
    elif "<think>" in ans:  # truncated inside the reasoning: no answer
        return ""
    ans = ans.strip().strip(".").strip()
    return ans.strip("*").strip()


def relaxed_correct(pred: str, target: str, tol: float = 0.05) -> bool:
    """ChartQA relaxed accuracy: numbers within 5% relative error, else exact match."""
    pred, target = normalize(pred), target.strip()
    p, t = _to_float(pred), _to_float(target)
    if p is not None and t is not None:
        if t == 0:
            return p == 0
        return abs(p - t) / abs(t) <= tol
    return pred.lower() == target.lower()
