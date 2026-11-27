"""ms-swift plugin: ChartQA relaxed-accuracy reward for GRPO.

Loaded with `--external_plugins distill/plugin.py --reward_funcs chartqa_acc`.
The dataset column `solution` (JSON list of acceptable answers) arrives as a kwarg.
Scoring is the exact function used for evaluation (eval/chartqa.py:relaxed_correct),
so the training reward and the reported metric cannot drift apart.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from metric import relaxed_correct  # noqa: E402

from swift.rewards import ORM, orms  # noqa: E402


class ChartQAAccuracy(ORM):
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        out = []
        for c, sol in zip(completions, solution):
            labels = json.loads(sol) if isinstance(sol, str) else list(sol)
            out.append(1.0 if any(relaxed_correct(c, str(l)) for l in labels) else 0.0)
        return out


orms["chartqa_acc"] = ChartQAAccuracy
