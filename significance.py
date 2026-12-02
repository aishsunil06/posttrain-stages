"""Paired significance tests between stages.

The stages are evaluated on the same 200 sentences, so the comparison is
paired and McNemar's test is the right one: it looks only at the examples the
two stages disagree on, which is far more powerful here than comparing two
proportions as if the samples were independent.

Reported because a six-point difference on 200 examples is exactly the size
where eyeballing the means is not good enough.
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from math import comb
from pathlib import Path

sys.path.insert(0, "src")
from posttrain.schema import Record, exact_object  # noqa: E402

ORDER = ["base", "sft", "dpo", "grpo", "grpo-grounded", "grpo-hot", "distil"]
out = Path("out")


def correctness(stage: str) -> dict[str, int] | None:
    f = out / f"completions_{stage}.jsonl"
    if not f.exists():
        return None
    rows = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    return {
        r["text"]: int(exact_object(r["completion"], Record(text=r["text"], **r["target"])))
        for r in rows
    }


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value over the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def main() -> int:
    stages = {s: c for s in ORDER if (c := correctness(s)) is not None}
    if len(stages) < 2:
        print("need at least two stages with completions")
        return 1

    results = []
    print(f"{'comparison':<34}{'only A':>8}{'only B':>8}{'p':>10}")
    for a, b in combinations(stages, 2):
        ca, cb = stages[a], stages[b]
        shared = set(ca) & set(cb)
        only_a = sum(1 for t in shared if ca[t] and not cb[t])
        only_b = sum(1 for t in shared if cb[t] and not ca[t])
        p = mcnemar_exact(only_a, only_b)
        results.append({
            "a": a, "b": b, "n": len(shared),
            "a_right_b_wrong": only_a, "b_right_a_wrong": only_b,
            "p_value": round(p, 6), "significant_at_05": p < 0.05,
        })
        star = " *" if p < 0.05 else ""
        print(f"{a + ' vs ' + b:<34}{only_a:>8}{only_b:>8}{p:>10.4f}{star}")

    (out / "significance.json").write_text(json.dumps(results, indent=2))
    print(f"\n* significant at p < 0.05 (exact McNemar, paired on {len(shared)} sentences)")
    print(f"wrote {out / 'significance.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
