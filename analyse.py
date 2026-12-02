"""Build the results table, and the evidence for why the RL stages differ.

    python analyse.py

Writes out/analysis.json and prints the tables that go into the README.
"""
from __future__ import annotations

import ast
import collections
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, "src")
from posttrain.schema import (  # noqa: E402
    FIELDS,
    Record,
    field_scores,
    grounding_reward,
    schema_reward,
)

ORDER = ["base", "sft", "dpo", "grpo", "grpo-grounded", "grpo-hot", "distil"]
out = Path("out")


def completions(stage: str) -> list[dict]:
    f = out / f"completions_{stage}.jsonl"
    return [json.loads(line) for line in f.read_text().splitlines() if line.strip()] \
        if f.exists() else []


def reward_spread(stage: str) -> dict | None:
    """How much room a reward still has on this model's own output.

    GRPO estimates its advantage from the spread of reward across completions
    of the same prompt. A reward with zero spread gives zero advantage, which
    is a property of the reward and the model, not of the algorithm.
    """
    rows = completions(stage)
    if not rows:
        return None
    sr = [schema_reward(r["completion"]) for r in rows]
    gr = [grounding_reward(r["completion"], r["text"]) for r in rows]
    return {
        "schema_mean": round(statistics.mean(sr), 4),
        "schema_stdev": round(statistics.pstdev(sr), 4),
        "schema_min": min(sr),
        "grounding_mean": round(statistics.mean(gr), 4),
        "grounding_stdev": round(statistics.pstdev(gr), 4),
        "grounding_min": min(gr),
    }


def errors_by_field(stage: str) -> dict[str, int]:
    counts: collections.Counter = collections.Counter()
    for r in completions(stage):
        rec = Record(text=r["text"], **r["target"])
        for f, ok in field_scores(r["completion"], rec).items():
            if ok == 0.0:
                counts[f] += 1
    return {f: counts.get(f, 0) for f in FIELDS}


def _trainer_lines(path: Path, key: str) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for raw in path.read_text(errors="replace").replace("\r", "\n").splitlines():
        line = raw.strip()
        if not (line.startswith("{'") and f"'{key}'" in line):
            continue
        try:
            rows.append(ast.literal_eval(line))
        except (ValueError, SyntaxError):
            continue
    return rows


def _num(d: dict, k: str) -> float | None:
    try:
        return float(d.get(k))
    except (TypeError, ValueError):
        return None


def parse_dpo_trace(path: Path) -> dict | None:
    """Recover the DPO training metrics.

    Worth extracting because they are the counter-evidence to themselves: the
    preference accuracy and the margin both say the stage succeeded, while
    logps/chosen says the model became far less likely to emit the answer it
    was being trained to prefer.
    """
    rows = _trainer_lines(path, "rewards/accuracies")
    if not rows:
        return None
    return {
        "steps": len(rows),
        "accuracy_first": _num(rows[0], "rewards/accuracies"),
        "accuracy_last": _num(rows[-1], "rewards/accuracies"),
        "margin_first": _num(rows[0], "rewards/margins"),
        "margin_last": _num(rows[-1], "rewards/margins"),
        "logps_chosen_first": _num(rows[0], "logps/chosen"),
        "logps_chosen_last": _num(rows[-1], "logps/chosen"),
        "logps_chosen_min": min(
            (v for v in (_num(r, "logps/chosen") for r in rows) if v is not None),
            default=None),
        "logps_rejected_last": _num(rows[-1], "logps/rejected"),
        "source": "parsed from pipeline.log",
    }


def parse_trace_from_log(path: Path) -> dict | None:
    """Recover reward and reward_std from the trainer lines in a run log."""
    if not path.exists():
        return None
    rows = []
    for raw in path.read_text(errors="replace").replace("\r", "\n").splitlines():
        line = raw.strip()
        if not (line.startswith("{'") and "'reward'" in line):
            continue
        try:
            rows.append(ast.literal_eval(line))
        except (ValueError, SyntaxError):
            continue
    if not rows:
        return None

    def num(d, k):
        try:
            return float(d.get(k))
        except (TypeError, ValueError):
            return None

    stds = [v for v in (num(r, "reward_std") for r in rows) if v is not None]
    zero = [v for v in (num(r, "frac_reward_zero_std") for r in rows) if v is not None]
    grads = [v for v in (num(r, "grad_norm") for r in rows) if v is not None]
    return {
        "steps": len(rows),
        "mean_reward_first": num(rows[0], "reward"),
        "mean_reward_last": num(rows[-1], "reward"),
        "mean_reward_std": round(sum(stds) / len(stds), 6) if stds else None,
        # The share of prompt groups where every completion earned the same
        # reward. At 1.0 the advantage is zero everywhere and the gradient
        # with it, which mean_grad_norm then confirms directly.
        "mean_frac_groups_zero_std": round(sum(zero) / len(zero), 6) if zero else None,
        "mean_grad_norm": round(sum(grads) / len(grads), 8) if grads else None,
        "max_grad_norm": max(grads) if grads else None,
        "source": "parsed from pipeline.log",
    }


def main() -> int:
    evals = {}
    for f in out.glob("eval_*.json"):
        d = json.loads(f.read_text())
        evals[d["stage"]] = d
    stages = [s for s in ORDER if s in evals]
    if not stages:
        print("no eval_*.json in out/ -- run run_pipeline.py first")
        return 1

    analysis = {
        "stages": {},
        "reward_spread_after_sft": reward_spread("sft"),
        "grpo_traces": {},
        "dpo_trace": parse_dpo_trace(out / "pipeline.log"),
    }
    for name in ("schema", "grounded", "grounded-hot"):
        p = out / f"grpo_trace_{name}.json"
        if p.exists():
            t = json.loads(p.read_text())
            hist = t.get("history", [])

            def agg(key, hist=hist):
                vals = [h[key] for h in hist if isinstance(h.get(key), (int, float))]
                return round(sum(vals) / len(vals), 8) if vals else None

            analysis["grpo_traces"][name] = {
                "steps": t["steps"],
                "mean_reward_first": t["mean_reward_first"],
                "mean_reward_last": t["mean_reward_last"],
                "mean_reward_std": t["mean_reward_std"],
                "mean_frac_groups_zero_std": agg("frac_reward_zero_std"),
                "mean_grad_norm": agg("grad_norm"),
                "max_grad_norm": max(
                    (h["grad_norm"] for h in hist
                     if isinstance(h.get("grad_norm"), (int, float))), default=None),
            }
    # A run started before the trace was written out still leaves its step logs
    # in the pipeline log, so fall back to those rather than losing the trace.
    if "schema" not in analysis["grpo_traces"]:
        parsed = parse_trace_from_log(out / "pipeline.log")
        if parsed:
            analysis["grpo_traces"]["schema"] = parsed

    print(f"{'stage':<15}{'schema':>9}{'field':>9}{'exact':>9}   per-field errors (of n)")
    for s in stages:
        d = evals[s]
        errs = errors_by_field(s)
        n = d["n"]
        detail = "  ".join(f"{f}={errs[f]}" for f in FIELDS if errs[f])
        analysis["stages"][s] = {
            "schema_reward": d["schema_reward"],
            "field_accuracy": d["field_accuracy"],
            "field_accuracy_ci95": d["field_accuracy_ci95"],
            "exact_object": d["exact_object"],
            "exact_object_ci95": d["exact_object_ci95"],
            "per_field": d["per_field"],
            "errors": errs,
            "n": n,
        }
        print(f"{s:<15}{d['schema_reward']:>9.3f}{d['field_accuracy']:>9.3f}"
              f"{d['exact_object']:>9.3f}   {detail or 'none'}")

    sp = analysis["reward_spread_after_sft"]
    if sp:
        print("\nreward headroom on the SFT model's own output (held-out split):")
        print(f"  schema     mean={sp['schema_mean']:.4f}  stdev={sp['schema_stdev']:.4f}"
              f"  min={sp['schema_min']}")
        print(f"  grounding  mean={sp['grounding_mean']:.4f}  stdev={sp['grounding_stdev']:.4f}"
              f"  min={sp['grounding_min']}")
        if sp["schema_stdev"] == 0.0:
            print("  -> the schema reward is saturated: zero spread is zero advantage,")
            print("     so GRPO on it has no gradient regardless of step count.")

    d = analysis["dpo_trace"]
    if d:
        print("\nDPO training metrics (what the stage thought of itself):")
        print(f"  preference accuracy  {d['accuracy_first']} -> {d['accuracy_last']}")
        print(f"  reward margin        {d['margin_first']} -> {d['margin_last']}")
        print(f"  logps/chosen         {d['logps_chosen_first']} -> {d['logps_chosen_last']}"
              f"  (low point {d['logps_chosen_min']})")
        print("  -> the margin grew by pushing BOTH sides down. The objective was"
              " satisfied;")
        print("     the probability of the correct answer was not preserved.")

    for name, t in analysis["grpo_traces"].items():
        print(f"\nGRPO trace ({name}): {t['steps']} logged steps")
        print(f"  reward                       {t['mean_reward_first']} -> "
              f"{t['mean_reward_last']}")
        print(f"  mean within-group reward std {t['mean_reward_std']}")
        print(f"  groups with zero spread      {t['mean_frac_groups_zero_std']}")
        print(f"  mean grad norm               {t['mean_grad_norm']}"
              f"   (max {t['max_grad_norm']})")

    (out / "analysis.json").write_text(json.dumps(analysis, indent=2))
    print(f"\nwrote {out / 'analysis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
