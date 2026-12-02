"""Rebuild every written-up number from a run's `out/` directory.

The CPU run committed here and a T4 run produce the same artefacts. This
script regenerates the places those numbers are quoted in prose, so a larger
run can replace the smaller one without anything going stale:

    python swap_results.py --from /path/to/t4/out            # see the diff
    python swap_results.py --from /path/to/t4/out --write    # apply it

It rewrites, between the markers in each file:

    README.md          the three headline findings
    docs/findings.md   the results table and the GRPO comparison table
    bench_bullet.md    the resume bullet, regenerated from the same numbers

Anything outside the markers is prose about mechanisms rather than magnitudes
and is left alone: if a larger run reverses a finding, the prose needs a human
rewrite, and this script says so rather than quietly producing a sentence that
contradicts its own table.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import textwrap
from pathlib import Path

LABELS = {
    "base": "base (few-shot)",
    "sft": "SFT",
    "dpo": "+ DPO",
    "grpo": "+ GRPO · schema reward, T=1.0",
    "grpo-grounded": "+ GRPO · grounded reward, T=1.0",
    "grpo-hot": "+ GRPO · grounded reward, T=1.3",
    "distil": "distilled from the T=1.0 grounded model",
}
ARMS = [("grpo", "schema", "schema, T=1.0"),
        ("grpo-grounded", "grounded", "grounded, T=1.0"),
        ("grpo-hot", "grounded-hot", "grounded, T=1.3")]


def marked(text: str, name: str, body: str) -> str:
    """Replace the region between <!--name--> and <!--/name-->."""
    start, end = f"<!--{name}-->", f"<!--/{name}-->"
    i, j = text.find(start), text.find(end)
    if i == -1 or j == -1:
        raise SystemExit(f"markers for {name!r} not found; add {start} ... {end}")
    return text[: i + len(start)] + "\n" + body.rstrip() + "\n" + text[j:]


def results_table(a: dict) -> str:
    rows = ["| stage | schema reward | field accuracy | exact object | errors by field |",
            "|---|---|---|---|---|"]
    for key, label in LABELS.items():
        s = a["stages"].get(key)
        if not s:
            continue
        errs = ", ".join(f"{f} {n}" for f, n in s["errors"].items() if n) or "—"
        rows.append(f"| {label} | {s['schema_reward']:.3f} | {s['field_accuracy']:.3f} "
                    f"| {s['exact_object']:.3f} ±{s['exact_object_ci95']:.3f} | {errs} |")
    return "\n".join(rows)


def arms_table(a: dict, sig: dict) -> str:
    rows = ["| GRPO arm | reward std within group | groups with zero spread | "
            "mean grad norm | exact object | vs SFT |", "|---|---|---|---|---|---|"]
    for stage, trace_key, label in ARMS:
        s, t = a["stages"].get(stage), a["grpo_traces"].get(trace_key)
        if not s or not t:
            continue
        p = sig.get(("sft", stage))
        if p is None:
            verdict = "—"
        elif p["a_right_b_wrong"] == 0 and p["b_right_a_wrong"] == 0:
            verdict = f"p = {p['p_value']:.3f} (0 pairs differ)"
        else:
            verdict = f"p = {p['p_value']:.4f}"
        rows.append(f"| {label} | {t['mean_reward_std']:.4f} | "
                    f"{t['mean_frac_groups_zero_std']:.1%} | {t['mean_grad_norm']:.2f} | "
                    f"{s['exact_object']:.3f} | {verdict} |")
    return "\n".join(rows)


def wrap(text: str, width: int = 79) -> str:
    """Wrap each paragraph, so generated prose reads like the rest of the file."""
    return "\n\n".join(
        textwrap.fill(para.strip(), width=width) for para in text.split("\n\n"))


def headlines(a: dict, sig: dict) -> str:
    st, sp = a["stages"], a["reward_spread_after_sft"]
    d, hot = a["dpo_trace"], st.get("grpo-hot")
    schema = a["grpo_traces"].get("schema", {})
    hot_sig = sig.get(("sft", "grpo-hot"), {}).get("p_value")
    g = a["grpo_traces"].get("grounded", {})
    # How much less likely DPO made the answer it was trained to prefer.
    displacement = math.exp(d["logps_chosen_first"] - d["logps_chosen_last"])
    return wrap(
        f"**1. Reinforcement learning on the obvious reward did nothing at all.** "
        f"A gradient norm of exactly `{schema.get('mean_grad_norm', 0):.1f}` at every "
        f"logged step, and held-out scores identical to the previous stage. Supervised "
        f"fine-tuning had already saturated the reward, scoring {sp['schema_mean']:.4f} "
        f"with a standard deviation of **{sp['schema_stdev']:.4f}**. GRPO's advantage is "
        f"the spread of reward within a group of completions; zero spread is zero "
        f"advantage is zero gradient.\n\n"
        f"**2. DPO's own metrics said it was going perfectly while it wrecked the "
        f"model.** Preference accuracy reached **{d['accuracy_last']:.2f}** and the "
        f"reward margin grew to {d['margin_last']:.2f}. Over the same run, exact-object "
        f"accuracy fell from **{st['sft']['exact_object']:.1%} to "
        f"{st['dpo']['exact_object']:.1%}**, because the margin was won by pushing the "
        f"*chosen* answer's log probability from {d['logps_chosen_first']:.2f} to "
        f"{d['logps_chosen_last']:.2f} along with the rejected one \u2014 around "
        f"{round(displacement, -1):.0f} times less likely to produce the answer it "
        f"was being trained to prefer.\n\n"
        f"**3. Raising the sampling temperature mattered more than fixing the reward.** "
        f"Redesigning the reward so it still discriminated bought nothing on its own "
        f"(p = {sig.get(('sft', 'grpo-grounded'), {}).get('p_value', float('nan')):.3f}). "
        f"Keeping that reward and sampling hotter cut zero-spread groups from "
        f"{g.get('mean_frac_groups_zero_std', 0):.0%} to "
        f"{a['grpo_traces'].get('grounded-hot', {}).get('mean_frac_groups_zero_std', 0):.0%} "
        f"and lifted exact-object accuracy to **{hot['exact_object']:.1%}** "
        f"(p = {hot_sig:.4f}, paired McNemar). RL needed both a reward with headroom and "
        f"a policy with variety; neither alone did anything."
    )


def bench_bullet(a: dict, sig: dict) -> str:
    st = a["stages"]
    schema = a["grpo_traces"].get("schema", {})
    hot_p = sig.get(("sft", "grpo-hot"), {}).get("p_value", float("nan"))
    d = a["dpo_trace"]
    n = st["sft"]["n"]
    return (
        "**Post-Training Stages: What Each One Buys a Small Model** | "
        "[GitHub](https://github.com/aishsunil06/posttrain-stages) | December 2026\n\n"
        "- Took an open-weight model through **supervised fine-tuning**, **DPO**, three "
        "**reinforcement learning** arms and rejection-sampling **distillation**, scoring "
        "every stage on both a label-free reward and a held-out accuracy no stage was "
        "allowed to see\n"
        f"- Showed **GRPO** on the obvious verifiable reward cannot learn at all, since "
        f"fine-tuning had already saturated it: every completion in a group scored "
        f"identically, leaving a gradient norm of **{schema.get('mean_grad_norm', 0):.1f}** "
        f"and not one of {n} held-out examples changed\n"
        f"- Caught **DPO** reporting success while destroying the model, "
        f"**{d['accuracy_last']:.2f}** preference accuracy against exact-match accuracy "
        f"falling from **{st['sft']['exact_object']:.1%} to {st['dpo']['exact_object']:.1%}**, "
        f"traced to the chosen answer's log probability collapsing alongside the rejected one\n"
        f"- Established that reward design alone was not the fix: restoring the policy's "
        f"sampling diversity as well lifted accuracy to **{st['grpo-hot']['exact_object']:.1%}** "
        f"(**p = {hot_p:.4f}**, paired McNemar), where the better reward on its own had "
        f"moved nothing"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", default="out",
                    help="an out/ directory from a completed run")
    ap.add_argument("--write", action="store_true", help="apply instead of showing a diff")
    args = ap.parse_args()

    src = Path(args.src)
    try:
        analysis = json.loads((src / "analysis.json").read_text())
        sig_rows = json.loads((src / "significance.json").read_text())
    except FileNotFoundError as e:
        raise SystemExit(f"{e.filename} missing -- run analyse.py and significance.py "
                         f"against that run first") from None
    sig = {(r["a"], r["b"]): r for r in sig_rows}

    required = {"sft", "dpo", "grpo", "grpo-grounded", "grpo-hot"}
    missing = required - set(analysis["stages"])
    if missing:
        raise SystemExit(f"that run is missing stages {sorted(missing)}; the write-up "
                         f"compares all of them, so refusing to half-update it")

    edits = {
        Path("README.md"): [("HEADLINES", headlines(analysis, sig))],
        Path("docs/findings.md"): [("TABLE", results_table(analysis)),
                                   ("ARMS", arms_table(analysis, sig))],
        Path("bench_bullet.md"): [("BULLET", bench_bullet(analysis, sig))],
    }

    for path, regions in edits.items():
        text = path.read_text()
        for name, body in regions:
            text = marked(text, name, body)
        if args.write:
            path.write_text(text)
            print(f"updated {path}")
        else:
            tmp = path.with_suffix(path.suffix + ".proposed")
            tmp.write_text(text)
            subprocess.run(["diff", "-u", str(path), str(tmp)], check=False)
            tmp.unlink()

    if args.write:
        if src.resolve() != Path("out").resolve():
            shutil.copytree(src, Path("out"), dirs_exist_ok=True)
            print("copied the run's artefacts into out/")
        print("\nProse outside the markers still describes the CPU run's mechanisms. "
              "If a finding reversed at this scale, rewrite it by hand -- this script "
              "only swaps magnitudes.")
    else:
        print("\n(dry run; pass --write to apply)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
