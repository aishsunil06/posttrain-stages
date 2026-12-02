# Post-Training Stages

What does each stage of post-training actually buy, when the reward being
optimised cannot see whether the answer is right?

A 135M-parameter model is taken through supervised fine-tuning, preference
optimisation, three reinforcement-learning variants and distillation, on one
structured-extraction task. Every stage is scored twice: on the **verifiable
reward** the RL stages optimise, which needs no labels, and on the **field
accuracy** no stage ever sees.

The three results, in order of how much they surprised me:

<!--HEADLINES-->
**1. Reinforcement learning on the obvious reward did nothing at all.** A
gradient norm of exactly `0.0` at every logged step, and held-out scores
identical to the previous stage. Supervised fine-tuning had already saturated
the reward, scoring 1.0000 with a standard deviation of **0.0000**. GRPO's
advantage is the spread of reward within a group of completions; zero spread is
zero advantage is zero gradient.

**2. DPO's own metrics said it was going perfectly while it wrecked the
model.** Preference accuracy reached **1.00** and the reward margin grew to
2.55. Over the same run, exact-object accuracy fell from **78.5% to 6.5%**,
because the margin was won by pushing the *chosen* answer's log probability
from -0.04 to -6.12 along with the rejected one — around 440 times less likely
to produce the answer it was being trained to prefer.

**3. Raising the sampling temperature mattered more than fixing the reward.**
Redesigning the reward so it still discriminated bought nothing on its own (p =
1.000). Keeping that reward and sampling hotter cut zero-spread groups from 92%
to 71% and lifted exact-object accuracy to **84.5%** (p = 0.0075, paired
McNemar). RL needed both a reward with headroom and a policy with variety;
neither alone did anything.
<!--/HEADLINES-->

Full numbers, mechanisms and caveats: [`docs/findings.md`](docs/findings.md).
Task design and the two scores: [`docs/method.md`](docs/method.md).

## The stages

```
base ──SFT──> sft ──DPO──────────────────> dpo
               │
               ├──GRPO (schema reward, T=1.0) ──> grpo
               ├──GRPO (grounded reward, T=1.0) ─> grpo-grounded ──distil──> distil
               └──GRPO (grounded reward, T=1.3) ─> grpo-hot
```

The two GRPO rewards are both computable without labels. The first checks the
output's *shape*; the second additionally checks that each field is **supported
by the input sentence** — the product appears verbatim, the magnitude is an
integer the sentence writes with a `%`, and so on. The second exists because
the first turned out to be saturated, and the third exists because fixing the
reward turned out not to be enough.

## What is here

```
src/posttrain/schema.py    the two rewards and the held-out metric
src/posttrain/data.py      the generator, and the properties that make it hard
src/posttrain/train.py     SFT, DPO, GRPO, rejection-sampling distillation
src/posttrain/evaluate.py  greedy decoding and scoring on the held-out split
run_pipeline.py            runs the stages, writes out/summary.json
analyse.py                 builds the results table and the diagnostic traces
significance.py            paired McNemar tests between stages
swap_results.py            regenerates every quoted number from a run's out/
tests/                     41 tests over the rewards, the metric, the generator
notebooks/                 the same run on a Colab T4, at larger scale
```

## Running it

```bash
python -m venv .venv && .venv/bin/pip install -e .
.venv/bin/python run_pipeline.py --eval-base --stages sft,dpo,grpo,grpo-grounded,grpo-hot,distil
.venv/bin/python analyse.py
.venv/bin/python significance.py
```

On two CPU cores the full set takes several hours; on a T4 it is well under
one. `--stages` takes any subset, and checkpoints under `runs/` are reused, so
a stage can be re-evaluated without retraining it.

CI does not train. It runs the 41 tests over the rewards, the metric and the
dataset properties, lints, and regenerates `data/train.jsonl` to check it still
matches the generator byte for byte — the pieces every number depends on, none
of which need a GPU.

## Honest scope

One model, one task, one seed per stage, 320 training examples, 200 held out,
on CPU. The effects reported are large enough to survive that — zero is zero,
and 78.5% to 6.5% is not noise — but nothing here supports a claim about a
two-point difference, and the *magnitudes* say nothing about a model anyone
would deploy. The mechanisms are not size-specific; their sizes here are.
`notebooks/t4_scale_run.ipynb` runs the identical code at roughly six times the
data for anyone who wants the larger version of the same table. Its results
drop in with one command:

```bash
python swap_results.py --from /path/to/t4/out          # show the diff
python swap_results.py --from /path/to/t4/out --write  # apply it
```

That rewrites the headline findings above, both tables in `docs/findings.md`,
and the resume bullet in `bench_bullet.md`, all from the same
`analysis.json`, so the three cannot drift apart. It refuses to run against a
partial set of stages, and it deliberately does **not** touch the prose about
*mechanisms* — if a larger run reverses a finding rather than resizing it,
that needs a human rewrite, and the script says so instead of quietly
producing a paragraph that contradicts its own table.
