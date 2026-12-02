"""Run the post-training stages end to end and write one results table.

    python run_pipeline.py --stages sft,dpo,grpo,distil

Every stage writes its checkpoint under runs/ and its held-out scores under
out/. Re-running with a subset of --stages reuses the checkpoints already on
disk, so a long GRPO run does not have to be repeated to re-evaluate it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "src")
from posttrain.data import build, load, save
from posttrain.evaluate import evaluate
from posttrain.train import BASE, run_distil, run_dpo, run_grpo, run_sft, sample_teacher

p = argparse.ArgumentParser()
p.add_argument("--stages", default="sft,dpo,grpo,grpo-grounded,distil")
p.add_argument("--n-train", type=int, default=600)
p.add_argument("--n-test", type=int, default=200)
p.add_argument("--n-grpo", type=int, default=160, help="prompts for the RL stage")
p.add_argument("--sft-epochs", type=float, default=3.0)
p.add_argument("--dpo-epochs", type=float, default=1.0)
p.add_argument("--grpo-epochs", type=float, default=1.0)
p.add_argument("--num-generations", type=int, default=4)
p.add_argument("--grpo-temperature", type=float, default=1.0)
p.add_argument("--device", default="cpu")
p.add_argument("--batch-size", type=int, default=16)
p.add_argument("--eval-base", action="store_true")
a = p.parse_args()

runs, out = Path("runs"), Path("out")
data_dir = Path("data")
if not (data_dir / "train.jsonl").exists():
    tr, te = build(a.n_train, a.n_test)
    save(tr, data_dir / "train.jsonl")
    save(te, data_dir / "test.jsonl")
train = load(data_dir / "train.jsonl")
test = load(data_dir / "test.jsonl")
print(f"train={len(train)} test={len(test)} device={a.device}", flush=True)

stages = [s.strip() for s in a.stages.split(",") if s.strip()]
timings: dict[str, float] = {}

def ev(path: str, label: str) -> dict:
    r = evaluate(path, test, label, out, device=a.device, batch_size=a.batch_size)
    print(f"[{label}] schema={r['schema_reward']} field={r['field_accuracy']} "
          f"exact={r['exact_object']}", flush=True)
    return r

if a.eval_base:
    t = time.time()
    ev(BASE, "base")
    timings["base_eval"] = round(time.time() - t, 1)

if "sft" in stages:
    t = time.time()
    run_sft(train, runs / "sft", epochs=a.sft_epochs)
    timings["sft_train"] = round(time.time() - t, 1)
    ev(str(runs / "sft"), "sft")

if "dpo" in stages:
    t = time.time()
    run_dpo(train, str(runs / "sft"), runs / "dpo", epochs=a.dpo_epochs)
    timings["dpo_train"] = round(time.time() - t, 1)
    ev(str(runs / "dpo"), "dpo")

if "grpo" in stages:
    t = time.time()
    run_grpo(train[: a.n_grpo], str(runs / "sft"), runs / "grpo",
             epochs=a.grpo_epochs, num_generations=a.num_generations, reward="schema")
    timings["grpo_train"] = round(time.time() - t, 1)
    ev(str(runs / "grpo"), "grpo")

if "grpo-grounded" in stages:
    t = time.time()
    run_grpo(train[: a.n_grpo], str(runs / "sft"), runs / "grpo-grounded",
             epochs=a.grpo_epochs, num_generations=a.num_generations, reward="grounded",
             temperature=a.grpo_temperature, label="grounded")
    timings["grpo_grounded_train"] = round(time.time() - t, 1)
    ev(str(runs / "grpo-grounded"), "grpo-grounded")

# Same reward, hotter sampling. Isolates the diversity side of the problem
# from the reward side: if this moves and the stage above does not, the
# blocker was the policy's entropy rather than the reward's headroom.
if "grpo-hot" in stages:
    t = time.time()
    run_grpo(train[: a.n_grpo], str(runs / "sft"), runs / "grpo-hot",
             epochs=a.grpo_epochs, num_generations=a.num_generations, reward="grounded",
             temperature=1.3, label="grounded-hot")
    timings["grpo_hot_train"] = round(time.time() - t, 1)
    ev(str(runs / "grpo-hot"), "grpo-hot")

if "distil" in stages:
    t = time.time()
    # Distil from the best teacher available: the grounded RL model if that
    # stage ran, otherwise the schema one.
    teacher = runs / "grpo-grounded" if (runs / "grpo-grounded").exists() else runs / "grpo"
    print(f"distilling from {teacher}", flush=True)
    kept = sample_teacher(str(teacher), train, Path("data/teacher_samples.jsonl"),
                          batch_size=a.batch_size, device=a.device)
    print(f"teacher samples kept: {kept}/{len(train)}", flush=True)
    run_distil(Path("data/teacher_samples.jsonl"), runs / "distil")
    timings["distil_train"] = round(time.time() - t, 1)
    ev(str(runs / "distil"), "distil")

rows = []
for f in sorted(out.glob("eval_*.json")):
    rows.append(json.loads(f.read_text()))
order = {"base": 0, "sft": 1, "dpo": 2, "grpo": 3, "grpo-grounded": 4,
         "grpo-hot": 5, "distil": 6}
rows.sort(key=lambda r: order.get(r["stage"], 99))
(out / "summary.json").write_text(
    json.dumps({"stages": rows, "timings_seconds": timings}, indent=2))

w = max(len(r["stage"]) for r in rows) + 1
print(f"\n{'stage':<{w}} {'schema':>8} {'field':>8} {'exact':>8}   per-field")
for r in rows:
    pf = " ".join(f"{k}={v:.2f}" for k, v in r["per_field"].items())
    print(f"{r['stage']:<{w}} {r['schema_reward']:>8.3f} "
          f"{r['field_accuracy']:>8.3f} {r['exact_object']:>8.3f}   {pf}")
print("\ntimings:", json.dumps(timings))
