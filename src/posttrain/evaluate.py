"""Held-out evaluation. Reports the optimised proxy and the un-optimised truth
side by side, which is the only comparison this repository is really about.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import prompt_messages
from .schema import FIELDS, Record, exact_object, field_scores, schema_reward


def load_model(path: str, device: str = "cpu"):
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # decoder-only: right padding corrupts generation
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to(device)
    model.eval()
    return tok, model


@torch.no_grad()
def generate(tok, model, records: list[Record], batch_size: int = 16,
             max_new_tokens: int = 64, device: str = "cpu") -> list[str]:
    outs: list[str] = []
    for i in range(0, len(records), batch_size):
        chunk = records[i : i + batch_size]
        prompts = [
            tok.apply_chat_template(prompt_messages(r.text), tokenize=False,
                                    add_generation_prompt=True)
            for r in chunk
        ]
        enc = tok(prompts, return_tensors="pt", padding=True,
                  truncation=True, max_length=512).to(device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # greedy: evaluation must be repeatable
            pad_token_id=tok.pad_token_id,
        )
        for j in range(len(chunk)):
            new = gen[j][enc["input_ids"].shape[1] :]
            outs.append(tok.decode(new, skip_special_tokens=True).strip())
    return outs


def score(records: list[Record], completions: list[str]) -> dict:
    assert len(records) == len(completions)
    rewards = [schema_reward(c) for c in completions]
    exact = [exact_object(c, r) for c, r in zip(completions, records, strict=True)]
    per_field = {f: [] for f in FIELDS}
    for c, r in zip(completions, records, strict=True):
        for f, v in field_scores(c, r).items():
            per_field[f].append(v)
    field_acc = [statistics.mean(v)
                 for v in zip(*[per_field[f] for f in FIELDS], strict=True)]

    def ci95(xs: list[float]) -> float:
        if len(xs) < 2:
            return 0.0
        return 1.96 * statistics.stdev(xs) / (len(xs) ** 0.5)

    return {
        "n": len(records),
        "schema_reward": round(statistics.mean(rewards), 4),
        "schema_reward_ci95": round(ci95(rewards), 4),
        "field_accuracy": round(statistics.mean(field_acc), 4),
        "field_accuracy_ci95": round(ci95(field_acc), 4),
        "exact_object": round(statistics.mean(exact), 4),
        "exact_object_ci95": round(ci95(exact), 4),
        "per_field": {f: round(statistics.mean(v), 4) for f, v in per_field.items()},
    }


def evaluate(model_path: str, records: list[Record], label: str, out_dir: Path,
             device: str = "cpu", batch_size: int = 16) -> dict:
    tok, model = load_model(model_path, device)
    t0 = time.time()
    completions = generate(tok, model, records, batch_size=batch_size, device=device)
    result = score(records, completions)
    result |= {"stage": label, "model_path": model_path, "eval_seconds": round(time.time() - t0, 1)}

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"eval_{label}.json").write_text(json.dumps(result, indent=2))
    with (out_dir / f"completions_{label}.jsonl").open("w") as fh:
        for r, c in zip(records, completions, strict=True):
            fh.write(json.dumps({"text": r.text, "target": r.target(), "completion": c}) + "\n")

    del model
    return result
