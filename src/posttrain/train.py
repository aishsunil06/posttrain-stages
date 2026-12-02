"""The four post-training stages, each starting from the stage named as its base.

    base --SFT--> sft --DPO--> dpo
                   |
                   +--GRPO--> grpo --distil--> distil

SFT and DPO use labels. GRPO uses only the verifiable schema reward, so it
could run on unlabelled text; that is the property under test. Distillation
takes the GRPO model's own sampled outputs back into an SFT run, asking whether
whatever RL found survives being written down as supervised data.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

from .data import prompt_messages
from .schema import Record, combined_reward, schema_reward

BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"


def _tokenizer(path: str):
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def _common(output_dir: Path, epochs: float, bs: int, lr: float, seed: int) -> dict:
    return dict(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=bs,
        learning_rate=lr,
        logging_steps=10,
        save_strategy="no",
        report_to=[],
        seed=seed,
        bf16=False,
        fp16=False,
    )


# --------------------------------------------------------------------------- SFT

def sft_dataset(records: list[Record]) -> Dataset:
    return Dataset.from_list([
        {"messages": prompt_messages(r.text) + [{"role": "assistant", "content": r.target_json()}]}
        for r in records
    ])


def run_sft(records: list[Record], out: Path, base: str = BASE,
            epochs: float = 3.0, bs: int = 4, lr: float = 5e-5,
            seed: int = 11, max_length: int = 320) -> str:
    tok = _tokenizer(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    cfg = SFTConfig(max_length=max_length, **_common(out / "_trainer", epochs, bs, lr, seed))
    trainer = SFTTrainer(model=model, args=cfg,
                         train_dataset=sft_dataset(records), processing_class=tok)
    trainer.train()
    out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    return str(out)


# --------------------------------------------------------------------------- DPO

def _corrupt(record: Record, rng: random.Random) -> str:
    """A plausible-but-wrong answer, as the rejected half of a preference pair.

    Corruptions are drawn from the mistakes the SFT model actually makes --
    wrong direction, the distractor number lifted as the magnitude, a null
    where a figure exists -- rather than from random noise. A rejected sample
    that is obviously broken teaches nothing: the pair has to be close.
    """
    obj = record.target()
    kind = rng.choice(["direction", "magnitude", "period", "shape"])
    if kind == "direction":
        obj["direction"] = rng.choice([d for d in ("up", "down", "flat") if d != record.direction])
    elif kind == "magnitude":
        obj["magnitude"] = rng.randint(2, 99) if record.magnitude is None else (
            None if rng.random() < 0.5 else record.magnitude + rng.choice([-9, -3, 3, 9])
        )
    elif kind == "period":
        obj["period"] = rng.choice(["Q1", "Q2", "the year", "last week", "unknown"])
    else:
        obj = {"product": obj["product"], "trend": obj["direction"], "pct": obj["magnitude"]}
    return json.dumps(obj, separators=(", ", ": "))


def dpo_dataset(records: list[Record], seed: int = 13) -> Dataset:
    rng = random.Random(seed)
    return Dataset.from_list([
        {
            "prompt": prompt_messages(r.text),
            "chosen": [{"role": "assistant", "content": r.target_json()}],
            "rejected": [{"role": "assistant", "content": _corrupt(r, rng)}],
        }
        for r in records
    ])


def run_dpo(records: list[Record], sft_path: str, out: Path, epochs: float = 1.0, bs: int = 2,
            lr: float = 5e-6, beta: float = 0.1, seed: int = 11, max_length: int = 320) -> str:
    tok = _tokenizer(sft_path)
    model = AutoModelForCausalLM.from_pretrained(sft_path, dtype=torch.float32)
    cfg = DPOConfig(beta=beta, max_length=max_length,
                    **_common(out / "_trainer", epochs, bs, lr, seed))
    trainer = DPOTrainer(model=model, ref_model=None, args=cfg,
                         train_dataset=dpo_dataset(records), processing_class=tok)
    trainer.train()
    out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    return str(out)


# -------------------------------------------------------------------------- GRPO

def reward_schema(completions, **kwargs) -> list[float]:
    """TRL reward function: verifiable, label-free, scored per completion."""
    out = []
    for c in completions:
        text = c[0]["content"] if isinstance(c, list) else c
        out.append(schema_reward(text))
    return out


def reward_grounded(completions, text=None, **kwargs) -> list[float]:
    """Verifiable like the schema reward, but scored against the input sentence.

    ``text`` arrives from the dataset column of the same name: TRL forwards
    any extra column to the reward function. It is the model's *input*, not
    its label, so this stage still sees no ground truth.
    """
    out = []
    for i, c in enumerate(completions):
        body = c[0]["content"] if isinstance(c, list) else c
        out.append(combined_reward(body, text[i] if text is not None else ""))
    return out


def grpo_dataset(records: list[Record], with_text: bool = False) -> Dataset:
    # Only the prompt, and optionally the raw sentence for a grounded reward.
    # No labels reach the RL stage -- that is the whole claim.
    rows = [{"prompt": prompt_messages(r.text)} for r in records]
    if with_text:
        for row, r in zip(rows, records, strict=True):
            row["text"] = r.text
    return Dataset.from_list(rows)


def run_grpo(records: list[Record], sft_path: str, out: Path, epochs: float = 1.0,
             num_generations: int = 4, bs: int = 4, lr: float = 1e-5, beta: float = 0.04,
             max_completion_length: int = 64, seed: int = 11,
             reward: str = "schema", temperature: float = 1.0,
             label: str | None = None) -> str:
    """Reinforcement learning on a reward computed without labels.

    ``reward`` selects which one:

    ``schema``    shape only. Supervised fine-tuning already scores 1.0 on it,
                  so every completion in a group earns the same reward, the
                  advantage is zero, and there is nothing to learn. Kept
                  because that null result is worth measuring rather than
                  asserting.
    ``grounded``  shape plus agreement with the input sentence. Still
                  label-free, but not yet satisfied, so the group has spread.

    ``temperature`` is the other half of the problem. GRPO needs the
    completions within a group to differ, and supervised fine-tuning leaves
    this policy at an entropy around 0.003 -- it emits very nearly the same
    string every time. A reward with headroom cannot help if nothing varies
    for it to rank, so raising the sampling temperature is the intervention
    that addresses the diversity side rather than the reward side.
    """
    tok = _tokenizer(sft_path)
    model = AutoModelForCausalLM.from_pretrained(sft_path, dtype=torch.float32)
    cfg = GRPOConfig(
        beta=beta,
        num_generations=num_generations,
        max_completion_length=max_completion_length,
        temperature=temperature,
        **_common(out / "_trainer", epochs, bs, lr, seed),
    )
    grounded = reward == "grounded"
    trainer = GRPOTrainer(model=model,
                          reward_funcs=reward_grounded if grounded else reward_schema,
                          args=cfg,
                          train_dataset=grpo_dataset(records, with_text=grounded),
                          processing_class=tok)
    trainer.train()
    out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))

    # The reward trace is the evidence for whether this stage could have
    # learned anything at all. GRPO's advantage is the spread of reward within
    # a group of completions for the same prompt, so a reward whose standard
    # deviation is zero produces a zero advantage and a zero gradient, no
    # matter how many steps are run. Saving the trace means that claim can be
    # checked rather than taken on trust.
    history = [h for h in trainer.state.log_history if "reward" in h]
    tag = label or reward
    Path(f"out/grpo_trace_{tag}.json").parent.mkdir(parents=True, exist_ok=True)
    Path(f"out/grpo_trace_{tag}.json").write_text(json.dumps({
        "reward": reward,
        "temperature": temperature,
        "steps": len(history),
        "mean_reward_first": history[0].get("reward") if history else None,
        "mean_reward_last": history[-1].get("reward") if history else None,
        "mean_reward_std": (
            sum(h.get("reward_std", 0.0) for h in history) / len(history) if history else None),
        "history": history,
    }, indent=2))
    return str(out)


# -------------------------------------------------------------------- distillation

@torch.no_grad()
def sample_teacher(teacher_path: str, records: list[Record], out_path: Path,
                   batch_size: int = 16, max_new_tokens: int = 64,
                   min_reward: float = 0.9, device: str = "cpu") -> int:
    """Sample the teacher on unlabelled prompts and keep what clears the reward bar.

    This is rejection-sampling distillation: the filter is the same verifiable
    reward GRPO optimised, so the student is trained on the teacher's own
    successes without any label ever being consulted.
    """
    from .evaluate import generate, load_model

    tok, model = load_model(teacher_path, device)
    completions = generate(tok, model, records, batch_size=batch_size,
                           max_new_tokens=max_new_tokens, device=device)
    kept = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        for r, c in zip(records, completions, strict=True):
            if schema_reward(c) >= min_reward:
                fh.write(json.dumps({"text": r.text, "completion": c.strip()}) + "\n")
                kept += 1
    return kept


def run_distil(samples_path: Path, out: Path, base: str = BASE, epochs: float = 3.0,
               bs: int = 4, lr: float = 5e-5, seed: int = 11, max_length: int = 320) -> str:
    rows = [json.loads(line) for line in samples_path.read_text().splitlines() if line.strip()]
    ds = Dataset.from_list([
        {"messages": prompt_messages(r["text"])
                     + [{"role": "assistant", "content": r["completion"]}]}
        for r in rows
    ])
    tok = _tokenizer(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    cfg = SFTConfig(max_length=max_length, **_common(out / "_trainer", epochs, bs, lr, seed))
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)
    trainer.train()
    out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    return str(out)
