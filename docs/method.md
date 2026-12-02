# Method

## The task

Extract a demand signal from one sentence into a fixed JSON object:

```
"Across 690 stores, running shoes jumped 5% over Q2."
-> {"product": "running shoes", "direction": "up", "magnitude": 5, "period": "Q2"}
```

Synthetic, because the experiment needs a label for every example and control
over where the difficulty sits. Three generator properties do that work:

- **Distractor numbers.** Most sentences carry an integer that is not the
  magnitude — a store count, a basket size, a number of regions. Both the right
  and the wrong integer produce a perfectly valid object.
- **Null magnitudes.** About half the sentences state a direction with no
  figure, so `magnitude` must be `null` rather than invented. "Always emit a
  number" is not a winning policy.
- **Disjoint vocabularies.** Test products and periods never appear in
  training. A memorised lookup table does not transfer, so the model has to
  copy from the input rather than recall.

320 training sentences, 200 held out. `data/train.jsonl` is committed and CI
regenerates it to check it still matches the generator byte for byte.

## The two scores

Everything in this repository turns on the difference between them.

| | Needs labels? | Used for | 
|---|---|---|
| `schema_reward` | no | the RL objective |
| `field_accuracy` | yes | reporting only, never optimised |

`schema_reward` asks whether the output is a well-formed object with the right
keys and the right types. That is checkable on unlabelled text, which is what
makes verifiable-reward RL cheap: point it at a corpus, no annotation required.

`field_accuracy` asks whether the four values are *correct*. It needs the
label, so no training stage ever sees it.

The gap between them is the thing being measured. A model can score 1.0 on the
first while getting a fifth of its answers wrong on the second, and this one
does.

## The stages

```
base ──SFT──> sft ──DPO──────> dpo
               │
               ├──GRPO (schema reward) ─────> grpo
               │
               └──GRPO (grounded reward) ───> grpo-grounded ──distil──> distil
```

- **SFT** — supervised fine-tuning on the labelled targets.
- **DPO** — preference optimisation on pairs whose rejected half is a *plausible*
  corruption: wrong direction, the distractor integer lifted as the magnitude, a
  null where a figure exists. A rejected sample that is obviously broken teaches
  nothing; the pair has to be close.
- **GRPO (schema)** — reinforcement learning on the label-free schema reward.
- **GRPO (grounded)** — reinforcement learning on a *second* label-free reward,
  added after the first turned out to be saturated. See below.
- **Distillation** — rejection-sampling the RL model on unlabelled prompts,
  keeping what clears the reward bar, and fine-tuning the base model on those
  outputs. No label is consulted at any point.

## Why there are two rewards

The schema reward was the obvious choice and it turned out to be the wrong one,
for a reason worth stating plainly: **supervised fine-tuning already saturates
it.** On the held-out split the SFT model scores a mean of 1.0000 with a
standard deviation of 0.0000.

GRPO forms its advantage from the spread of reward across completions of the
same prompt. Zero spread is zero advantage, which is zero gradient. The stage
cannot learn anything, and no amount of tuning the learning rate, the KL
coefficient or the step count changes that — it is a property of the reward
and the model, not of the algorithm.

The `grounded` reward is the response. It is still computed without labels,
from the **input sentence** alone:

- `product` must appear verbatim in the sentence
- `magnitude` must be an integer the sentence writes with a `%` sign, or `null`
  when the sentence has no percentage
- `direction` must match a movement word actually present
- `period` must appear verbatim

This is also a proxy — a sentence with two percentages would accept the wrong
one — but it is a proxy with room left in it, and one that points the same way
as the truth rather than being indifferent to it. On the same SFT outputs it
scores 0.9385 with a standard deviation of 0.1211: real headroom, real spread.

## Scale, and what that costs

The committed run is a 135M-parameter model (`SmolLM2-135M-Instruct`) on two
CPU cores. That is small, and it is stated rather than hidden. What it supports
and what it does not:

- **Supported:** that a verifiable reward can be saturated by SFT, that a
  saturated reward yields no RL signal, and that redesigning the reward to be
  grounded restores one. Those are properties of the reward, measurable at any
  scale.
- **Not supported:** the *size* of any of these effects on a model anyone would
  deploy. A larger model would make different mistakes, and the headroom in the
  grounded reward would sit somewhere else.

`notebooks/t4_scale_run.ipynb` runs the identical code on a Colab T4 at roughly
six times the data and twice the generations per prompt, for anyone who wants
the larger version of the same table.
