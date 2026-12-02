# Results

All numbers are from `out/analysis.json`, produced by `analyse.py` over the
held-out split of 200 sentences the model never trained on. The model is
`SmolLM2-135M-Instruct`; the run is on CPU. `docs/method.md` describes the
task, the two scores, and what this scale does and does not support.

## The table

<!--TABLE-->
| stage | schema reward | field accuracy | exact object | errors by field |
|---|---|---|---|---|
| base (few-shot) | 0.154 | 0.200 | 0.000 ±0.000 | product 169, direction 187, magnitude 84, period 200 |
| SFT | 1.000 | 0.946 | 0.785 ±0.057 | product 41, period 2 |
| + DPO | 0.795 | 0.606 | 0.065 ±0.034 | product 70, direction 41, magnitude 20, period 184 |
| + GRPO · schema reward, T=1.0 | 1.000 | 0.946 | 0.785 ±0.057 | product 41, period 2 |
| + GRPO · grounded reward, T=1.0 | 1.000 | 0.946 | 0.790 ±0.057 | product 42, direction 1 |
| + GRPO · grounded reward, T=1.3 | 1.000 | 0.961 | 0.845 ±0.050 | product 26, period 5 |
| distilled from the T=1.0 grounded model | 1.000 | 0.955 | 0.820 ±0.053 | product 36 |
<!--/TABLE-->

Two columns, two different questions. `schema` is the reward the RL stages
optimise and can be computed without labels. `field accuracy` and `exact
object` need labels and were never optimised by anything.

## 1. Reinforcement learning on the obvious reward did exactly nothing

Not "not much". The gradient norm was `0.0` at every logged step of the 96-step
run, and the held-out scores afterwards were identical to supervised
fine-tuning to four decimal places.

The cause is visible one stage earlier. On its own held-out output, the SFT
model scores a mean schema reward of **1.0000 with a standard deviation of
0.0000**. It never produces a malformed object, so there is nothing left for
the reward to distinguish.

GRPO builds its advantage from the spread of reward *within a group of
completions for the same prompt*. TRL's own logs make the consequence
explicit:

```
reward: 1    reward_std: 0    frac_reward_zero_std: 1    grad_norm: 0    kl: 0
```

`frac_reward_zero_std: 1` means every single group had identical rewards. Zero
spread is zero advantage, and zero advantage is zero gradient. No learning
rate, KL coefficient or step count changes this: it is a property of the
reward and the model, not of the algorithm.

This is the part worth carrying away. The appeal of a verifiable reward is
that it needs no labels, so it can be pointed at a large corpus cheaply. That
same cheapness makes it easy not to check whether the reward still
discriminates on the policy you are about to train. If supervised fine-tuning
has already solved it, the RL run will complete, log sensible-looking numbers,
cost real compute, and change nothing.

## 2. DPO reported perfect success while destroying the model

Over one epoch of preference optimisation on top of the SFT checkpoint:

| | start | end |
|---|---|---|
| preference accuracy | 0.70 | **1.00** |
| reward margin | 0.27 | **2.55** |
| `logps/chosen` | −0.04 | **−6.12** (low point −11.66) |

Every metric DPO reports about itself improved. It learned to prefer the
correct object over the corrupted one perfectly.

On the held-out split over the same run, exact-object accuracy fell from
**78.5% to 6.5%**, and `period` went from 2 errors in 200 to 184.

The third row explains the first two. DPO's objective is a *margin*: the log
probability of the chosen response relative to the rejected one. There is more
than one way to grow a margin, and the cheapest is to push the rejected
response's probability through the floor — which also drags the chosen
response down. `logps/chosen` falling from −0.04 to −6.12 means the model
became more than 400 times less likely to emit the very answer it was being
trained to prefer. The preference was learned. The behaviour was lost.

This failure mode is known as likelihood displacement, and the point of
reporting it here is not that it is novel but that **the training dashboard
pointed the wrong way the entire time.** Preference accuracy of 1.00 is the
number a run gets judged on, and here it accompanied a twelve-fold collapse in
the thing anyone actually wanted.

One caveat, stated plainly: this is one hyperparameter setting (β = 0.1,
lr = 5e-6, one epoch) on a 135M model. A lower learning rate or an added SFT
regularisation term would likely reduce the damage. What is not
hyperparameter-dependent is the direction the reported metrics moved.

## 3. Fixing the reward was necessary and not sufficient

The schema reward was saturated, so the fix seemed obvious: design one with
headroom. The `grounded` reward does that — it checks each field against the
input sentence, still without labels, and on the SFT model's own output it
scores 0.9385 with a standard deviation of 0.1211 rather than 1.0000 ± 0.0000.

It was not enough.

<!--ARMS-->
| GRPO arm | reward std within group | groups with zero spread | mean grad norm | exact object | vs SFT |
|---|---|---|---|---|---|
| schema, T=1.0 | 0.0000 | 100.0% | 0.00 | 0.785 | p = 1.000 (0 pairs differ) |
| grounded, T=1.0 | 0.0058 | 92.3% | 0.47 | 0.790 | p = 1.0000 |
| grounded, T=1.3 | 0.0441 | 71.0% | 0.53 | 0.845 | p = 0.0075 |
<!--/ARMS-->

The middle row is the interesting one. The reward now had room, and real
gradients flowed — mean norm 0.47, peaking at 4.2. And it still changed
nothing measurable: five examples moved out of 200, two in each direction,
p = 1.000 on an exact McNemar test.

The reason is in the third column. Supervised fine-tuning left the policy at
an entropy of about 0.003. It emits very nearly the same string every time it
is asked, so even a discriminating reward has nothing to discriminate
*between*: 92.3% of prompt groups still had four identical completions and
therefore zero advantage. A reward can only rank samples that differ.

Raising the sampling temperature to 1.3 is the intervention that addresses
that half. It cut zero-spread groups from 92.3% to 71.0%, and only then did
the stage do anything: exact-object accuracy rose from 78.5% to **84.5%**,
significant at p = 0.0075, with the dominant error mode — hallucinated product
names for products the model never saw in training — falling from 41 to 26.

Holding the reward fixed and changing only the temperature is also
significant on its own (p = 0.0192), which is what isolates diversity as the
cause rather than some property of the grounded reward.

So verifiable-reward RL needed two things here, and each was useless without
the other:

1. a reward that still discriminates on the current policy, and
2. a policy that still produces variety for it to discriminate between.

Reward design gets most of the attention. The second condition is created by
the preceding SFT stage, which is usually tuned for accuracy with no thought
for what it leaves behind for RL to work with.

## 4. Distillation transferred most of it, with no labels at any point

Sampling the T=1.0 grounded model on the training prompts, keeping what
cleared the reward bar, and fine-tuning the *base* model on those outputs
produced a student at **0.820** exact-object — above both SFT (0.785,
p = 0.0156) and above its own teacher (0.790).

A student beating its teacher is less strange than it sounds: it is trained on
the teacher's clean, self-consistent outputs rather than on human-written
targets whose phrasing the model has to reconcile with its own.

The filter, though, did nothing: **320 of 320** samples were kept. The reward
used for rejection sampling was the saturated one, so every sample cleared the
bar and "rejection-sampling distillation" was plain self-training. Another
reading of the same lesson as finding 1 — a saturated metric does not stop
being used, it just stops doing anything.


## What this does not establish

- **One model, one task, one seed.** Every stage ran once. The differences
  reported above are large enough to survive that (zero is zero, and 78.5% to
  6.5% is not noise), but nothing here supports a claim about a 2-point gap.
- **Scale.** A 135M model on 320 examples. The mechanisms — reward saturation,
  likelihood displacement, entropy collapse — are not size-specific, but their
  magnitudes here say nothing about a model anyone would deploy.
  `notebooks/t4_scale_run.ipynb` runs the same code larger.
- **DPO was not rescued.** Showing that a lower learning rate recovers it would
  be the natural follow-up and was not run.
- **The grounded reward is still a proxy.** It checks that an answer is
  supported by the input, not that it is right. A sentence containing two
  percentages would accept the wrong one.
