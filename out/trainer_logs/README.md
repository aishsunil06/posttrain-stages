# Raw trainer metrics

The per-step dictionaries the TRL trainers emitted, one JSON object per logged
step, extracted verbatim from the run logs. They are here because the
repository's central claims are claims about these numbers, and a reader
should be able to check them without rerunning anything.

| file | what it covers |
|---|---|
| `sft_and_distil.jsonl` | the two supervised stages |
| `dpo.jsonl` | preference optimisation |
| `grpo_schema.jsonl` | RL on the saturated schema reward |
| `grpo_grounded_all.jsonl` | RL on the grounded reward, both temperatures |

The two lines worth reading yourself:

```bash
# Finding 1: zero spread, zero gradient, every single step.
jq -r '[.reward, .reward_std, .frac_reward_zero_std, .grad_norm] | @tsv' grpo_schema.jsonl

# Finding 2: the preference metrics improve while logps/chosen collapses.
jq -r '[."rewards/accuracies", ."rewards/margins", ."logps/chosen"] | @tsv' dpo.jsonl
```

Values are strings because that is how the trainer formats them.
