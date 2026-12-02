# Resume bullet

The entry this project contributes to the resume bench, generated from the
same `out/analysis.json` the README and findings are generated from, so the
three can never disagree. Regenerate with `python swap_results.py --write`.

<!--BULLET-->
**Post-Training Stages: What Each One Buys a Small Model** | [GitHub](https://github.com/aishsunil06/posttrain-stages) | December 2026

- Took an open-weight model through **supervised fine-tuning**, **DPO**, three **reinforcement learning** arms and rejection-sampling **distillation**, scoring every stage on both a label-free reward and a held-out accuracy no stage was allowed to see
- Showed **GRPO** on the obvious verifiable reward cannot learn at all, since fine-tuning had already saturated it: every completion in a group scored identically, leaving a gradient norm of **0.0** and not one of 200 held-out examples changed
- Caught **DPO** reporting success while destroying the model, **1.00** preference accuracy against exact-match accuracy falling from **78.5% to 6.5%**, traced to the chosen answer's log probability collapsing alongside the rejected one
- Established that reward design alone was not the fix: restoring the policy's sampling diversity as well lifted accuracy to **84.5%** (**p = 0.0075**, paired McNemar), where the better reward on its own had moved nothing
<!--/BULLET-->
