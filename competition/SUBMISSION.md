# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @satheesh18
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Halo 1.3.0 refused online RL for Nemotron 3.5 Lightning because its weight push into vLLM was unvalidated. The
missing piece was the router's `gate.e_score_correction_bias`, a buffer on the trainer and a parameter in vLLM, so
`halo/models/moe/family_specs.py` now pushes it and lifts the refusal for Lightning on vLLM; Halo's exactness test
passes on the release. `halo/environments/tasks/coding/bugfix.py` adds a bug-fixing environment that grades only the
repository's source files against hidden tests in a fresh sandbox, and prices tool calls past three on solved
episodes. `competition/bugfix/` holds the mutation data generator (MBPP+, with a hard tier), the eval suite with
out-of-distribution sets, the overlap and reward-hacking checks, and the training and eval jobs.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @satheesh18, 2026-12-08
