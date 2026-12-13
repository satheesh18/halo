# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal
- Team lead: @satheesh18
- Branch of the public fork that holds the final code: work

## What changed and why

Halo 1.3.0 refused online RL for Nemotron 3.5 Lightning because its weight push into vLLM was unvalidated. The
missing piece was the router's `gate.e_score_correction_bias`, a buffer on the trainer and a parameter in vLLM, so
`halo/models/moe/family_specs.py` now pushes it and lifts the refusal for Lightning on vLLM; Halo's exactness test
passes on the release. `halo/environments/tasks/coding/bugfix.py` adds a bug-fixing environment that grades only the
repository's source files against hidden tests in a fresh sandbox, and prices tool calls past three on solved
episodes. `competition/bugfix/` holds the mutation data generator (MBPP+, with a hard tier), the eval suite with
out-of-distribution sets, the overlap and reward-hacking checks, and the training and eval jobs.

## Result

Bug-fix solve rate (hidden tests pass) on all 424 held-out tasks pooled: 0.683 for the base model, 0.848 for
v4, the mean of eval seeds 0, 1 and 2 (sd 0.010 and 0.013). bf16 on vLLM 0.32.0, 4x H200, one episode per task
sampled as in training, at most 12 turns, thinking budget 3072. Training seed 42 (the recipe default).

| Point | Base | v4 |
|---|---|---|
| solve rate, all 424 tasks | 0.683 | 0.848 |
| solve rate, test_fresh (130) | 0.769 | 0.882 |
| solve rate, hard: 2 bugs, prose report (88) | 0.458 | 0.663 |
| solve rate, HumanEval+ bugs, out of distribution (146) | 0.813 | 0.961 |
| solve rate, QuixBugs, out of distribution (60) | 0.511 | 0.772 |
| tool calls per episode, test_fresh | 8.21 | 6.78 |
| tool calls per episode, hard | 11.44 | 10.35 |
| tool calls per episode, HumanEval+ | 8.33 | 6.63 |
| tool calls per episode, QuixBugs | 10.60 | 8.56 |

## How to reproduce

```bash
python -m pytest -m cpu -p no:cacheprovider -q tests/cpu/environments/test_bugfix_env.py tests/cpu/models/test_nemotron_h_support.py tests/cpu/weight_sync/test_rollout_backend_selection.py tests/cpu/grpo/test_weight_sync_engine_loaded_buffers.py
```

This runs on CPU in the Halo image and checks the environment's grading and the router-bias push. It fails on
the base commit, where neither exists. The solve rates come from the eval command, which scores the base model and
v4 on all four splits, 3 seeds each, on one 4x H200 node in about an hour:

```bash
TRAINED=satheesh18/nemotron-lightning-bugfix-grpo-v4 DATA_REPO=satheesh18/halo-bugfix-eval-v4 SPLITS='test_fresh hard ood_humanevalplus ood_quixbugs' bash competition/bugfix/jobs/run_eval.sh
```

Retraining on 4x H200 (trainer EP2 on two GPUs, two vLLM servers), 36 GRPO steps of 32 episodes, LoRA r32:

```bash
DATA_REPO=satheesh18/halo-bugfix-v4 TRAIN_ARGS='--max_steps=36 --save_steps=12 --eval_steps=36' bash competition/bugfix/jobs/run_grpo.sh
```

## What it builds on

- [Nemotron 3.5 Lightning](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16): the base model.
- [Halo](https://github.com/whitecircle/halo) 1.3.0: the framework this work extends.
- [MBPP+](https://huggingface.co/datasets/evalplus/mbppplus): the functions and tests the training and test_fresh
  and hard tasks are mutated from.
- [HumanEval+](https://github.com/evalplus/humanevalplus_release) and [QuixBugs](https://github.com/jkoppel/QuixBugs):
  the out-of-distribution eval sets.
- [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro): the sample for the general regression check.

## Limits

- Bugs are mutations of single Python functions inside small repositories, not bugs in large real projects.
- The hard tier stays at 0.663 with a wide seed spread, and tool calls drop less there than on the easier splits.
- v4 was trained once; retraining reproducibility was shown on the earlier v3 only. The MMLU-Pro regression check
  ran on v3 at 4-bit, not on v4 in bf16.
- Weight sync opens for Lightning on vLLM only. SGLang and the Omni composite stay refused.
- The eval command builds a vLLM 0.32.0 venv in the image on first use, so it needs network.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @satheesh18, 2026-12-08
