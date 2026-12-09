#!/usr/bin/env bash
# Build the bugfix eval suite on a CPU machine with network access, check it against the training split, and push it.
#   test_fresh          the v3 held-out functions in new repositories (--seed 1): what a rerun on fresh items sees
#   hard                the same functions, two bugs (one in a tested distractor), 7 distractors, no test for the target
#   ood_humanevalplus   HumanEval+ functions through the same mutation engine
#   ood_quixbugs        QuixBugs' real one-line bugs
# Rows are shuffled with a fixed seed, so the first N of a split (eval_env.py --num_examples N) are a random sample.
#   OUT (default /tmp/eval_suite), TRAIN_REPO (default satheesh18/halo-bugfix-v3), PUSH (HF dataset repo, optional)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-/tmp/eval_suite}; mkdir -p "$OUT"
python make_dataset.py --out "$OUT/fresh" --seed 1 --eval_per_task 3 --test_only
python make_dataset.py --out "$OUT/hard" --seed 2 --eval_per_task 2 --test_only --bugs 2 --prose_report --distractors 7
python make_ood_eval.py --source humanevalplus --out "$OUT" --per_task 1
python make_ood_eval.py --source quixbugs --out "$OUT" --per_task 2
mv "$OUT/fresh/test.jsonl" "$OUT/test_fresh.jsonl"; mv "$OUT/hard/test.jsonl" "$OUT/hard.jsonl"
python - "$OUT" "${TRAIN_REPO:-satheesh18/halo-bugfix-v3}" <<'EOF'
import json, random, sys
from datasets import load_dataset
out, repo = sys.argv[1:]
load_dataset(repo, split="train").to_json(f"{out}/train.jsonl")
for split in ("test_fresh", "hard", "ood_humanevalplus", "ood_quixbugs"):
    rows = [json.loads(line) for line in open(f"{out}/{split}.jsonl")]
    random.Random(0).shuffle(rows)
    with open(f"{out}/{split}.jsonl", "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
EOF
python check_overlap.py --train "$OUT/train.jsonl" "$OUT"/test_fresh.jsonl "$OUT"/hard.jsonl \
  "$OUT"/ood_humanevalplus.jsonl "$OUT"/ood_quixbugs.jsonl | tee "$OUT/overlap.json"
if [ -n "${PUSH:-}" ]; then
  python - "$OUT" "$PUSH" <<'EOF'
import json, sys
from datasets import Dataset, DatasetDict
out, repo = sys.argv[1:]
splits = {s: Dataset.from_list([json.loads(l) for l in open(f"{out}/{s}.jsonl")])
          for s in ("test_fresh", "hard", "ood_humanevalplus", "ood_quixbugs")}
DatasetDict(splits).push_to_hub(repo, private=True)
print("pushed", {s: len(d) for s, d in splits.items()}, "to", repo)
EOF
fi
