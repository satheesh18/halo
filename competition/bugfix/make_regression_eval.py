#!/usr/bin/env python
"""A general-knowledge regression set for the bugfix entry: an MMLU-Pro sample, stratified by category, in the columns
Halo's exam_qa environment grades (prompt, choices, answer letter). Scoring base and trained models on it shows what
the bugfix training cost outside its task.

    python competition/bugfix/make_regression_eval.py --out /tmp/mmlu_pro_sample.jsonl [--per_category 25]
"""

import argparse
import json
import logging
import random
from collections import defaultdict

from datasets import load_dataset

logger = logging.getLogger(__name__)


def sample_rows(rows, per_category: int, seed: int) -> list[dict]:
    """``per_category`` rows of each category (all of a smaller one), in a seeded shuffle across categories."""
    by_category: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)
    rng = random.Random(seed)
    picked = []
    for category in sorted(by_category):
        group = by_category[category]
        picked.extend(rng.sample(group, min(per_category, len(group))))
    rng.shuffle(picked)
    return [
        {
            "prompt": row["question"],
            "choices": row["options"],
            "answer": row["answer"],
            "category": row["category"],
            "question_id": row["question_id"],
        }
        for row in picked
    ]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--per_category", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rows = sample_rows(load_dataset("TIGER-Lab/MMLU-Pro", split="test"), args.per_category, args.seed)
    with open(args.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    logger.info("wrote %d rows to %s", len(rows), args.out)


if __name__ == "__main__":
    main()
