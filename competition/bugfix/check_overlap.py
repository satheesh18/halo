#!/usr/bin/env python
"""Exact and near-duplicate overlap between bugfix eval items and the training split.

Each item's functions are the reference repository's top-level functions, normalized by ast.unparse. An eval item's
score is the largest Jaccard similarity of its target's token 5-grams to any training function; an exact match is a
score of 1. Prints a JSON summary per eval file and, with --drop_above, writes the files without the items above it.

    python competition/bugfix/check_overlap.py --train train.jsonl test_fresh.jsonl hard.jsonl ood_quixbugs.jsonl
"""

import argparse
import ast
import io
import json
import sys
import tokenize
from pathlib import Path

SHINGLE = 5


def _functions(row: dict) -> dict[str, str]:
    """{name: normalized source} of the top-level functions in an item's reference repository."""
    found = {}
    for source in json.loads(row["reference_patch"]).values():
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef):
                node.body = [
                    s for s in node.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
                ]
                found[node.name] = ast.unparse(node)
    return found


def _shingles(source: str) -> frozenset[tuple[str, ...]]:
    tokens = [
        t.string
        for t in tokenize.generate_tokens(io.StringIO(source).readline)
        if t.type not in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT)
    ]
    return frozenset(tuple(tokens[i : i + SHINGLE]) for i in range(max(1, len(tokens) - SHINGLE + 1)))


def _target(row: dict, functions: dict[str, str]) -> str:
    """The function the item's bug report is about: the last name its task defines that the repository holds."""
    name = row["task_id"].split("/")[-1]
    if name in functions:
        return functions[name]
    prompt = row["prompt"]
    hits = [source for fname, source in functions.items() if f"`{fname}`" in prompt or f" {fname} " in prompt]
    return hits[0] if hits else next(iter(functions.values()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", required=True, help="training split, jsonl")
    parser.add_argument("evals", nargs="+", help="eval splits, jsonl")
    parser.add_argument(
        "--near", type=float, default=0.8, help="Jaccard at or above which an item is a near duplicate"
    )
    parser.add_argument("--drop_above", type=float, default=None, help="write <file>.dedup.jsonl without these items")
    args = parser.parse_args()

    train_sources = set()
    with open(args.train) as f:
        for line in f:
            train_sources |= set(_functions(json.loads(line)).values())
    train = [(source, _shingles(source)) for source in train_sources]

    report = {}
    for path in args.evals:
        with open(path) as f:
            rows = [json.loads(line) for line in f]
        scores = []
        for row in rows:
            target = _target(row, _functions(row))
            if target in train_sources:
                scores.append(1.0)
                continue
            mine = _shingles(target)
            scores.append(max((len(mine & theirs) / len(mine | theirs) for _, theirs in train), default=0.0))
        report[Path(path).stem] = {
            "items": len(rows),
            "exact": sum(s == 1.0 for s in scores),
            "near": sum(s >= args.near for s in scores),
            "max_jaccard": round(max(scores, default=0.0), 3),
            "mean_jaccard": round(sum(scores) / len(scores), 3) if scores else 0.0,
        }
        if args.drop_above is not None:
            kept = [row for row, score in zip(rows, scores, strict=True) if score < args.drop_above]
            with open(Path(path).with_suffix(".dedup.jsonl"), "w") as f:
                for row in kept:
                    f.write(json.dumps(row) + "\n")
            report[Path(path).stem]["kept"] = len(kept)
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
