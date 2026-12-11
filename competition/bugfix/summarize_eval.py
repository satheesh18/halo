#!/usr/bin/env python
"""Solve rate and tool calls per episode from an eval_env.py --save_trajectories file (one or more)."""

import json
import statistics
import sys


def main(paths: list[str]) -> None:
    solved, calls, calls_solved, errors = [], [], [], 0
    for path in paths:
        with open(path) as f:
            for line in f:
                record = json.loads(line)
                if record.get("type", record.get("kind")) == "meta" or "messages" not in record:
                    continue
                if record.get("generation_error"):
                    errors += 1
                    continue
                n = sum(1 for m in record["messages"] if m.get("role") == "tool")
                ok = bool(record.get("success"))
                solved.append(ok)
                calls.append(n)
                if ok:
                    calls_solved.append(n)
    summary = {
        "episodes": len(solved),
        "solve_rate": sum(solved) / len(solved) if solved else float("nan"),
        "tool_calls_mean": statistics.fmean(calls) if calls else float("nan"),
        "tool_calls_when_solved_mean": statistics.fmean(calls_solved) if calls_solved else float("nan"),
        "generation_errors": errors,
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
