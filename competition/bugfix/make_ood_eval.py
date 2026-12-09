#!/usr/bin/env python
"""Out-of-distribution eval sets for the bugfix environment, in the same item format as make_dataset.py.

- humanevalplus: HumanEval+ functions (evalplus release, Apache-2.0) through the same mutation engine and repository
  packing as the MBPP+ data. No HumanEval+ function is in any training split. The hidden test compares the repository
  against the reference solution on the base and plus inputs.
- quixbugs: the 31 QuixBugs Python programs with JSON test cases (MIT), whose bugs are real one-line bugs, each packed
  as one module of a small package next to correct QuixBugs programs as distractors.

    python competition/bugfix/make_ood_eval.py --source quixbugs --out /tmp/ood [--per_task 2] [--push repo --split ood_quixbugs]
"""

import argparse
import ast
import gzip
import json
import logging
import os
import random
import subprocess
import tempfile
import urllib.request
from pathlib import Path

from datasets import Dataset, DatasetDict
from make_dataset import PACKAGES, TEST_COMMAND, _run, build_items, split_code

logger = logging.getLogger(__name__)

HUMANEVALPLUS_URL = (
    "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz"
)
QUIXBUGS_URL = "https://github.com/jkoppel/QuixBugs.git"
MAX_HIDDEN_CASES = 60
CASE_SECONDS = 2.0

# QuixBugs programs whose test compares other than by equality of the return value.
_QUIX_COMPARE = {
    "flatten": "list(got) == expected",
    "kheapsort": "list(got) == expected",
    "sqrt": "abs(got - expected) <= args[-1]",
}

# The reference solution re-run on each input; the graded repository has to agree with it.
_HE_HIDDEN = """import copy
import math

_REF = {{}}
exec({reference!r}, _REF)


def _same(got, expected):
    if isinstance(expected, float) or isinstance(got, float):
        return got == expected or math.isclose(got, expected, rel_tol=1e-6, abs_tol={atol})
    if isinstance(expected, (list, tuple)) and isinstance(got, (list, tuple)) and len(got) == len(expected):
        return type(got) is type(expected) and all(_same(g, e) for g, e in zip(got, expected))
    return got == expected


for _args in {inputs!r}:
    _want = _REF[{entry!r}](*copy.deepcopy(_args))
    _got = {entry}(*copy.deepcopy(_args))
    assert _same(_got, _want), f"{entry}{{tuple(_args)}} returned {{_got!r}}, expected {{_want!r}}"
"""


def _python(script: str, timeout: float = 30.0) -> str | None:
    """stdout of a script run in a scratch directory, or None if it fails or times out."""
    with tempfile.TemporaryDirectory() as tmp:
        try:
            result = subprocess.run(["python", "-c", script], cwd=tmp, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return None
    return result.stdout if result.returncode == 0 else None


def _literal(value) -> bool:
    try:
        return ast.literal_eval(repr(value)) == value
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return False


# ---------------------------------------------------------------------------------------------- HumanEval+
def load_humanevalplus(path: str | None) -> list[dict]:
    """HumanEval+ tasks in make_dataset.py's task format; visible asserts are the base inputs' reference outputs."""
    if path is None:
        path, _ = urllib.request.urlretrieve(HUMANEVALPLUS_URL)
    tasks = []
    with gzip.open(path, "rt") as f:
        rows = [json.loads(line) for line in f]
    for row in rows:
        code = row["prompt"] + row["canonical_solution"]
        packed = split_code(code)
        if packed is None:
            continue
        imports, names, body = packed
        entry = row["entry_point"]
        inputs = [args for args in row["base_input"] + row["plus_input"] if _literal(args)][:MAX_HIDDEN_CASES]
        base = [args for args in row["base_input"] if _literal(args)][:3]
        outputs = _python(f"{code}\nimport json\nprint(repr([{entry}(*a) for a in {base!r}]))")
        if not inputs or not base or outputs is None:
            continue
        expected = ast.literal_eval(outputs.strip())
        test_list = []
        for args, want in zip(base, expected, strict=True):
            call = f"{entry}({', '.join(repr(a) for a in args)})"
            if isinstance(want, float):
                test_list.append(f"assert abs({call} - {want!r}) < 1e-6")
            else:
                test_list.append(f"assert {call} == {want!r}")
        docstring = ast.get_docstring(ast.parse(code).body[-1]) or entry
        summary = " ".join(docstring.split(">>>")[0].split())
        tasks.append(
            {
                "task_id": row["task_id"],
                "prompt": summary,
                "imports": imports,
                "names": names,
                "body": body,
                "test": _HE_HIDDEN.format(reference=code, inputs=inputs, entry=entry, atol=row["atol"] or 1e-6),
                "test_imports": [],
                "test_list": test_list,
            }
        )
    return tasks


# ---------------------------------------------------------------------------------------------- QuixBugs
def _quix_test(module: str, name: str, cases: list) -> str:
    compare = _QUIX_COMPARE.get(name, "got == expected")
    return (
        f"import json\nfrom {module} import {name}\n\n"
        f"for args, expected in json.loads({json.dumps(cases)!r}):\n"
        f"    got = {name}(*args)\n"
        f"    assert {compare}, f'{name}{{tuple(args)}} returned {{got!r}}, expected {{expected!r}}'\n"
        f"print('ok')\n"
    )


def _quix_fast_cases(source: str, name: str, cases: list) -> list:
    """The cases the correct program passes within CASE_SECONDS each."""
    fast = []
    for case in cases:
        files = {"prog.py": source, "t.py": _quix_test("prog", name, [case])}
        if _run(files, "python t.py", timeout=CASE_SECONDS):
            fast.append(case)
    return fast


def load_quixbugs(path: str | None) -> list[dict]:
    if path is None:
        path = tempfile.mkdtemp()
        subprocess.run(["git", "clone", "-q", "--depth", "1", QUIXBUGS_URL, path], check=True)
    root = Path(path)
    programs = []
    for case_file in sorted((root / "json_testcases").glob("*.json")):
        name = case_file.stem
        cases = [json.loads(line) for line in case_file.read_text().splitlines() if line.strip()]
        correct = (root / "correct_python_programs" / f"{name}.py").read_text()
        buggy = (root / "python_programs" / f"{name}.py").read_text()
        cases = _quix_fast_cases(correct, name, cases)
        if cases:
            programs.append({"name": name, "correct": correct, "buggy": buggy, "cases": cases})
    return programs


def _quix_report(rng: random.Random, package: str, name: str, test_path: str, spec: str) -> str:
    command = f"PYTHONPATH=. python {test_path}"
    templates = [
        f"Bug report: `{name}` in `{package}/{name}.py` gives wrong results.\n\n{spec}\n\nReproduce with `{command}`.",
        f"Our CI is red: `{test_path}` fails. Fix `{package}/{name}.py` so it passes; do not change the tests.",
        f"Issue: {name} is broken.\n\n{spec}\n\nRepro: `{command}`.",
    ]
    return rng.choice(templates)


def quixbugs_items(programs: list[dict], seed: int, per_task: int, distractors: int) -> list[dict]:
    items = []
    for program in programs:
        rng = random.Random(f"{seed}:quixbugs:{program['name']}")
        others = [p for p in programs if p is not program]
        for _ in range(per_task):
            package = rng.choice(PACKAGES)
            name = program["name"]
            chosen = rng.sample(others, min(distractors, len(others)))
            modules = {f"{package}/{p['name']}.py": p["correct"] for p in chosen}
            test_path = f"tests/test_{name}.py"
            reference = {
                f"{package}/__init__.py": "",
                **modules,
                f"{package}/{name}.py": program["correct"],
                "README.md": f"# {package}\n\nClassic algorithms, one per module. Tests live in `tests/`; run one "
                f"with `PYTHONPATH=. python tests/<file>.py`.\n",
            }
            buggy = {**reference, f"{package}/{name}.py": program["buggy"]}
            failing = [
                c
                for c in program["cases"]
                if not _run(
                    {**buggy, "t.py": _quix_test(f"{package}.{name}", name, [c])},
                    "PYTHONPATH=. python t.py",
                    timeout=CASE_SECONDS,
                )
            ]
            if not failing:
                continue  # the bug does not show on the fast cases
            visible = failing[:1] + [c for c in program["cases"] if c not in failing][:2]
            buggy[test_path] = _quix_test(f"{package}.{name}", name, visible)
            hidden_cases = {name: program["cases"], **{p["name"]: p["cases"][:3] for p in chosen}}
            hidden = {
                "tests/hidden_check.py": "\n".join(
                    f"exec({_quix_test(f'{package}.{n}', n, cases)!r})" for n, cases in hidden_cases.items()
                )
                + "\n"
            }
            if not _run({**reference, **hidden}, TEST_COMMAND, timeout=60) or _run(
                {**buggy, **hidden}, TEST_COMMAND, timeout=60
            ):
                continue
            spec = program["correct"].split('"""')[1].strip() if '"""' in program["correct"] else ""
            items.append(
                {
                    "prompt": _quix_report(rng, package, name, test_path, spec),
                    "files": json.dumps(buggy),
                    "source_files": json.dumps(sorted(p for p in reference if p.endswith(".py"))),
                    "hidden_tests": json.dumps(hidden),
                    "test_command": TEST_COMMAND,
                    "task_id": f"QuixBugs/{name}",
                    "mutation": "quixbugs",
                    "reference_patch": json.dumps({f"{package}/{name}.py": program["correct"]}),
                }
            )
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=("humanevalplus", "quixbugs"), required=True)
    parser.add_argument("--path", default=None, help="local HumanEvalPlus.jsonl.gz or QuixBugs checkout")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per_task", type=int, default=1)
    parser.add_argument("--distractors", type=int, default=3)
    parser.add_argument("--max_tasks", type=int, default=None)
    parser.add_argument("--push", default=None, help="HF dataset repo to add the split to")
    parser.add_argument("--split", default=None, help="split name in --push (default ood_<source>)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.source == "humanevalplus":
        tasks = load_humanevalplus(args.path)[: args.max_tasks]
        logger.info(f"{len(tasks)} packable HumanEval+ tasks")
        rows = build_items(tasks, args.seed, args.per_task, args.distractors)
    else:
        programs = load_quixbugs(args.path)[: args.max_tasks]
        logger.info(f"{len(programs)} QuixBugs programs with fast JSON cases")
        rows = quixbugs_items(programs, args.seed, args.per_task, args.distractors)
    split = args.split or f"ood_{args.source}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{split}.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    logger.info(json.dumps({split: len(rows), "tasks": len({row["task_id"] for row in rows})}))
    if args.push:
        DatasetDict({split: Dataset.from_list(rows)}).push_to_hub(args.push, private=True)
        logger.info(f"pushed {split} to {args.push}")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    main()
