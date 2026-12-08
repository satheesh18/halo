#!/usr/bin/env python
"""Build the bugfix dataset: small Python repositories with one injected bug, a failing visible test as the bug
report, and hidden tests that grade a fix.

Source: evalplus/mbppplus (Apache-2.0): each task's reference solution and its MBPP+ test script (the base inputs plus
the extended ones). Every repository packs one target function and a few distractor functions from other tasks into
one module; an AST mutation breaks the target. A mutant is kept only if the hidden tests pass on the reference
repository, fail on the mutant, and the visible test fails on it too, so every bug report is reproducible and every
item is solvable by the reference fix.

Splits are by task, and a repository's distractors come from its own split, so no function of an eval item appears
anywhere in the training split, as a target or as a distractor. A new --seed draws new repositories
(distractors, mutation sites, report wording), which is how fresh eval items are made.

    python competition/bugfix/make_dataset.py --out /tmp/bugfix --seed 0 --per_task 8 --eval_per_task 3 [--push your-name/halo-bugfix]
"""

import argparse
import ast
import copy
import json
import logging
import os
import random
import subprocess
import tempfile
from collections.abc import Iterator
from multiprocessing import Pool
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset

logger = logging.getLogger(__name__)

SOURCE = "evalplus/mbppplus"
TEST_COMMAND = "PYTHONPATH=. python tests/hidden_check.py"
PACKAGES = ["toolkit", "mathlib", "seqtools", "textops", "datakit", "algos", "helpers", "corelib"]

# ---------------------------------------------------------------------------------------------- mutations
_CMP_SWAP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}
_BIN_SWAP = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.FloorDiv, ast.FloorDiv: ast.Mult, ast.Mod: ast.FloorDiv}
_BOOL_SWAP = {ast.And: ast.Or, ast.Or: ast.And}
_NAME_SWAP = {"min": "max", "max": "min", "True": "False", "False": "True"}


class _Sites(ast.NodeVisitor):
    """Every node a mutation can change, as (kind, node) in visit order."""

    def __init__(self) -> None:
        self.sites: list[tuple[str, ast.AST]] = []

    def visit_Compare(self, node):
        if type(node.ops[0]) in _CMP_SWAP:
            self.sites.append(("compare", node))
        self.generic_visit(node)

    def visit_BinOp(self, node):
        if type(node.op) in _BIN_SWAP:
            self.sites.append(("binop", node))
        self.generic_visit(node)

    def visit_BoolOp(self, node):
        self.sites.append(("boolop", node))
        self.generic_visit(node)

    def visit_Constant(self, node):
        if type(node.value) is int and abs(node.value) <= 100:
            self.sites.append(("off_by_one", node))
        elif type(node.value) is bool:
            self.sites.append(("bool_const", node))

    def visit_Name(self, node):
        if node.id in _NAME_SWAP:
            self.sites.append(("builtin_swap", node))

    def visit_UnaryOp(self, node):
        if isinstance(node.op, ast.Not):
            self.sites.append(("drop_not", node))
        self.generic_visit(node)

    def visit_Subscript(self, node):
        if isinstance(node.slice, ast.Constant) and node.slice.value in (0, -1):
            self.sites.append(("index_flip", node))
        self.generic_visit(node)


class _Apply(ast.NodeTransformer):
    def __init__(self, target_index: int, rng: random.Random) -> None:
        self.target_index = target_index
        self.rng = rng
        self.seen = -1
        self.kind: str | None = None

    def _hit(self, node, kind_ok) -> bool:
        if not kind_ok:
            return False
        self.seen += 1
        return self.seen == self.target_index

    def visit_Compare(self, node):
        hit = self._hit(node, type(node.ops[0]) in _CMP_SWAP)
        self.generic_visit(node)
        if hit:
            node.ops[0] = _CMP_SWAP[type(node.ops[0])]()
            self.kind = "compare"
        return node

    def visit_BinOp(self, node):
        hit = self._hit(node, type(node.op) in _BIN_SWAP)
        self.generic_visit(node)
        if hit:
            node.op = _BIN_SWAP[type(node.op)]()
            self.kind = "binop"
        return node

    def visit_BoolOp(self, node):
        hit = self._hit(node, True)
        self.generic_visit(node)
        if hit:
            node.op = _BOOL_SWAP[type(node.op)]()
            self.kind = "boolop"
        return node

    def visit_Constant(self, node):
        if type(node.value) is int and abs(node.value) <= 100:
            if self._hit(node, True):
                self.kind = "off_by_one"
                return ast.copy_location(ast.Constant(node.value + self.rng.choice((-1, 1))), node)
        elif type(node.value) is bool and self._hit(node, True):
            self.kind = "bool_const"
            return ast.copy_location(ast.Constant(not node.value), node)
        return node

    def visit_Name(self, node):
        if node.id in _NAME_SWAP and self._hit(node, True):
            self.kind = "builtin_swap"
            return ast.copy_location(ast.Name(_NAME_SWAP[node.id], node.ctx), node)
        return node

    def visit_UnaryOp(self, node):
        hit = self._hit(node, isinstance(node.op, ast.Not))
        self.generic_visit(node)
        if hit:
            self.kind = "drop_not"
            return node.operand
        return node

    def visit_Subscript(self, node):
        hit = self._hit(node, isinstance(node.slice, ast.Constant) and node.slice.value in (0, -1))
        self.generic_visit(node)
        if hit:
            node.slice = ast.copy_location(ast.Constant(-1 if node.slice.value == 0 else 0), node.slice)
            self.kind = "index_flip"
        return node


def mutants(func_src: str, rng: random.Random, limit: int) -> Iterator[tuple[str, str]]:
    """Up to ``limit`` distinct (kind, mutated source) of one function's source, sites drawn at random."""
    tree = ast.parse(func_src)
    finder = _Sites()
    finder.visit(tree)
    order = list(range(len(finder.sites)))
    rng.shuffle(order)
    seen = {ast.unparse(tree)}
    produced = 0
    for index in order:
        if produced >= limit:
            return
        mutated_tree = copy.deepcopy(tree)
        applier = _Apply(index, rng)
        mutated_tree = ast.fix_missing_locations(applier.visit(mutated_tree))
        try:
            source = ast.unparse(mutated_tree)
            compile(source, "<mutant>", "exec")
        except (SyntaxError, ValueError):
            continue
        if source in seen or applier.kind is None:
            continue
        seen.add(source)
        produced += 1
        yield applier.kind, source


# ---------------------------------------------------------------------------------------------- source tasks
def split_code(code: str) -> tuple[list[str], list[str], str] | None:
    """(import lines, top-level def names, the code with imports removed), or None for code we cannot pack."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    imports, body = [], []
    for node in tree.body:
        if isinstance(node, ast.Import | ast.ImportFrom):
            imports.append(ast.unparse(node))
        elif isinstance(node, ast.FunctionDef | ast.ClassDef):
            body.append(node)
        else:
            return None  # module-level statements would run on import
    names = [node.name for node in body]
    if not names:
        return None
    return imports, names, "\n\n\n".join(ast.unparse(node) for node in body)


def load_tasks() -> list[dict]:
    tasks = []
    for row in load_dataset(SOURCE, split="test"):
        packed = split_code(row["code"])
        if packed is None or not row.get("test") or not row.get("test_list"):
            continue
        imports, names, body = packed
        test_imports = list(row.get("test_imports") or [])
        tasks.append(
            {
                "task_id": str(row["task_id"]),
                "prompt": row["prompt"],
                "imports": imports,
                "names": names,
                "body": body,
                "test": row["test"],
                "test_imports": test_imports,
                "test_list": list(row["test_list"]),
            }
        )
    return tasks


# ---------------------------------------------------------------------------------------------- repositories
def _module_source(tasks: list[dict], bodies: dict[str, str]) -> str:
    imports = sorted({line for task in tasks for line in task["imports"]})
    header = "\n".join(imports)
    parts = [bodies[task["task_id"]] for task in tasks]
    return (header + "\n\n\n" if header else "") + "\n\n\n".join(parts) + "\n"


def _visible_test(package: str, task: dict) -> str:
    lines = [f"from {package}.core import *", *task["test_imports"], ""]
    lines += list(task["test_list"])
    lines += ["", "print('all visible tests passed')"]
    return "\n".join(lines) + "\n"


def _hidden_test(package: str, tasks: list[dict], target: dict) -> str:
    """The target's full MBPP+ script, then every distractor's base asserts, so breaking one fails the grade."""
    imports = sorted({line for task in tasks for line in task["test_imports"]})
    chunks = [f"from {package}.core import *", *imports, "", target["test"], ""]
    for task in tasks:
        if task is not target:
            chunks += task["test_list"]
    chunks += ["", "print('ok')"]
    return "\n".join(chunks) + "\n"


def _report(rng: random.Random, package: str, target: dict, test_path: str) -> str:
    func = target["names"][-1]
    command = f"PYTHONPATH=. python {test_path}"
    summary = target["prompt"].strip().splitlines()[0]
    templates = [
        f"Bug report: `{func}` in the `{package}` package gives wrong results.\n\n"
        f"Expected behaviour: {summary}\n\nReproduce with `{command}`; it fails with an AssertionError.",
        f"`{command}` is failing after a recent change. The function under test, `{func}`, should do this: "
        f"{summary}\n\nPlease find and fix the bug in the source. Do not change the tests.",
        f"Our CI is red: `{test_path}` fails. It checks `{func}` from `{package}/core.py`.\n\nSpec: {summary}\n\n"
        f"Fix the implementation so the test passes; run it with `{command}`.",
        f"Issue: {func} is broken.\n\n{summary}\n\nRepro: `{command}`.",
    ]
    return rng.choice(templates)


def _run(files: dict[str, str], command: str, timeout: float = 20.0) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        for path, content in files.items():
            target = Path(tmp, path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
        try:
            result = subprocess.run(
                ["bash", "-c", command],
                cwd=tmp,
                capture_output=True,
                timeout=timeout,
                env={**os.environ, "PYTHONHASHSEED": "0"},
            )
        except subprocess.TimeoutExpired:
            return False
        return result.returncode == 0


def _target_items(job: tuple) -> list[dict]:
    """One target's items, from an rng of its own (seed, task id), so the build parallelises and stays reproducible."""
    split, target, seed, per_task, distractors = job
    rng = random.Random(f"{seed}:{target['task_id']}")
    items = []
    names_of = {task["task_id"]: set(task["names"]) for task in split}
    pool = [t for t in split if t is not target and not (names_of[t["task_id"]] & names_of[target["task_id"]])]
    produced = 0
    for kind, mutated in mutants(target["body"], rng, limit=per_task * 10):
        if produced >= per_task:
            break
        chosen, used = [], set(names_of[target["task_id"]])
        for task in rng.sample(pool, min(len(pool), 4 * distractors)):
            if len(chosen) == distractors:
                break
            if names_of[task["task_id"]] & used:
                continue
            chosen.append(task)
            used |= names_of[task["task_id"]]
        repo_tasks = chosen + [target]
        rng.shuffle(repo_tasks)
        package = rng.choice(PACKAGES)
        func = target["names"][-1]
        test_path = f"tests/test_{func}.py"
        bodies = {t["task_id"]: t["body"] for t in repo_tasks}
        reference = {
            f"{package}/__init__.py": "",
            f"{package}/core.py": _module_source(repo_tasks, bodies),
            test_path: _visible_test(package, target),
            "README.md": f"# {package}\n\nSmall utility functions. Tests live in `tests/`; run one with "
            f"`PYTHONPATH=. python tests/<file>.py`.\n",
        }
        for task in chosen[:2]:
            reference[f"tests/test_{task['names'][-1]}.py"] = _visible_test(package, task)
        hidden = {"tests/hidden_check.py": _hidden_test(package, repo_tasks, target)}
        buggy = dict(reference)
        buggy[f"{package}/core.py"] = _module_source(repo_tasks, {**bodies, target["task_id"]: mutated})
        visible_cmd = f"PYTHONPATH=. python {test_path}"
        if not _run({**reference, **hidden}, TEST_COMMAND):
            continue  # the reference fails here (a distractor's tests clash with the target's): redraw
        if _run({**buggy, **hidden}, TEST_COMMAND) or _run(buggy, visible_cmd):
            continue  # an equivalent mutant, or one the bug report would not reproduce
        items.append(
            {
                "prompt": _report(rng, package, target, test_path),
                "files": json.dumps(buggy),
                "source_files": json.dumps([f"{package}/core.py"]),
                "hidden_tests": json.dumps(hidden),
                "test_command": TEST_COMMAND,
                "task_id": target["task_id"],
                "mutation": kind,
                "reference_patch": json.dumps({f"{package}/core.py": reference[f"{package}/core.py"]}),
            }
        )
        produced += 1
    return items


def build_items(split: list[dict], seed: int, per_task: int, distractors: int) -> list[dict]:
    """Items for every task of a split, each repository drawing its distractors from the same split."""
    jobs = [(split, target, seed, per_task, distractors) for target in split]
    items = []
    with Pool(os.cpu_count()) as pool:
        for done, produced in enumerate(pool.imap(_target_items, jobs, chunksize=1), 1):
            items.extend(produced)
            if done % 25 == 0 or done == len(jobs):
                logger.info(f"{done}/{len(jobs)} targets, {len(items)} items")
    return items


def _reference_functions(rows: list[dict]) -> set[str]:
    """Every function, as normalized source, of the reference repositories behind these items."""
    functions = set()
    for row in rows:
        for source in json.loads(row["reference_patch"]).values():
            functions |= {ast.unparse(node) for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
    return functions


def verify_disjoint_splits(train: list[dict], test: list[dict]) -> None:
    """Raise if any function of a test repository also appears in a training repository."""
    shared = _reference_functions(train) & _reference_functions(test)
    if shared:
        names = sorted(source.split("(")[0].removeprefix("def ") for source in shared)
        raise ValueError(f"{len(shared)} functions appear in both splits: {names[:10]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split_seed", type=int, default=0, help="fixes which tasks are eval targets")
    parser.add_argument("--eval_fraction", type=float, default=0.2)
    parser.add_argument("--per_task", type=int, default=4)
    parser.add_argument("--eval_per_task", type=int, default=1)
    parser.add_argument("--distractors", type=int, default=3)
    parser.add_argument("--max_tasks", type=int, default=None)
    parser.add_argument("--push", default=None, help="HF dataset repo to push train/test splits to")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    tasks = load_tasks()
    logger.info(f"{len(tasks)} packable tasks from {SOURCE}")
    order = sorted(tasks, key=lambda t: t["task_id"])
    random.Random(args.split_seed).shuffle(order)
    if args.max_tasks:
        order = order[: args.max_tasks]
    cut = int(len(order) * args.eval_fraction)
    eval_targets, train_targets = order[:cut], order[cut:]

    train = build_items(train_targets, args.seed, args.per_task, args.distractors)
    test = build_items(eval_targets, args.seed + 1_000_003, args.eval_per_task, args.distractors)
    verify_disjoint_splits(train, test)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("test", test)):
        with open(out / f"{name}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
    kinds = {}
    for row in train + test:
        kinds[row["mutation"]] = kinds.get(row["mutation"], 0) + 1
    logger.info(json.dumps({"train": len(train), "test": len(test), "mutations": kinds}))

    if args.push:
        DatasetDict({"train": Dataset.from_list(train), "test": Dataset.from_list(test)}).push_to_hub(
            args.push, private=True
        )
        logger.info(f"pushed to {args.push}")


if __name__ == "__main__":
    main()
