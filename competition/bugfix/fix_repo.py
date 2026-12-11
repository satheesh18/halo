#!/usr/bin/env python
"""Fix a bug in a local Python repository with the trained policy, through the same environment, tools and grader it
was trained in. The repository becomes one bugfix row (its test files are the grader's tests), Halo's eval_env runs
one episode against an OpenAI-compatible endpoint, and the episode's edits are written back to the source files.

    python competition/bugfix/fix_repo.py --repo path/to/repo --test "PYTHONPATH=. python -m pytest -q tests" \\
        --base_url http://localhost:8100/v1 [--report "what is wrong"] [--dry_run]

Run it from the checkout root inside the Halo image; jobs/eval_local.sh shows how to serve a GGUF with llama.cpp.
"""

import argparse
import difflib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from audit_trajectories import replay_edits

RECIPE = "competition/bugfix/nemotron-lightning-bugfix-grpo-lora-ep2.yaml"
SKIPPED_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache", ".mypy_cache"}
MAX_FILE_BYTES = 200_000


def _is_test(path: str) -> bool:
    name = Path(path).name
    return "tests" in Path(path).parts or name.startswith("test_") or name.endswith("_test.py")


def read_repository(repo: Path) -> dict[str, str]:
    """Every text file under ``repo`` by relative path, skipping tool caches, binaries and files over 200 kB."""
    files = {}
    for path in sorted(repo.rglob("*")):
        relative = path.relative_to(repo)
        if not path.is_file() or SKIPPED_DIRS & set(relative.parts) or path.stat().st_size > MAX_FILE_BYTES:
            continue
        try:
            files[relative.as_posix()] = path.read_text()
        except UnicodeDecodeError:
            continue
    return files


def build_row(repo: Path, test_command: str, report: str | None) -> dict:
    """One bugfix row: the repository as its files, its non-test Python files as the sources a fix may change, its
    test files as the grader's tests, and a bug report from ``report`` or the failing command's output."""
    files = read_repository(repo)
    sources = [path for path in files if path.endswith(".py") and not _is_test(path)]
    tests = {path: content for path, content in files.items() if _is_test(path)}
    if not sources or not tests:
        raise SystemExit(f"{repo} needs Python source files and test files (tests/ or test_*.py)")
    run = subprocess.run(test_command, shell=True, cwd=repo, capture_output=True, text=True, timeout=120)
    if run.returncode == 0 and report is None:
        raise SystemExit(f"`{test_command}` passes in {repo}: describe the bug with --report")
    output = (run.stdout + run.stderr).replace(f"{repo}/", "").strip().splitlines()[-30:]
    prompt = (
        report or f"`{test_command}` fails in this repository:\n\n```\n" + "\n".join(output) + "\n```\n\nFix the bug."
    )
    return {
        "prompt": prompt,
        "files": json.dumps(files),
        "source_files": json.dumps(sources),
        "hidden_tests": json.dumps(tests),
        "test_command": test_command,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument(
        "--test", required=True, help="shell command, run from the repository root, that passes once fixed"
    )
    parser.add_argument("--report", help="the bug report; default: the failing test command's output")
    parser.add_argument("--base_url", required=True, help="OpenAI-compatible endpoint serving the policy")
    parser.add_argument("--model", default="policy")
    parser.add_argument("--dry_run", action="store_true", help="print the fix without writing it")
    args = parser.parse_args()
    repo = args.repo.resolve()
    row = build_row(repo, args.test, args.report)

    work = Path(tempfile.mkdtemp(prefix="fix_repo_"))
    (work / "row.jsonl").write_text(json.dumps(row) + "\n")
    command = [
        sys.executable, "scripts/environments/inference/eval_env.py", "--training_config", RECIPE,
        "--dataset", str(work / "row.jsonl"), "--split", "train",
        "--context_fields", "files", "source_files", "hidden_tests", "test_command",
        "--base_url", args.base_url, "--model", args.model, "--num_examples", "1", "--max_workers", "1",
        "--output_path", str(work / "result.json"), "--save_trajectories", str(work / "episode.jsonl"),
    ]  # fmt: skip
    subprocess.run(
        command,
        check=True,
        cwd=Path(__file__).resolve().parents[2],
        env={"HALO_SANDBOX_BACKEND": "local", **os.environ},
    )
    records = [json.loads(line) for line in (work / "episode.jsonl").read_text().splitlines()]
    record = next(r for r in records if r.get("type") == "episode" and "messages" in r)

    files, sources = json.loads(row["files"]), json.loads(row["source_files"])
    fixed, _, _ = replay_edits(files, record)
    calls = sum(1 for message in record["messages"] if message.get("role") == "tool")
    for path in sources:
        if fixed.get(path, files[path]) == files[path]:
            continue
        diff = difflib.unified_diff(
            files[path].splitlines(keepends=True), fixed[path].splitlines(keepends=True), f"a/{path}", f"b/{path}"
        )
        sys.stdout.writelines(diff)
        if not args.dry_run:
            (repo / path).write_text(fixed[path])
    verdict = "tests pass" if record.get("success") else "tests still fail"
    sys.stdout.write(f"\n{verdict} after {calls} tool calls; episode log in {work / 'episode.jsonl'}\n")


if __name__ == "__main__":
    main()
