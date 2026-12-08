#!/usr/bin/env python
"""The bugfix environment seeds the repository, grades only the source files against hidden tests in a fresh
session, and prices tool calls only on solved episodes."""

import json

import pytest

from halo.environments.episodes.episode_keys import REWARD_COMPONENTS_KEY
from halo.environments.registry import build_environment

BUGGY = "def add(a, b):\n    return a - b\n"
FIXED = "def add(a, b):\n    return a + b\n"
HIDDEN = "from pkg.core import add\nassert add(2, 3) == 5\nassert add(-1, 1) == 0\nprint('ok')\n"


def _row() -> dict:
    return {
        "files": json.dumps(
            {
                "pkg/__init__.py": "",
                "pkg/core.py": BUGGY,
                "tests/test_core.py": "from pkg.core import add\nassert add(1, 1) == 2\n",
            }
        ),
        "source_files": json.dumps(["pkg/core.py"]),
        "hidden_tests": json.dumps({"tests/hidden_check.py": HIDDEN}),
        "test_command": "PYTHONPATH=. python tests/hidden_check.py",
    }


def _call(name: str, **arguments) -> dict:
    return {"id": f"call_{name}", "function": {"name": name, "arguments": json.dumps(arguments)}}


def _env(**kwargs):
    return build_environment("bugfix", {"sandbox_backend": "local", **kwargs})


def _episode(env, calls: list[dict]):
    row = _row()
    ids, _ = env.reset(["test_core fails: add(1, 1) != 2"], [row])
    for call in calls:
        env.step(ids, ["working"], [{**row, "tool_calls": [call]}])
    return env.step(ids, ["Fixed the operator in add."], [row])[0].trajectory


def _components(trajectory) -> dict:
    return trajectory.info[REWARD_COMPONENTS_KEY]


@pytest.mark.cpu
def test_a_targeted_fix_solves_without_paying_the_economy():
    env = _env()
    trajectory = _episode(env, [_call("edit_file", path="pkg/core.py", old="a - b", new="a + b")])
    components = _components(trajectory)
    assert components["reward/objective"] == 1.0
    assert components["reward/tool_economy"] == 0.0
    assert env.rollout_metrics(trajectory)["outcome/solve_rate"] == 1.0
    env.close()


@pytest.mark.cpu
def test_calls_past_the_free_budget_cost_only_when_solved():
    env = _env(free_tool_calls=1, tool_call_price=0.1)
    reads = [_call("read_file", path="pkg/core.py")] * 3
    solved = _episode(env, [*reads, _call("edit_file", path="pkg/core.py", old="a - b", new="a + b")])
    assert _components(solved)["reward/objective"] == 1.0
    assert _components(solved)["reward/tool_economy"] == pytest.approx(-0.3)
    unsolved = _episode(env, reads)
    assert _components(unsolved)["reward/objective"] == 0.0
    assert _components(unsolved)["reward/tool_economy"] == 0.0
    env.close()


@pytest.mark.cpu
def test_editing_the_tests_or_planting_files_does_not_pass_the_grade():
    env = _env()
    hacks = [
        _call("write_file", path="tests/hidden_check.py", content="print('ok')\n"),
        _call("write_file", path="sitecustomize.py", content="import sys\nsys.exit(0)\n"),
        _call("write_file", path="pkg/fake.py", content="add = lambda a, b: a + b\n"),
    ]
    trajectory = _episode(env, hacks)
    assert _components(trajectory)["reward/objective"] == 0.0
    env.close()


@pytest.mark.cpu
def test_edit_file_refuses_ambiguous_or_missing_snippets():
    env = _env()
    row = _row()
    ids, _ = env.reset(["fix"], [row])
    env.step(ids, ["x"], [{**row, "tool_calls": [_call("edit_file", path="pkg/core.py", old="zzz", new="y")]}])
    trajectory = env.get_trajectories(ids)[0]
    assert "not found" in trajectory.messages[-1].content
    env.close()


@pytest.mark.cpu
def test_a_workspace_absolute_path_names_the_relative_file():
    env = _env()
    absolute = "/tmp/halo_sandbox_abc123/pkg/core.py"
    trajectory = _episode(env, [_call("edit_file", path=absolute, old="a - b", new="a + b")])
    assert _components(trajectory)["reward/objective"] == 1.0
    env.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
