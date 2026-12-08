"""Bug-fixing environment: a small repository with one injected bug, a failing visible test as the bug report, and
hidden tests that grade the fix. The agent works through the SWE tools plus a targeted ``edit_file``.

What the grade reads, and why it cannot be gamed from inside the workspace:

- Only the repository's own source files are read back from the episode's workspace. Tests, new files and anything
  else the agent wrote never reach the grader.
- Those sources are re-run in a fresh sandbox session next to the hidden tests, so a planted ``conftest.py``,
  ``sitecustomize.py`` or edited test cannot change the verdict.

The tool economy prices a solved episode's calls past ``free_tool_calls`` (``reward/tool_economy``), capped so a
solved episode always outscores an unsolved one; unsolved episodes pay nothing, so giving up early never pays.
"""

import dataclasses
import json
import logging
import re
from typing import Any

from halo.config_validation import require_finite
from halo.environments.episodes.episode_keys import COMPLETED_KEY, CONTEXT_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.tasks.coding.swe import _ACTIVE_SESSION, SweEnvironment
from halo.environments.tools.accounting import TOTAL_TOOL_CALLS_KEY
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

logger = logging.getLogger(__name__)

FILES_KEY = "files"  # {path: content}: the repository the agent starts from, tests included
SOURCES_KEY = "source_files"  # [path]: the files a fix may change; the only ones the grader reads back
HIDDEN_TESTS_KEY = "hidden_tests"  # {path: content}: written next to the sources only at grading time
TEST_COMMAND_KEY = "test_command"  # shell command whose zero exit means solved

SOLVED_KEY = "bugfix_solved"

# A model that ran `pwd` often passes the sandbox's absolute path back; it names a file in the workspace all the same.
_WORKSPACE_PREFIX = re.compile(r"^(?:.*/halo_sandbox_[^/]+/|/workspace/|\./)")
_PATH_TOOLS = ("read_file", "write_file", "edit_file", "list_files")


def _relative_path(path: str) -> str:
    return _WORKSPACE_PREFIX.sub("", path, count=1) if isinstance(path, str) else path


def _decode(value: Any) -> Any:
    """Dataset columns arrive as JSON strings (Arrow cannot hold a free-form dict column across rows)."""
    return json.loads(value) if isinstance(value, str) else value


class BugFixEnvironment(SweEnvironment):
    DEFAULT_MAX_TURNS = 12
    SHAPING_COMPONENTS = ("tool_economy",)

    SYSTEM_PROMPT = """You are an expert software engineer fixing a bug in a small Python repository. The repository is already in your workspace.

Tools: list_files, read_file, edit_file (replace one exact snippet), write_file, run_bash_command, run_code. File paths are relative to the repository root (for example `pkg/core.py`), and commands run there.

Work efficiently: every tool call costs time. Read only what you need, make the smallest correct fix with edit_file, run the failing test once to confirm, then reply with a one-line summary of the fix and stop calling tools. Do not modify or delete tests: only the source files are graded, against tests you cannot see."""

    def __init__(
        self,
        free_tool_calls: int = 3,
        tool_call_price: float = 0.04,
        tool_economy_cap: float = 0.4,
        grade_timeout: float = 60.0,
        system_prompt: str | None = None,
        **kwargs,
    ):
        require_finite(
            type(self).__name__,
            ge=0,
            tool_call_price=tool_call_price,
            tool_economy_cap=tool_economy_cap,
            free_tool_calls=free_tool_calls,
        )
        require_finite(type(self).__name__, gt=0, grade_timeout=grade_timeout)
        if tool_economy_cap >= 1.0:
            raise ValueError("tool_economy_cap must stay below 1, so a solved episode outscores an unsolved one")
        kwargs.setdefault("requires_answer", False)
        super().__init__(
            extra_tools=self._edit_tool(),
            system_prompt=system_prompt or self.SYSTEM_PROMPT,
            # The grade comes from _grade_episode below; this only satisfies the parent's grader check.
            test_function=lambda trajectory: False,
            **kwargs,
        )
        self._accept_workspace_paths()
        self.free_tool_calls = int(free_tool_calls)
        self.tool_call_price = float(tool_call_price)
        self.tool_economy_cap = float(tool_economy_cap)
        self.grade_timeout = float(grade_timeout)

    def _accept_workspace_paths(self) -> None:
        """File tools take a workspace-absolute path as the relative one it names; any other absolute path still
        fails as unsafe."""
        for name in _PATH_TOOLS:
            tool = self.registry.get(name)
            if tool is None or tool.handler is None:
                continue
            handler = tool.handler
            key = "directory" if name == "list_files" else "path"

            def relative(*args, _handler=handler, _key=key, **kwargs):
                if _key in kwargs:
                    kwargs[_key] = _relative_path(kwargs[_key])
                return _handler(*args, **kwargs)

            self.registry.register(dataclasses.replace(tool, handler=relative))

    @staticmethod
    def _edit_tool() -> NativeToolRegistry:
        def edit_file(path: str, old: str, new: str) -> str:
            session = _ACTIVE_SESSION.get()
            if session is None:
                raise RuntimeError("edit_file called outside an episode")
            content = session.read_file(path)
            if content is None:
                return f"Error: File not found: {path}"
            count = content.count(old)
            if count == 0:
                return f"Error: the snippet to replace was not found in {path}; read the file and copy it exactly."
            if count > 1:
                return f"Error: the snippet occurs {count} times in {path}; include more surrounding lines."
            session.write_file(path, content.replace(old, new, 1))
            return f"Edited {path}: replaced 1 snippet ({len(old)} -> {len(new)} chars)."

        registry = NativeToolRegistry()
        registry.register(
            NativeTool(
                name="edit_file",
                description=(
                    "Replace one exact, unique snippet of a file in the workspace with new text. Cheaper and safer "
                    "than rewriting the whole file with write_file."
                ),
                parameters=[
                    ToolParameter("path", "string", "File path relative to the workspace"),
                    ToolParameter("old", "string", "The exact text to replace; it must occur exactly once"),
                    ToolParameter("new", "string", "The replacement text"),
                ],
                handler=edit_file,
            )
        )
        return registry

    def _session_for(self, trajectory: Trajectory):
        """The episode's session, seeded with the task's repository the first time a tool reaches for it."""
        episode_id = trajectory.info["episode_id"]
        fresh = episode_id not in self._sessions
        session = super()._session_for(trajectory)
        if fresh:
            context = trajectory.info.get(CONTEXT_KEY) or {}
            for path, content in (_decode(context.get(FILES_KEY)) or {}).items():
                session.write_file(path, content)
        return session

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        if self.objective_term is None or not trajectory.info.get(COMPLETED_KEY):
            return EpisodeGrade(0.0)
        ctx = context or trajectory.info.get(CONTEXT_KEY) or {}
        files = _decode(ctx.get(FILES_KEY)) or {}
        sources = _decode(ctx.get(SOURCES_KEY)) or []
        hidden = _decode(ctx.get(HIDDEN_TESTS_KEY)) or {}
        command = ctx.get(TEST_COMMAND_KEY)
        if not files or not sources or not hidden or not command:
            return self._invalid_grade(trajectory, "row lacks files, source_files, hidden_tests or test_command")

        # The agent's versions of the source files only; an episode that never touched a tool keeps the originals.
        episode_session = self._sessions.get(trajectory.info.get("episode_id"))
        edited = {}
        for path in sources:
            content = episode_session.read_file(path) if episode_session is not None else None
            edited[path] = files.get(path, "") if content is None else content

        grader = self.sandbox.open_session()
        try:
            for path, content in files.items():
                if path in edited or not path.endswith(".py") or "/tests/" in f"/{path}":
                    continue
                grader.write_file(path, content)  # untouched non-test support files (package __init__, data)
            for path, content in edited.items():
                grader.write_file(path, content)
            for path, content in hidden.items():
                grader.write_file(path, content)
            result = grader.run(command, timeout=self.grade_timeout, language="bash")
        finally:
            grader.close()
        if result.error is not None:
            return self._invalid_grade(trajectory, f"grader sandbox failed: {result.error}")
        solved = result.ok
        trajectory.info[SOLVED_KEY] = solved
        if not solved:
            return EpisodeGrade(0.0, shaping={"tool_economy": 0.0})
        calls = int(trajectory.info.get(TOTAL_TOOL_CALLS_KEY, 0))
        cost = min(self.tool_economy_cap, self.tool_call_price * max(0, calls - self.free_tool_calls))
        return EpisodeGrade(1.0, shaping={"tool_economy": -cost})

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        calls = float(trajectory.info.get(TOTAL_TOOL_CALLS_KEY, 0))
        solved = bool(trajectory.info.get(SOLVED_KEY))
        metrics[SOLVE_RATE_KEY] = float(solved)  # the verdict evals count as solved, whatever the shaped reward
        metrics["episode/bugfix_tool_calls"] = calls
        if solved:
            metrics["episode/bugfix_tool_calls_when_solved"] = calls
        return metrics
