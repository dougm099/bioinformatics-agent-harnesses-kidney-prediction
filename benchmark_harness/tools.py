"""Tool sandbox: an allowlist, a path jail, and timed code execution.

Agents get exactly four tools. Reads are jailed to the dev-data dir and the
run dir; writes only to the run dir. The hidden test set lives outside both,
so no agent tool call can reach it — isolation is structural, not a prompt
instruction. execute_python runs agent-written code by path (never a shell),
with a timeout and a scrubbed environment.

Honest limit: a stdlib-only sandbox cannot hard-block network access from
executed code. On the mini the mitigation is environmental (no route to
anything the run needs beyond localhost) plus the timeout; the jail and
the allowlist are the enforced parts.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

MAX_OUTPUT_CHARS = 4000

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "list_dir",
        "description": "List a directory inside the dev data dir or your run dir.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a file inside the dev data dir or your run dir.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "Write a file inside your run dir only.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "execute_python",
        "description": "Execute a .py file inside your run dir, with a timeout.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"},
            "args": {"type": "array", "items": {"type": "string"}}},
            "required": ["path"]}}},
]


class SandboxError(Exception):
    pass


class Sandbox:
    # Per-turn exploration cap: a Sandbox instance lives for one turn.
    # The gate smoke (2026-10-27) burned a whole run on list_dir x58 —
    # the dataset profile in the prompt is authoritative, so after a
    # few listings the tool refuses and points at the deliverable.
    MAX_LIST_DIR_PER_TURN = 3

    def __init__(self, dev_dir: Path, run_dir: Path, exec_timeout: float = 300.0,
                 exec_python: str | None = None):
        self.dev_dir = Path(dev_dir).resolve()
        self.run_dir = Path(run_dir).resolve()
        self.exec_timeout = exec_timeout
        # The interpreter agent code runs under. Defaults to the harness's
        # own interpreter; the CLI's --exec-python points it at an
        # isolated run venv so agent code never depends on (or touches)
        # the model-serving venv. Harness-side scoring (Orchestrator
        # .evaluate) uses the SAME configured interpreter.
        self.exec_python = exec_python or sys.executable
        self._list_dir_calls = 0
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def _resolve(self, raw: str, write: bool = False) -> Path:
        p = Path(raw)
        cand = p if p.is_absolute() else (self.run_dir / p)
        cand = cand.resolve()
        read_roots = (self.run_dir, self.dev_dir)
        allowed = (self.run_dir,) if write else read_roots
        if not any(cand == root or root in cand.parents for root in allowed):
            raise SandboxError(f"path escapes the sandbox: {raw}")
        return cand

    # -- tools ------------------------------------------------------------
    def list_dir(self, path: str) -> dict:
        self._list_dir_calls += 1
        if self._list_dir_calls > self.MAX_LIST_DIR_PER_TURN:
            raise SandboxError(
                "list_dir budget for this turn exhausted — the dataset "
                "profile in your prompt is authoritative; stop exploring "
                "and write your deliverable with write_file.")
        p = self._resolve(path)
        if not p.is_dir():
            raise SandboxError(f"not a directory: {path}")
        return {"entries": sorted(e.name for e in p.iterdir())}

    def read_file(self, path: str) -> dict:
        p = self._resolve(path)
        if not p.is_file():
            raise SandboxError(f"not a file: {path}")
        return {"content": p.read_text(encoding="utf-8", errors="replace")[:20000]}

    def write_file(self, path: str, content: str) -> dict:
        p = self._resolve(path, write=True)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return {"written": str(p.relative_to(self.run_dir)), "bytes": len(content)}

    def execute_python(self, path: str, args: list[str] | None = None) -> dict:
        p = self._resolve(path)
        if p.suffix != ".py" or not p.is_file():
            raise SandboxError(f"not an executable .py in the run dir: {path}")
        env = {"PATH": os.environ.get("PATH", ""), "BENCH_HARNESS": "1"}
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                [self.exec_python, str(p), *(args or [])],
                cwd=str(self.run_dir), env=env, capture_output=True,
                text=True, timeout=self.exec_timeout,
            )
            return {
                "exit_code": proc.returncode,
                "stdout": proc.stdout[-MAX_OUTPUT_CHARS:],
                "stderr": proc.stderr[-MAX_OUTPUT_CHARS:],
                "seconds": round(time.monotonic() - t0, 3),
            }
        except subprocess.TimeoutExpired:
            return {"exit_code": -1, "stdout": "",
                    "stderr": f"timeout after {self.exec_timeout}s",
                    "seconds": round(time.monotonic() - t0, 3)}

    # -- dispatch -----------------------------------------------------------
    def call(self, name: str, arguments: dict) -> dict:
        try:
            if name == "list_dir":
                return self.list_dir(arguments["path"])
            if name == "read_file":
                return self.read_file(arguments["path"])
            if name == "write_file":
                return self.write_file(arguments["path"], arguments["content"])
            if name == "execute_python":
                return self.execute_python(arguments["path"], arguments.get("args"))
            return {"error": f"unknown tool: {name}"}
        except SandboxError as e:
            return {"error": str(e)}
        except (KeyError, TypeError) as e:
            return {"error": f"bad arguments for {name}: {e}"}
