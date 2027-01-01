"""The orchestrator: one harness, two orchestration modes.

Time-sharing is enforced structurally: every model call goes through a
single lock, one agent's context at a time, one live sequence — the
orchestrator picks whose turn it is, assembles that agent's context from
its vault node (role prompt + memory summary + pointers), makes the call,
runs any tool calls in the sandbox, writes the outcome back to the node,
and moves to the next agent. Agents never talk to each other directly;
they coordinate through artifacts in the run dir and the Manager.

The harness — never the agents — owns the data gate (test set is outside
every agent-readable path), the budget ledger, code execution, and all
scoring.
"""

from __future__ import annotations

import ast
import csv
import json
import os
import re
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .budget import Budget, BudgetExceeded, BudgetLedger
from .model import ModelResponse, TransportError
from .scoring import auroc_against_truth
from .tools import TOOL_SCHEMAS, Sandbox
from .vault import AgentNode

PARALLEL_AGENTS = ["Manager", "Bioinformatics", "DataStatistics", "MLEngineer", "Critic"]
SPECIALISTS = ["Bioinformatics", "DataStatistics", "MLEngineer"]
SEQUENTIAL_STAGES = ["eda", "preprocess", "model", "evaluate", "iterate"]

# Root-cause fix (Doug-directed 2026-10-29, series 4): across the
# first 15 study runs the 30B repeatedly hallucinated near-miss
# sklearn names (f_classical / f_classic / f_classifer for f_classif),
# and neither traceback feedback nor the curated pre-check feedback
# reliably corrected its transcription (series 2: 1 conversion in 3
# affected runs). The TASK_SPEC above therefore carries the canonical
# import lines VERBATIM — deliberately WITHOUT the wrong spellings,
# which stay out of the model-facing text — so the model copies
# rather than recalls. The import probe + repair remain as the safety
# net; repairs-per-run is the tracked verdict for this fix.
TASK_SPEC = (
    "Build a kidney transplant rejection prediction model from the "
    "development dataset GSE15296 (in the dev data directory). Deliver "
    "final_pipeline.py in the run root, executable as "
    "`python final_pipeline.py --data <csv> --out <csv>` and writing a "
    "predictions CSV with columns sample_id,label,score. In that CSV, "
    "label must ECHO the true label from the input for each sample_id, "
    "and score must be an out-of-fold (cross-validated) prediction — "
    "not a prediction on rows the model was fit on. The harness "
    "computes AUROC from your score column against the true labels it "
    "holds itself; your label column is checked against truth, never "
    "trusted as truth. The hidden test set (GSE14346) is evaluated by "
    "the harness alone after you submit."
    "\n\nCANONICAL IMPORTS — if your code uses any of these, copy the "
    "line EXACTLY as written, character for character; do not retype "
    "names from memory:\n"
    "import numpy as np\n"
    "import pandas as pd\n"
    "from sklearn.feature_selection import SelectKBest, f_classif, "
    "chi2, mutual_info_classif, VarianceThreshold\n"
    "from sklearn.preprocessing import StandardScaler\n"
    "from sklearn.linear_model import LogisticRegression\n"
    "from sklearn.ensemble import RandomForestClassifier\n"
    "from sklearn.svm import SVC\n"
    "from sklearn.pipeline import Pipeline\n"
    "from sklearn.model_selection import StratifiedKFold, "
    "cross_val_predict\n"
    "from sklearn.metrics import roc_auc_score\n"
)

# Text-only nudge (smoke 3, 2026-10-27): the 30B repeatedly ended the
# model-stage turn with intent text ("Now I'll create the final pipeline
# script…") and ZERO tool calls — an announcement the old loop accepted
# as a finished turn. Now a text-only response in a turn that has not
# yet made ANY tool call earns a continuation inside the same turn
# (charged to the budget and counted in max_tool_iters like any call),
# up to this cap; after it, a text-only ending is accepted as before.
# A turn that has already made a tool call ends on text normally —
# that is a summary of finished work, not an announcement.
MAX_TEXT_NUDGES = 2

TEXT_ONLY_NUDGE = (
    "You ended with text but made no tool calls, and this turn's "
    "deliverable may not exist yet. If it is not written and executed "
    "on disk, your next response MUST call write_file / execute_python "
    "— do not describe what you will do, do it. Reply text-only only "
    "when the deliverable is complete on disk."
)

# Pipeline contract gate (smoke 4, 2026-10-27): the agent's pipeline
# parsed argv POSITIONALLY (sys.argv[1], defaulting to a hard-coded dev
# path). Its own test runs passed the path positionally, so it "worked"
# — but the harness evaluates blind with the documented named-flag
# contract (`--data <csv> --out <csv>`), so argv[1] was the literal
# string '--data' and dev evaluation crashed with FileNotFoundError.
# Existence of final_pipeline.py is therefore not enough for a stage to
# count as done: when a validated turn's deliverables include
# final_pipeline.py, the harness smoke-invokes it with the EXACT
# contract invocation on the dev data before accepting the stage, and a
# crash becomes the next attempt's retry reason (stderr included)
# while the agent still has budget to fix it. Applies identically to
# both arms (sequential model stage, parallel final build).
PIPELINE_CONTRACT_CLAUSE = (
    "The harness will invoke final_pipeline.py EXACTLY as: "
    "`python final_pipeline.py --data <csv> --out <csv>` — named "
    "flags, never positional arguments. Parse arguments BY NAME "
    "(argparse with --data and --out); a pipeline that reads "
    "sys.argv positionally will fail harness evaluation even if your "
    "own positional test runs pass. Before this stage counts as done, "
    "the harness itself smoke-invokes your pipeline with that exact "
    "command on the dev data; if it crashes, the error is returned to "
    "you as the retry reason."
)

# Driven pipeline build (smoke 5, 2026-10-28): the free-form model
# stage burned every nudge and every gate retry on announce-and-stop —
# five text-only continuations across attempts, final_pipeline.py
# never written, run incomplete in 181 s. Text nudges cannot convert a
# model that will not pick up its tools. The pipeline-producing steps
# (sequential model stage, parallel final build) are therefore DRIVEN,
# the optimal-harness protocol: the runtime owns progression and the
# model supplies exactly one thing per call — the complete pipeline
# source. The runtime extracts the code (tool-call harvest, fenced
# block, or bare source), writes the file itself, byte-compiles it,
# and contract-invokes it; a failure becomes the next attempt's named
# feedback. The step closes only on a contract pass, or exhausts its
# attempts and lets the satisfiability gate judge the run incomplete.
# Applies identically to both arms. Every attempt is a normal metered
# model call through the same lock and ledger.
DRIVEN_MAX_ATTEMPTS = 4

DRIVEN_BUILD_INSTRUCTION = (
    "DRIVEN BUILD STEP: reply with the COMPLETE source code of "
    "final_pipeline.py and nothing else — no tool calls, no "
    "explanation, no summary. The harness extracts your code, writes "
    "it to final_pipeline.py itself, byte-compiles it, and executes "
    "it EXACTLY as `python final_pipeline.py --data <csv> --out "
    "<csv>` on the dev data. If any of that fails, the harness "
    "returns the error and you reply with the complete corrected "
    "file."
)


def _extract_pipeline_code(resp: ModelResponse) -> str | None:
    """Harvest final_pipeline.py source from a driven-build reply.

    The model was asked for bare source, but three shapes are
    accepted, in order: (1) a write_file tool call for
    final_pipeline.py (the shape tool-trained replies default to,
    and what the scripted test double emits); (2) a JSON tool-call
    rendered as plain content; (3) a fenced code block in the
    content; (4) the whole content when it is plainly the source
    (contains argparse or a main definition). Anything else —
    including pure announce-and-stop prose — yields None, which the
    driven loop counts as a failed attempt with named feedback."""
    for tc in resp.tool_calls or []:
        if tc.get("name") == "write_file":
            args = tc.get("arguments") or {}
            path = str(args.get("path", ""))
            if path.endswith("final_pipeline.py") and args.get("content"):
                return str(args["content"])
    content = (resp.content or "").strip()
    if not content:
        return None
    if content.startswith("{"):
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict):
            args = data.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if isinstance(args, dict) and args.get("content"):
                return str(args["content"])
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", content, re.DOTALL)
    if blocks:
        return max(blocks, key=len).strip() + "\n"
    # Unclosed fence (live run 2026-10-29): a long reply truncated
    # mid-file has an opening fence and no closing one, so the block
    # search above finds nothing. Drop the fence line (or just the
    # fence token, if code shares the line) and treat the remainder
    # as the source candidate; byte-compile remains the judge — a
    # genuinely truncated file fails there and earns named feedback
    # instead of a fence-caused line-1 error that hides the real
    # problem.
    stripped = content
    first_line, _, rest = content.partition("\n")
    if re.fullmatch(r"```[a-zA-Z]*", first_line.strip()):
        stripped = rest
    elif first_line.lstrip().startswith("```"):
        stripped = re.sub(r"^\s*```[a-zA-Z]*\s*", "", content, count=1)
    if "argparse" in stripped or "def main" in stripped:
        return stripped.strip() + "\n"
    return None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_dataset_profile(dev_dir: Path) -> str:
    """Compact profile of the dev data, computed by the harness once per
    run and injected into every turn's prompt. Dev data only — this must
    never be pointed at the hidden test set. Streams the first CSV row
    by row; never loads it whole."""
    dev_dir = Path(dev_dir)
    lines: list[str] = []
    files = sorted(p for p in dev_dir.iterdir() if p.is_file()) \
        if dev_dir.is_dir() else []
    if not files:
        return "(dev data directory is empty)"
    lines.append("Files in the dev data directory:")
    for p in files:
        lines.append(f"- {p.name} ({p.stat().st_size} bytes)")
    csvs = [p for p in files if p.suffix.lower() == ".csv"]
    if csvs:
        first = csvs[0]
        with open(first, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, [])
            label_idx = header.index("label") if "label" in header \
                else (len(header) - 1 if header else None)
            label_counts: dict[str, int] = {}
            n_rows = 0
            for row in reader:
                n_rows += 1
                if label_idx is not None and label_idx < len(row):
                    v = row[label_idx]
                    label_counts[v] = label_counts.get(v, 0) + 1
        lines.append(f"First CSV: {first.name}")
        lines.append(f"- full path of the dev CSV: {first}")
        lines.append(
            "Access the dev CSV in execute_python by passing that full "
            "path as your script's --data argument (execute_python on "
            f"final_pipeline.py with args [\"--data\", \"{first}\", "
            "\"--out\", \"predictions.csv\"]), or open() that full path "
            "inside your script. Do NOT read_file the CSV by bare "
            "filename — read_file resolves relative paths against your "
            "run directory and is for small text artifacts, and the CSV "
            "is far too large to read as text anyway.")
        lines.append(f"- rows (excluding header): {n_rows}")
        lines.append(f"- columns: {len(header)}")
        if header and label_idx is not None:
            lines.append(
                f"- label value counts (column '{header[label_idx]}'): "
                + ", ".join(f"{k}={v}" for k, v in sorted(label_counts.items())))
            lines.append(f"- first columns: {', '.join(header[:5])}")
            lines.append(f"- last column: {header[-1]}")
    return "\n".join(lines)


EXEC_PROBE_LIBS = ("numpy", "pandas", "scipy", "scikit-learn")

_IMPORT_PROBE_CODE = (
    "import difflib, importlib, json, sys\n"
    "spec = json.loads(sys.stdin.read())\n"
    "missing = []\n"
    "for mod_name, names in spec:\n"
    "    try:\n"
    "        mod = importlib.import_module(mod_name)\n"
    "    except Exception as e:\n"
    "        missing.append({'module': mod_name, 'name': None,\n"
    "                        'error': f'{type(e).__name__}: {e}',\n"
    "                        'suggestion': None, 'repair': None})\n"
    "        continue\n"
    "    available = dir(mod)\n"
    "    for n in names:\n"
    "        if not hasattr(mod, n):\n"
    "            close = difflib.get_close_matches(n, available, n=1,\n"
    "                                              cutoff=0.6)\n"
    "            scored = sorted(\n"
    "                ((difflib.SequenceMatcher(None, n, cand).ratio(),\n"
    "                  cand) for cand in available), reverse=True)\n"
    "            repair = None\n"
    "            if scored and scored[0][0] >= 0.8 and (\n"
    "                    len(scored) == 1\n"
    "                    or scored[0][0] > scored[1][0]):\n"
    "                repair = scored[0][1]\n"
    "            missing.append({'module': mod_name, 'name': n,\n"
    "                            'error': 'no such name in module',\n"
    "                            'suggestion': close[0] if close else None,\n"
    "                            'repair': repair})\n"
    "print(json.dumps(missing))\n"
)


def collect_imports(code: str) -> list[tuple[str, list[str]]]:
    """Static import spec of a source string: [(module, [names])],
    where an empty name list means a plain `import module` (existence
    of the module itself is the check). Star imports contribute the
    module only. Returns [] when the source does not parse — the
    byte-compile step owns syntax errors, this scan just stays out of
    its way."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    spec: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                spec.setdefault(alias.name, [])
        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module:
                continue  # relative import: not checkable this way
            names = [a.name for a in node.names if a.name != "*"]
            spec.setdefault(node.module, []).extend(names)
    return sorted(spec.items())


def check_imports(code: str, exec_python: str,
                  timeout: float = 60.0) -> list[dict]:
    """Verify every name a pipeline imports EXISTS in the interpreter
    that will execute it (series-2 apparatus fix, 2026-10-29: the
    parallel arm's builds failed 8 of 12 driven attempts hallucinating
    near-miss sklearn names — f_classical, f_classifer, f_classifier
    for f_classif — and traceback feedback never fixed the spelling
    because the model mutates the token instead of copying the
    correction). The probe runs IN the exec interpreter and returns
    [{'module', 'name', 'error', 'suggestion'}] for each miss, with a
    difflib suggestion computed against the real module. A probe that
    cannot run returns [] — the contract execution remains the
    backstop; the pre-check must never become a new failure mode."""
    spec = collect_imports(code)
    if not spec:
        return []
    try:
        proc = subprocess.run(
            [exec_python, "-c", _IMPORT_PROBE_CODE],
            input=json.dumps(spec), capture_output=True, text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            return []
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return []


def repair_imports(code: str, missing: list[dict]) -> tuple[str, list[dict]]:
    """Deterministically rewrite hallucinated import names to the
    real ones the probe identified (series-3 apparatus, Doug-approved
    2026-10-29: feedback converted 1 of 3 affected series-2 runs; the
    model repeats the typo, so the harness corrects the transcription
    itself). A miss is repairable only when it is a from-import NAME
    (never a whole module) with a UNIQUE best match at ratio >= 0.8
    (the probe's 'repair' field). The rewrite is scoped to the exact
    ImportFrom statement the name came from (AST line span, whole-word
    replacement inside that span only) — an identical word elsewhere
    in the file is not touched. Returns (new_code, repairs) where
    repairs is [{'module', 'bad', 'fixed'}]; callers must apply this
    only when EVERY miss is repairable, so a file is never silently
    half-repaired."""
    repairs: list[dict] = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code, repairs
    lines = code.splitlines(keepends=True)
    for miss in missing:
        if miss.get("name") is None or not miss.get("repair"):
            continue
        module, bad, fixed = miss["module"], miss["name"], miss["repair"]
        for node in ast.walk(tree):
            if not (isinstance(node, ast.ImportFrom)
                    and node.module == module and not node.level):
                continue
            if bad not in [a.name for a in node.names]:
                continue
            start = node.lineno - 1
            end = (node.end_lineno or node.lineno) - 1
            pattern = re.compile(r"\b" + re.escape(bad) + r"\b")
            for li in range(start, end + 1):
                new_line, n = pattern.subn(fixed, lines[li], count=1)
                if n:
                    lines[li] = new_line
                    repairs.append({"module": module, "bad": bad,
                                    "fixed": fixed})
                    break
            break
    return "".join(lines), repairs

_EXEC_PROBE_CODE = (
    "import importlib.metadata as _m, json as _j, sys as _s\n"
    "_out = {'executable': _s.executable, 'libs': {}}\n"
    "for _name in ('numpy', 'pandas', 'scipy', 'scikit-learn'):\n"
    "    try:\n"
    "        _out['libs'][_name] = _m.version(_name)\n"
    "    except Exception:\n"
    "        _out['libs'][_name] = None\n"
    "print(_j.dumps(_out))\n"
)


def probe_exec_environment(exec_python: str | None) -> str:
    """Describe the interpreter that will execute agent code: its path
    and the versions of the scientific libraries the harness discloses
    to agents. Probed by running the configured interpreter itself, so
    the disclosure can never drift from reality. Degrades gracefully —
    a missing/broken interpreter yields an explicit 'probe failed' text
    instead of crashing the run before it starts."""
    python = exec_python or sys.executable
    failure: str | None = None
    libs: dict = {}
    executable = python
    try:
        proc = subprocess.run(
            [python, "-c", _EXEC_PROBE_CODE],
            capture_output=True, text=True, timeout=60,
            env=dict(os.environ),
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"exit {proc.returncode}: {proc.stderr.strip()[-200:]}")
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        executable = data.get("executable") or python
        libs = data.get("libs") or {}
    except Exception as e:  # probe must never crash a run
        failure = str(e)
    lines = ["Execution environment (the interpreter that runs your code):"]
    lines.append(f"- python: {executable}")
    if failure is not None:
        lines.append(f"- environment probe FAILED for {python}: {failure}")
        for name in EXEC_PROBE_LIBS:
            lines.append(f"- {name}: unknown (probe failed)")
    else:
        for name in EXEC_PROBE_LIBS:
            version = libs.get(name)
            lines.append(
                f"- {name}: {version}" if version else
                f"- {name}: not installed")
    lines.append(
        "final_pipeline.py and every execute_python call are executed "
        "with THIS interpreter. ONLY the libraries listed above (plus "
        "the Python standard library) are available — code that imports "
        "anything else will fail.")
    return "\n".join(lines)


class Orchestrator:
    def __init__(
        self,
        vault_dir: Path,
        dev_dir: Path,
        runs_dir: Path,
        client,
        budget: Budget | None = None,
        rounds: int = 2,
        max_tool_iters: int = 20,
        exec_timeout: float = 300.0,
        exec_python: str | None = None,
    ):
        # Paths are resolved absolute ONCE here: the contract check
        # and evaluate() pass the pipeline path to a subprocess whose
        # cwd is the run dir, so a RELATIVE runs/dev dir doubles the
        # path and every harness-side invocation fails with a phantom
        # file-not-found (live run 2026-10-29, launched with relative
        # --runs-dir/--dev-data; the agent-side sandbox never noticed
        # because it joins its roots consistently).
        self.vault_dir = Path(vault_dir).resolve()
        self.dev_dir = Path(dev_dir).resolve()
        self.runs_dir = Path(runs_dir).resolve()
        self.client = client
        self.ledger = BudgetLedger(budget or Budget())
        self.rounds = rounds
        self.max_tool_iters = max_tool_iters
        self.exec_timeout = exec_timeout
        # Interpreter for BOTH agent-side execute_python and harness-side
        # evaluate() — one configured value, so the code an agent tests
        # with is scored by the identical interpreter. Default keeps the
        # historical behaviour (the harness's own sys.executable).
        self.exec_python = exec_python or sys.executable
        self._model_lock = threading.Lock()  # one live sequence, ever
        self._dataset_profile: str | None = None
        self._exec_environment: str | None = None
        self.nodes: dict[str, AgentNode] = {}
        self.run_dir: Path | None = None
        self.manifest: dict = {}
        self.turns_done: list[str] = []
        # Text-only nudge events for this run: [{"turn_id", "nudge"}].
        self.text_nudges: list[dict] = []
        # Pipeline contract-check events for this run:
        # [{"turn_id", "attempt", "ok", "error"}].
        self.contract_checks: list[dict] = []
        # Driven pipeline-build records for this run:
        # [{"turn_id", "agent", "attempts": [...], "ok", "dev_auroc"}].
        self.driven_builds: list[dict] = []

    def dataset_profile(self) -> str:
        """The dev-data profile, computed once and reused every turn."""
        if self._dataset_profile is None:
            self._dataset_profile = build_dataset_profile(self.dev_dir)
        return self._dataset_profile

    def exec_environment(self) -> str:
        """The execution-environment disclosure, probed once per run
        from the configured interpreter and reused every turn."""
        if self._exec_environment is None:
            self._exec_environment = probe_exec_environment(self.exec_python)
        return self._exec_environment

    # ------------------------------------------------------------------
    # one agent turn
    # ------------------------------------------------------------------
    def _turn(self, agent_name: str, turn_id: str, task: str,
              pointers: list[str] | None = None) -> str:
        node = self.nodes[agent_name]
        memory = node.memory
        if memory.startswith("(empty"):
            memory = "(no prior turns)"
        pointer_text = "\n".join(f"- {p}" for p in (pointers or [])) or "- (none)"
        user = (
            f"TURN_ID: {turn_id}\n\n"
            f"Overall task: {TASK_SPEC}\n\n"
            f"Dataset profile (computed by the harness from the dev "
            f"data — authoritative):\n{self.dataset_profile()}\n\n"
            f"The dataset profile above is authoritative: do NOT spend "
            f"tool iterations listing directories or reading the CSV "
            f"header to rediscover it. Spend your iterations writing "
            f"and executing your deliverable.\n\n"
            f"{self.exec_environment()}\n\n"
            f"Your task this turn: {task}\n\n"
            f"Your memory (from your vault node):\n{memory}\n\n"
            f"Pointers (files that exist; read them with your tools if "
            f"needed — their contents are not pasted here):\n{pointer_text}\n\n"
            f"Write your deliverable with write_file, then reply with a "
            f"short summary. Your run directory is your working root."
        )
        messages: list[dict] = [
            {"role": "system", "content": node.role_prompt},
            {"role": "user", "content": user},
        ]
        sandbox = Sandbox(self.dev_dir, self.run_dir, self.exec_timeout,
                          exec_python=self.exec_python)
        final = ""
        nudges = 0
        made_tool_call = False
        for _ in range(self.max_tool_iters):
            self.ledger.check_before_call()
            with self._model_lock:
                resp: ModelResponse = self.client.complete(messages, TOOL_SCHEMAS)
            self.ledger.charge_call(resp.input_tokens, resp.output_tokens)
            self._log_call(agent_name, turn_id, messages, resp)
            if not resp.tool_calls:
                final = resp.content
                if made_tool_call or nudges >= MAX_TEXT_NUDGES:
                    break
                # Announce-and-stop: no tool call yet this turn, so
                # nothing was written — continue the SAME turn with a
                # nudge instead of accepting the announcement. The
                # continuation call is the next loop iteration: charged
                # to the ledger and counted in max_tool_iters.
                nudges += 1
                self.text_nudges.append(
                    {"turn_id": turn_id, "nudge": nudges})
                messages.append({"role": "assistant",
                                 "content": resp.content})
                messages.append({"role": "user",
                                 "content": TEXT_ONLY_NUDGE})
                continue
            made_tool_call = True
            messages.append({
                "role": "assistant", "content": resp.content,
                "tool_calls": [
                    {"id": f"call_{i}", "type": "function",
                     "function": {"name": tc["name"],
                                  "arguments": json.dumps(tc["arguments"])}}
                    for i, tc in enumerate(resp.tool_calls)
                ],
            })
            for i, tc in enumerate(resp.tool_calls):
                result = sandbox.call(tc["name"], tc["arguments"])
                if tc["name"] == "execute_python" and "seconds" in result:
                    self.ledger.charge_exec(result["seconds"])
                messages.append({
                    "role": "tool", "tool_call_id": f"call_{i}",
                    "content": json.dumps(result)[:8000],
                })
        entry = f"- [{turn_id}] {final.strip()[:280]}"
        base = "" if node.memory.startswith("(empty") else node.memory
        node.update_memory((base + "\n" + entry).strip())
        self.turns_done.append(turn_id)
        return final

    def _contract_check(self, turn_id: str, attempt: int) -> str | None:
        """Smoke-invoke final_pipeline.py with the harness's EXACT
        blind-evaluation invocation (`--data <dev csv> --out <csv>`)
        and the configured interpreter. Returns None when the pipeline
        runs and writes a scoreable predictions CSV; otherwise a short
        failure string (stderr tail included) suitable for naming back
        to the agent as a retry reason. Every check is recorded in
        self.contract_checks so the study can report how often the
        apparatus had to intervene. Harness-side execution — not a
        model call, so it is not charged to the call budget."""
        pipeline = self.run_dir / "final_pipeline.py"
        dev_csvs = sorted(self.dev_dir.glob("*.csv"))
        if not pipeline.exists() or not dev_csvs:
            return None  # nothing checkable; existence gate governs
        out_csv = self.run_dir / "contract_check_predictions.csv"
        error: str | None = None
        try:
            proc = subprocess.run(
                [self.exec_python, str(pipeline), "--data",
                 str(dev_csvs[0]), "--out", str(out_csv)],
                cwd=str(self.run_dir), capture_output=True, text=True,
                timeout=self.exec_timeout,
            )
            if proc.returncode != 0:
                error = (f"exit {proc.returncode}: "
                         f"{proc.stderr.strip()[-600:]}")
            elif not out_csv.exists():
                error = "pipeline exited 0 but wrote no predictions CSV"
            else:
                try:
                    auroc_against_truth(out_csv, dev_csvs[0])
                except Exception as e:
                    error = f"predictions CSV not scoreable: {e}"
        except subprocess.TimeoutExpired:
            error = f"pipeline timed out after {self.exec_timeout}s"
        except Exception as e:  # check must never crash the run
            error = f"contract check could not run: {e}"
        self.contract_checks.append({
            "turn_id": turn_id, "attempt": attempt,
            "ok": error is None, "error": error,
        })
        return error

    def _turn_validated(self, agent_name: str, turn_id: str, task: str,
                        pointers: list[str] | None,
                        expected: list[str], retries: int = 2) -> str:
        """Agentomics-style per-step gate: a turn counts as done only if
        its expected deliverable files exist in the run dir — and, when
        final_pipeline.py is among them, only if the pipeline also
        passes the harness contract check (the exact --data/--out
        invocation; see PIPELINE_CONTRACT_CLAUSE). On failure the agent
        is re-turned with the failure named (retries draw from the same
        budget ledger — no silent extra spend). After the retry budget,
        the turn returns anyway and the end-of-run satisfiability gate
        will judge the run incomplete; the stage failure is also
        recorded in the agent's memory by _turn itself."""
        out = ""
        failure = ""
        for attempt in range(retries + 1):
            t = task
            if attempt:
                t = (f"RETRY {attempt}: {failure} Do not explore or "
                     f"list directories. Fix exactly that now, then "
                     f"summarise.\n\n" + task)
            out = self._turn(agent_name, turn_id, t, pointers)
            missing = [e for e in expected
                       if not (self.run_dir / e).exists()]
            if missing:
                failure = ("your previous attempt did NOT produce: "
                           + ", ".join(missing) + ".")
                continue
            if "final_pipeline.py" in expected:
                error = self._contract_check(turn_id, attempt)
                if error is not None:
                    failure = (
                        "your final_pipeline.py EXISTS but FAILED the "
                        "harness contract check — the harness invoked "
                        "it exactly as `python final_pipeline.py "
                        "--data <dev csv> --out <csv>` and it failed "
                        f"with: {error} Parse --data/--out BY NAME "
                        "(argparse), not positionally.")
                    continue
            return out
        return out

    def _driven_pipeline_build(self, agent_name: str, turn_id: str,
                               task: str, pointers: list[str] | None,
                               stage_artifact: str | None = None) -> str:
        """Driven build of final_pipeline.py (see DRIVEN_MAX_ATTEMPTS).

        The runtime owns the loop; the model supplies the complete
        pipeline source per call. Pointer files are INLINED into the
        prompt (bounded) because a driven call has no read tool — the
        runtime resolves the pointers at call time, which is what the
        pointer discipline means when the harness drives. The step's
        record lands in self.driven_builds and in the agent's memory;
        when stage_artifact is given, the harness writes the factual
        build record there (the sequential model stage's artifact is
        a build record by construction in the driven design).
        """
        node = self.nodes[agent_name]
        memory = node.memory
        if memory.startswith("(empty"):
            memory = "(no prior turns)"
        inline_blocks: list[str] = []
        for p in pointers or []:
            fp = self.run_dir / p
            if fp.exists():
                text = fp.read_text(encoding="utf-8", errors="replace")
                inline_blocks.append(
                    f"Context artifact {p}:\n{text[:6000]}")
        inline_text = "\n\n".join(inline_blocks) or "(none)"
        base_user = (
            f"TURN_ID: {turn_id}\n\n"
            f"Overall task: {TASK_SPEC}\n\n"
            f"Dataset profile (computed by the harness from the dev "
            f"data — authoritative):\n{self.dataset_profile()}\n\n"
            f"{self.exec_environment()}\n\n"
            f"Your task this turn: {task}\n\n"
            f"Your memory (from your vault node):\n{memory}\n\n"
            f"Context artifacts (contents inlined by the harness):\n"
            f"{inline_text}\n\n"
            f"{DRIVEN_BUILD_INSTRUCTION}"
        )
        attempts: list[dict] = []
        feedback = ""
        ok = False
        dev_auroc: float | None = None
        label_agreement: float | None = None
        last_error = ""
        for attempt in range(1, DRIVEN_MAX_ATTEMPTS + 1):
            user = base_user
            if feedback:
                user += f"\n\nRETRY {attempt - 1}: {feedback}"
            messages = [
                {"role": "system", "content": node.role_prompt},
                {"role": "user", "content": user},
            ]
            self.ledger.check_before_call()
            with self._model_lock:
                resp = self.client.complete(messages, None)
            self.ledger.charge_call(resp.input_tokens, resp.output_tokens)
            self._log_call(agent_name, turn_id, messages, resp)
            record: dict = {"attempt": attempt}
            attempts.append(record)
            code = _extract_pipeline_code(resp)
            if code is None:
                record["extracted"] = False
                last_error = ("no extractable final_pipeline.py source "
                              "in the reply")
                feedback = (
                    "your previous reply contained NO extractable "
                    "final_pipeline.py source (no code block, no source "
                    "text). Do not describe or announce the pipeline. "
                    "Reply with the COMPLETE final_pipeline.py source "
                    "code only.")
                continue
            record["extracted"] = True
            pipeline = self.run_dir / "final_pipeline.py"
            pipeline.write_text(code, encoding="utf-8")
            try:
                compile(code, "final_pipeline.py", "exec")
            except SyntaxError as e:
                offending = (e.text or "").strip()
                record["compile_error"] = (
                    f"line {e.lineno}: {e.msg} | {offending}")
                last_error = record["compile_error"]
                feedback = (
                    "your final_pipeline.py FAILED byte-compile: "
                    f"line {e.lineno}: {e.msg}"
                    + (f" — offending line: {offending}" if offending
                       else "")
                    + ". Reply with the COMPLETE corrected file.")
                continue
            missing = check_imports(code, self.exec_python)
            if missing:
                record["import_errors"] = missing
                repairable = all(
                    mitem.get("name") is not None and mitem.get("repair")
                    for mitem in missing)
                if repairable:
                    fixed_code, repairs = repair_imports(code, missing)
                    if (len(repairs) == len(missing) and not
                            check_imports(fixed_code, self.exec_python)):
                        try:
                            compile(fixed_code, "final_pipeline.py",
                                    "exec")
                        except SyntaxError:
                            repairs = []
                    else:
                        repairs = []
                    if repairs:
                        record["import_repaired"] = repairs
                        code = fixed_code
                        pipeline.write_text(code, encoding="utf-8")
                        # fall through to the contract check with the
                        # repaired file, same attempt
                    else:
                        repairable = False
                if not repairable:
                    parts = []
                    for mitem in missing:
                        if mitem["name"] is None:
                            parts.append(
                                f"module {mitem['module']} cannot be "
                                f"imported ({mitem['error']})")
                        else:
                            s = (f" (the real name is "
                                 f"'{mitem['suggestion']}')"
                                 if mitem.get("suggestion") else "")
                            parts.append(
                                f"'{mitem['name']}' does not exist in "
                                f"{mitem['module']}{s}")
                    last_error = "; ".join(parts)
                    feedback = (
                        "your final_pipeline.py imports names that DO "
                        "NOT EXIST in the execution environment: "
                        + last_error
                        + ". Copy the real names EXACTLY, character "
                        "for character — do not invent near-miss "
                        "spellings. Reply with the COMPLETE corrected "
                        "file.")
                    continue
            error = self._contract_check(turn_id, attempt - 1)
            if error is not None:
                record["contract_error"] = error
                last_error = error
                feedback = (
                    "your final_pipeline.py FAILED the harness "
                    "contract check — the harness invoked it exactly "
                    "as `python final_pipeline.py --data <dev csv> "
                    f"--out <csv>` and it failed with: {error} Parse "
                    "--data/--out BY NAME (argparse), not positionally. "
                    "Reply with the COMPLETE corrected file.")
                continue
            ok = True
            try:
                dev_csvs = sorted(self.dev_dir.glob("*.csv"))
                if dev_csvs:
                    score, agree = auroc_against_truth(
                        self.run_dir / "contract_check_predictions.csv",
                        dev_csvs[0])
                    dev_auroc = round(score, 4)
                    label_agreement = round(agree, 4)
            except Exception:
                dev_auroc = None
            break
        build = {"turn_id": turn_id, "agent": agent_name,
                 "attempts": attempts, "ok": ok, "dev_auroc": dev_auroc,
                 "label_agreement": label_agreement}
        self.driven_builds.append(build)
        if ok:
            summary = (
                f"final_pipeline.py built (driven, attempt "
                f"{len(attempts)}) and PASSED the harness contract "
                f"check (exact --data/--out invocation)."
                + (f" Dev AUROC of the submitted pipeline: {dev_auroc}."
                   if dev_auroc is not None else ""))
        else:
            summary = (
                f"Driven build of final_pipeline.py FAILED after "
                f"{len(attempts)} attempts; last error: {last_error}. "
                f"No contract-passing pipeline was produced.")
        if stage_artifact:
            artifact = self.run_dir / stage_artifact
            artifact.parent.mkdir(parents=True, exist_ok=True)
            lines = ["# Stage model — driven build record "
                     "(written by the harness)", "",
                     f"- turn: {turn_id}", f"- attempts: {len(attempts)}",
                     f"- contract check: "
                     f"{'PASSED' if ok else 'FAILED'}",
                     f"- dev AUROC (harness-computed): {dev_auroc}"]
            for rec in attempts:
                detail = rec.get("compile_error") or \
                    rec.get("contract_error") or \
                    ("imports repaired: " + ", ".join(
                        f"{r['module']}.{r['bad']}->{r['fixed']}"
                        for r in rec["import_repaired"])
                     if rec.get("import_repaired") else None) or \
                    ("imports: " + ", ".join(
                        f"{m['module']}.{m['name']}"
                        for m in rec["import_errors"])
                     if rec.get("import_errors") else None) or \
                    ("no extractable source" if not rec.get("extracted")
                     else "ok")
                lines.append(f"- attempt {rec['attempt']}: {detail}")
            lines += ["", summary]
            artifact.write_text("\n".join(lines) + "\n", encoding="utf-8")
        entry = f"- [{turn_id}] {summary[:280]}"
        base = "" if node.memory.startswith("(empty") else node.memory
        node.update_memory((base + "\n" + entry).strip())
        self.turns_done.append(turn_id)
        return summary

    def _log_call(self, agent: str, turn_id: str, messages: list[dict],
                  resp: ModelResponse) -> None:
        rec = {
            "ts": _now(), "agent": agent, "turn_id": turn_id,
            "messages": messages,
            "response": {"content": resp.content, "tool_calls": resp.tool_calls},
            "usage": {"input_tokens": resp.input_tokens,
                      "output_tokens": resp.output_tokens},
        }
        with open(self.run_dir / "prompts.log", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    # ------------------------------------------------------------------
    # run plans
    # ------------------------------------------------------------------
    def _run_parallel(self) -> None:
        summaries: dict[str, str] = {}
        summaries["plan"] = self._turn(
            "Manager", "parallel.manager_decompose",
            "Decompose the task into subtask specs for the three "
            "specialists and write them to artifacts/manager/plan.md.",
        )
        for rnd in (1, 2):
            tag = f"round{rnd}"
            pointers = ["artifacts/manager/plan.md"]
            if rnd == 2:
                pointers += ["artifacts/manager/merge.md",
                             "artifacts/critic/critique_round1.md"]
            for spec in SPECIALISTS:
                summaries[f"{spec}.{tag}"] = self._turn(
                    spec, f"parallel.{tag}.specialist.{spec}",
                    f"Do your {tag} work as the {spec} specialist. Write "
                    f"your artifact to artifacts/{spec.lower()}/{tag}.md.",
                    pointers,
                )
            # BARRIER: the loop above is the barrier — the Critic's turn
            # cannot start until every specialist turn has completed.
            summaries[f"critic.{tag}"] = self._turn(
                "Critic", f"parallel.{tag}.critic",
                f"Review all three specialist artifacts for {tag} and "
                f"write artifacts/critic/critique_{tag}.md.",
                [f"artifacts/{s.lower()}/{tag}.md" for s in SPECIALISTS],
            )
            if rnd == 1 and self.rounds >= 2:
                summaries["merge"] = self._turn(
                    "Manager", "parallel.manager_merge",
                    "Read the round-1 artifacts and the critique; write "
                    "the integrated plan to artifacts/manager/merge.md.",
                    [f"artifacts/{s.lower()}/round1.md" for s in SPECIALISTS]
                    + ["artifacts/critic/critique_round1.md"],
                )
        summaries["final"] = self._turn(
            "Manager", "parallel.manager_final",
            "Confirm the integrated work is complete and the final "
            "pipeline can be built from it.",
            ["artifacts/manager/merge.md", "artifacts/critic/critique_round2.md"],
        )
        summaries["build"] = self._driven_pipeline_build(
            "MLEngineer", "parallel.final_build",
            "Build final_pipeline.py in the run root from the merged "
            "work. " + PIPELINE_CONTRACT_CLAUSE,
            ["artifacts/manager/merge.md"],
        )

    def _run_sequential(self) -> None:
        prev: list[str] = []
        for stage in SEQUENTIAL_STAGES:
            if stage == "model":
                # The pipeline is this stage's PRIMARY deliverable, and
                # the stage is DRIVEN (smoke 5: the free-form turn
                # announce-and-stopped through every nudge and retry
                # and never wrote the file). The runtime owns the
                # write/compile/contract loop; the stage artifact is
                # the harness's factual build record.
                task = ("Execute the 'model' stage of the pipeline. "
                        "Your PRIMARY deliverable this stage is "
                        "final_pipeline.py in the run root — runnable as "
                        "`python final_pipeline.py --data <csv> --out "
                        "<csv>`. " + PIPELINE_CONTRACT_CLAUSE)
                self._driven_pipeline_build(
                    "SequentialPipeline", "sequential_stage_model",
                    task, prev,
                    stage_artifact="artifacts/sequential/model.md",
                )
                prev = ["artifacts/sequential/model.md"]
                continue
            expected = [f"artifacts/sequential/{stage}.md"]
            task = (f"Execute the '{stage}' stage of the pipeline. Write "
                    f"your stage artifact to artifacts/sequential/{stage}.md.")
            self._turn_validated(
                "SequentialPipeline", f"sequential_stage_{stage}",
                task, prev, expected,
            )
            prev = [f"artifacts/sequential/{stage}.md"]

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def run(self, mode: str) -> dict:
        if mode not in ("sequential", "parallel"):
            raise ValueError(f"unknown mode: {mode}")
        run_id = (datetime.now().strftime("%Y%m%dT%H%M%S") + f"-{mode}-"
                  + uuid.uuid4().hex[:6])
        self.run_dir = self.runs_dir / mode / run_id
        (self.run_dir / "artifacts").mkdir(parents=True, exist_ok=True)
        names = PARALLEL_AGENTS if mode == "parallel" else ["SequentialPipeline"]
        self.nodes = {n: AgentNode.load(self.vault_dir, n) for n in names}
        self.text_nudges = []
        self.contract_checks = []
        self.driven_builds = []
        self.manifest = {
            "run_id": run_id, "mode": mode, "created_at": _now(),
            "model_client": type(self.client).__name__,
            "model": getattr(self.client, "model", "scripted"),
            "temperature": getattr(self.client, "temperature", None),
            "budget_caps": self.ledger.budget.caps(),
            "rounds": self.rounds,
            "max_tool_iters": self.max_tool_iters,
            "dataset_profile": self.dataset_profile(),
            "text_nudges": self.text_nudges,
            "contract_checks": self.contract_checks,
            "driven_builds": self.driven_builds,
            "exec_python": self.exec_python,
            "exec_environment": self.exec_environment(),
            "agents": {n: {"role_hash": node.role_hash,
                           "role_prompt": node.role_prompt}
                       for n, node in self.nodes.items()},
            "status": "running", "evaluations": {},
        }
        self._write_manifest()
        status = "completed"
        try:
            if mode == "parallel":
                self._run_parallel()
            else:
                self._run_sequential()
        except BudgetExceeded as e:
            status = f"budget_exceeded: {e}"
        except TransportError as e:
            # Lane dropped and the client's retries were exhausted.
            # This is a clean, reportable run outcome (the study counts
            # it in per-arm reliability), not a harness crash.
            status = f"error: transport_exhausted: {e}"
        # Satisfiability gate (code, never the model's say-so): a run is
        # only "completed" if the deliverables exist and were executed.
        # A model that talks through every stage but writes no pipeline,
        # executes no code, or yields no dev evaluation is "incomplete",
        # with the reasons named. (Caught live 2026-10-27: a real MLX
        # sequential run finished all 5 stages with exec_seconds=0.0,
        # no final_pipeline.py and no metrics, yet reported completed.)
        if status == "completed":
            reasons = []
            pipeline = self.run_dir / "final_pipeline.py"
            if not pipeline.exists():
                reasons.append("missing_final_pipeline")
            # Note: the agent need not call execute_python itself — the
            # harness executing the pipeline at dev evaluation (below) is
            # the definitive code-execution proof. A run with a pipeline
            # that the harness ran and scored IS satisfiable-complete.
            dev_csvs = sorted(self.dev_dir.glob("*.csv"))
            if pipeline.exists() and dev_csvs:
                try:
                    self.manifest["evaluations"]["dev"] = self.evaluate(
                        dev_csvs[0], "dev")
                except Exception as e:  # pipeline present but not runnable
                    reasons.append(f"dev_evaluation_failed: {e}")
            if "dev" not in self.manifest["evaluations"]:
                reasons.append("no_dev_evaluation")
            if reasons:
                status = "incomplete: " + ", ".join(reasons)
        transport_events = list(
            getattr(self.client, "transport_events", []) or [])
        self.manifest["status"] = status
        self.manifest["usage"] = self.ledger.usage.totals()
        self.manifest["turns"] = list(self.turns_done)
        self.manifest["text_nudges"] = list(self.text_nudges)
        self.manifest["contract_checks"] = list(self.contract_checks)
        self.manifest["driven_builds"] = list(self.driven_builds)
        self.manifest["transport_events"] = transport_events
        self._write_manifest()
        (self.run_dir / "state.json").write_text(json.dumps({
            "run_id": run_id, "mode": mode, "status": status,
            "turns": self.turns_done, "usage": self.ledger.usage.totals(),
            "text_nudges": list(self.text_nudges),
            "text_nudge_count": len(self.text_nudges),
            "contract_checks": list(self.contract_checks),
            "contract_check_count": len(self.contract_checks),
            "driven_builds": list(self.driven_builds),
            "driven_build_count": len(self.driven_builds),
            "transport_events": transport_events,
            "transport_retry_count": len(transport_events),
        }, indent=2), encoding="utf-8")
        return {"run_dir": str(self.run_dir), "run_id": run_id,
                "status": status, "usage": self.ledger.usage.totals(),
                "text_nudges": list(self.text_nudges),
                "text_nudge_count": len(self.text_nudges),
                "contract_checks": list(self.contract_checks),
                "contract_check_count": len(self.contract_checks),
                "driven_builds": list(self.driven_builds),
                "driven_build_count": len(self.driven_builds),
                "transport_events": transport_events,
                "transport_retry_count": len(transport_events),
                "evaluations": self.manifest["evaluations"]}

    def evaluate(self, data_csv: Path, split: str) -> dict:
        """Harness-only evaluation. The data path is known only to the
        harness; agents never see it. Runs the submitted pipeline blind
        and computes AUROC here."""
        run_dir = self.run_dir
        pipeline = run_dir / "final_pipeline.py"
        if not pipeline.exists():
            raise FileNotFoundError(f"no final_pipeline.py in {run_dir}")
        out_csv = run_dir / f"{split}_predictions.csv"
        proc = subprocess.run(
            [self.exec_python, str(pipeline), "--data", str(data_csv),
             "--out", str(out_csv)],
            cwd=str(run_dir), capture_output=True, text=True, timeout=900,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"pipeline failed on {split}: {proc.stderr[-2000:]}")
        score, agreement = auroc_against_truth(out_csv, Path(data_csv))
        result = {"split": split, "auroc": round(score, 4),
                  "label_agreement": round(agreement, 4),
                  "data_file": Path(data_csv).name,
                  "predictions": out_csv.name}
        (run_dir / f"{split}_metrics.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8")
        return result

    def _write_manifest(self) -> None:
        (self.run_dir / "manifest.json").write_text(
            json.dumps(self.manifest, indent=2), encoding="utf-8")
