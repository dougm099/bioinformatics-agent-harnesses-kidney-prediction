"""Tests for the benchmark harness. Run from the benchmark-harness dir:

    python -m unittest discover -s tests -v
"""

import csv
import json
import math
import random
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark_harness.budget import Budget
from benchmark_harness.model import (MLXClient, ModelResponse, ScriptedClient,
                                     TransportError)
from benchmark_harness.runner import (Orchestrator, build_dataset_profile,
                                      probe_exec_environment)
from benchmark_harness.scoring import auroc
from benchmark_harness.tools import Sandbox
from benchmark_harness.vault import AgentNode, init_vault


def make_csv(path: Path, n: int, seed: int) -> Path:
    rng = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "gene_sig", "noise", "label"])
        for i in range(n):
            sig = rng.gauss(0, 1)
            p = 1 / (1 + math.exp(-1.6 * sig))
            w.writerow([f"S{i:03d}", round(sig, 4), round(rng.gauss(0, 1), 4),
                        1 if rng.random() < p else 0])
    return path


class VaultTest(unittest.TestCase):
    def test_role_hash_stable_across_memory_updates(self):
        with tempfile.TemporaryDirectory() as td:
            vault = Path(td) / "vault"
            init_vault(vault)
            node = AgentNode.load(vault, "Manager")
            h0 = node.role_hash
            node.update_memory("- [t1] did a thing")
            node2 = AgentNode.load(vault, "Manager")
            self.assertEqual(node2.role_hash, h0)
            self.assertIn("did a thing", node2.memory)
            self.assertIn("## Projects", (vault / "Manager.md").read_text())


class ScoringTest(unittest.TestCase):
    def test_auroc_known_values(self):
        self.assertAlmostEqual(auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertAlmostEqual(auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 0.0)
        self.assertAlmostEqual(auroc([0, 1], [0.5, 0.5]), 0.5)
        self.assertAlmostEqual(auroc([0, 1, 1], [0.2, 0.2, 0.9]), 0.75)


class SandboxTest(unittest.TestCase):
    def test_jail(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            dev, run = base / "dev", base / "run"
            dev.mkdir()
            sb = Sandbox(dev, run)
            self.assertIn("written", sb.call("write_file",
                          {"path": "a/b.txt", "content": "x"}))
            self.assertIn("escapes", sb.call(
                "write_file", {"path": "../escape.txt", "content": "x"})["error"])
            secret = base / "secret.txt"
            secret.write_text("hidden")
            self.assertIn("escapes", sb.call(
                "read_file", {"path": str(secret)})["error"])
            self.assertEqual(sb.call("nope", {}).get("error"),
                             "unknown tool: nope")


def make_wrapper_interpreter(base: Path, record: Path) -> Path:
    """A stand-in 'interpreter': records how it was invoked (argv[0] is
    its own path, then the script + args), then delegates to the real
    interpreter and forwards its exit code. Lets tests prove WHICH
    interpreter the harness actually executed code with."""
    wrapper = base / "fake_python"
    wrapper.write_text("\n".join([
        f"#!{sys.executable}",
        "import subprocess, sys",
        f"_r = open({str(record)!r}, 'a')",
        "_r.write(sys.argv[0] + ' :: ' + ' '.join(sys.argv[1:]) + '\\n')",
        "_r.close()",
        "_p = subprocess.run([sys.executable] + sys.argv[1:])",
        "raise SystemExit(_p.returncode)",
        "",
    ]))
    wrapper.chmod(0o755)
    return wrapper


class ExecEnvironmentTest(unittest.TestCase):
    def test_sandbox_executes_with_configured_python(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            dev, run = base / "dev", base / "run"
            dev.mkdir()
            record = base / "record.txt"
            wrapper = make_wrapper_interpreter(base, record)
            sb = Sandbox(dev, run, exec_python=str(wrapper))
            self.assertEqual(sb.exec_python, str(wrapper))
            sb.call("write_file", {"path": "s.py",
                                   "content": "print('hello-from-agent')\n"})
            res = sb.call("execute_python", {"path": "s.py"})
            self.assertEqual(res["exit_code"], 0, res)
            self.assertIn("hello-from-agent", res["stdout"])
            invoked = record.read_text().strip()
            self.assertTrue(invoked.startswith(str(wrapper) + " :: "),
                            invoked)
            self.assertIn("s.py", invoked)
            # and the default stays sys.executable
            self.assertEqual(Sandbox(dev, run).exec_python, sys.executable)

    def test_probe_lists_installed_and_missing_libs(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            payload = {"executable": "/fake/venv/bin/python",
                       "libs": {"numpy": "9.9.9", "pandas": None,
                                "scipy": "1.2.3", "scikit-learn": None}}
            body = json.dumps(payload)
            fake = base / "fake_python"
            fake.write_text(f"#!{sys.executable}\nimport sys\n"
                            f"sys.stdout.write({body!r} + '\\n')\n")
            fake.chmod(0o755)
            text = probe_exec_environment(str(fake))
            self.assertIn("/fake/venv/bin/python", text)
            self.assertIn("numpy: 9.9.9", text)
            self.assertIn("scipy: 1.2.3", text)
            self.assertIn("pandas: not installed", text)
            self.assertIn("scikit-learn: not installed", text)
            self.assertIn("final_pipeline.py", text)
            self.assertIn("ONLY the libraries listed above", text)

    def test_probe_bogus_python_degrades_gracefully(self):
        text = probe_exec_environment("/definitely/not/a/real/python")
        self.assertIn("/definitely/not/a/real/python", text)
        self.assertIn("probe FAILED", text)
        self.assertIn("final_pipeline.py", text)


class RunTest(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        base = Path(self._td.name)
        self.vault = base / "vault"
        init_vault(self.vault)
        self.dev = base / "data" / "dev"
        self.dev_csv = make_csv(self.dev / "dev.csv", 120, seed=7)
        self.test_csv = make_csv(base / "data" / "test" / "test.csv", 120, seed=99)
        self.runs = base / "runs"

    def tearDown(self):
        self._td.cleanup()

    def _orch(self, client, budget=None):
        return Orchestrator(self.vault, self.dev, self.runs, client,
                            budget or Budget())

    def test_parallel_end_to_end(self):
        client = ScriptedClient()
        result = self._orch(client).run("parallel")
        run_dir = Path(result["run_dir"])
        self.assertEqual(result["status"], "completed")
        manifest = json.loads((run_dir / "manifest.json").read_text())
        self.assertEqual(sorted(manifest["agents"]),
                         ["Bioinformatics", "Critic", "DataStatistics",
                          "MLEngineer", "Manager"])
        for a in manifest["agents"].values():
            self.assertEqual(len(a["role_hash"]), 64)
            self.assertTrue(a["role_prompt"])
        # artifacts from every specialist, both rounds, plus critic + merge
        for rel in ["artifacts/manager/plan.md", "artifacts/manager/merge.md",
                    "artifacts/bioinformatics/round1.md",
                    "artifacts/bioinformatics/round2.md",
                    "artifacts/datastatistics/round1.md",
                    "artifacts/mlengineer/round2.md",
                    "artifacts/critic/critique_round1.md",
                    "artifacts/critic/critique_round2.md",
                    "final_pipeline.py"]:
            self.assertTrue((run_dir / rel).exists(), rel)
        # time-sharing proof: never more than one model call in flight
        self.assertEqual(client.max_in_flight, 1)
        # dev AUROC computed by the harness at submission
        self.assertGreater(manifest["evaluations"]["dev"]["auroc"], 0.7)
        # prompts log lines == metered calls
        lines = (run_dir / "prompts.log").read_text().strip().split("\n")
        self.assertEqual(len(lines), result["usage"]["calls"])
        # the hidden test path never appeared in any prompt
        for seen in client.prompts_seen:
            self.assertNotIn(str(self.test_csv), seen)
        # memory was written back to the vault nodes
        mgr = AgentNode.load(self.vault, "Manager")
        self.assertIn("manager_decompose", mgr.memory)

    def test_hidden_test_evaluation(self):
        orch = self._orch(ScriptedClient())
        result = orch.run("parallel")
        ev = orch.evaluate(self.test_csv, "test")
        self.assertGreater(ev["auroc"], 0.7)
        self.assertTrue((Path(result["run_dir"]) / "test_metrics.json").exists())

    def test_sequential_end_to_end(self):
        result = self._orch(ScriptedClient()).run("sequential")
        run_dir = Path(result["run_dir"])
        self.assertEqual(result["status"], "completed")
        self.assertTrue((run_dir / "final_pipeline.py").exists())
        self.assertTrue((run_dir / "artifacts/sequential/model.md").exists())

    def test_talk_only_model_is_incomplete_not_completed(self):
        # Regression (live MLX run 2026-10-27): a model that talks through
        # every stage but writes no pipeline and executes no code must
        # NOT be reported "completed".
        class TalkOnlyClient:
            model = "talk-only"
            temperature = 0.0

            def complete(self, messages, tools=None):
                return ModelResponse(content="Stage done.",
                                     input_tokens=10, output_tokens=5)

        result = self._orch(TalkOnlyClient()).run("sequential")
        self.assertTrue(result["status"].startswith("incomplete"), result["status"])
        self.assertIn("missing_final_pipeline", result["status"])
        self.assertIn("no_dev_evaluation", result["status"])
        self.assertEqual(result["evaluations"], {})

    def test_dataset_profile_builder(self):
        profile = build_dataset_profile(self.dev)
        self.assertIn("dev.csv", profile)
        self.assertIn("rows (excluding header): 120", profile)
        self.assertIn("columns: 4", profile)
        self.assertIn("first columns: sample_id, gene_sig, noise, label",
                      profile)
        self.assertIn("last column: label", profile)
        # label counts are present and sum to the row count
        m = {}
        for part in profile.split("label value counts (column 'label'): ")[1] \
                .split("\n")[0].split(", "):
            k, v = part.split("=")
            m[k] = int(v)
        self.assertEqual(sum(m.values()), 120)
        self.assertEqual(set(m), {"0", "1"})

    def test_profile_injected_into_prompts_and_manifest(self):
        client = ScriptedClient()
        result = self._orch(client).run("sequential")
        run_dir = Path(result["run_dir"])
        manifest = json.loads((run_dir / "manifest.json").read_text())
        self.assertIn("dev.csv", manifest["dataset_profile"])
        self.assertEqual(manifest["max_tool_iters"], 20)
        for seen in client.prompts_seen:
            self.assertIn("Dataset profile", seen)
            self.assertIn("authoritative", seen)

    def test_cli_max_tool_iters_wiring(self):
        import io
        from contextlib import redirect_stdout
        from unittest import mock
        from benchmark_harness import cli

        captured = {}

        class FakeOrch:
            def __init__(self, *a, **kw):
                captured.update(kw)

            def run(self, mode):
                return {"status": "ok"}

        argv = ["run", "--mode", "sequential", "--vault", str(self.vault),
                "--dev-data", str(self.dev), "--runs-dir", str(self.runs),
                "--model", "scripted"]
        with mock.patch.object(cli, "Orchestrator", FakeOrch):
            with redirect_stdout(io.StringIO()):
                cli.main(argv)  # no flag -> default 20
            self.assertEqual(captured["max_tool_iters"], 20)
            with redirect_stdout(io.StringIO()):
                cli.main(argv + ["--max-tool-iters", "13"])
            self.assertEqual(captured["max_tool_iters"], 13)

    def test_cli_exec_python_wiring(self):
        import io
        from contextlib import redirect_stdout
        from unittest import mock
        from benchmark_harness import cli

        captured = {}

        class FakeOrch:
            def __init__(self, *a, **kw):
                captured.update(kw)

            def run(self, mode):
                return {"status": "ok"}

        argv = ["run", "--mode", "sequential", "--vault", str(self.vault),
                "--dev-data", str(self.dev), "--runs-dir", str(self.runs),
                "--model", "scripted"]
        with mock.patch.object(cli, "Orchestrator", FakeOrch):
            with redirect_stdout(io.StringIO()):
                cli.main(argv)  # no flag -> None (Orchestrator defaults)
            self.assertIsNone(captured["exec_python"])
            with redirect_stdout(io.StringIO()):
                cli.main(argv + ["--exec-python", "/some/venv/bin/python"])
            self.assertEqual(captured["exec_python"], "/some/venv/bin/python")

    def test_exec_environment_in_prompts_and_manifest(self):
        client = ScriptedClient()
        result = self._orch(client).run("sequential")
        run_dir = Path(result["run_dir"])
        manifest = json.loads((run_dir / "manifest.json").read_text())
        # default interpreter is the harness's own, and it is recorded
        self.assertEqual(manifest["exec_python"], sys.executable)
        self.assertIn("Execution environment", manifest["exec_environment"])
        self.assertIn("final_pipeline.py", manifest["exec_environment"])
        for seen in client.prompts_seen:
            self.assertIn("Execution environment", seen)

    def test_evaluate_uses_configured_python(self):
        base = Path(self._td.name)
        record = base / "eval-record.txt"
        wrapper = make_wrapper_interpreter(base, record)
        orch = Orchestrator(self.vault, self.dev, self.runs,
                            ScriptedClient(), exec_python=str(wrapper))
        result = orch.run("sequential")
        self.assertEqual(result["status"], "completed")
        record.write_text("")  # ignore the run's own dev evaluation
        ev = orch.evaluate(self.test_csv, "test")
        self.assertGreater(ev["auroc"], 0.7)
        invoked = record.read_text()
        self.assertIn(str(wrapper), invoked)
        self.assertIn("final_pipeline.py", invoked)

    def test_cli_evaluate_exec_python_wiring(self):
        import io
        from contextlib import redirect_stdout
        from benchmark_harness import cli

        result = self._orch(ScriptedClient()).run("sequential")
        run_dir = Path(result["run_dir"])
        base = Path(self._td.name)
        record = base / "cli-eval-record.txt"
        wrapper = make_wrapper_interpreter(base, record)
        with redirect_stdout(io.StringIO()) as buf:
            rc = cli.main(["evaluate", "--run-dir", str(run_dir),
                           "--test-data", str(self.test_csv),
                           "--exec-python", str(wrapper)])
        self.assertEqual(rc, 0)
        self.assertGreater(json.loads(buf.getvalue())["auroc"], 0.7)
        self.assertIn("final_pipeline.py", record.read_text())

    def test_stage_retry_recovers_missing_artifact(self):
        # First attempt at the eda stage talks only (the text-only
        # nudge now fires inside that attempt and is also answered with
        # text, so the attempt still produces nothing); the per-stage
        # gate must retry it with the failure named, and the run
        # completes.
        class FlakyOnceClient:
            model = "flaky"
            temperature = 0.0

            def __init__(self):
                self.inner = ScriptedClient()
                self.prompts_seen = self.inner.prompts_seen

            def complete(self, messages, tools=None):
                joined = "\n".join(str(m.get("content", "")) for m in messages)
                if "sequential_stage_eda" in joined and "RETRY" not in joined:
                    return ModelResponse(content="EDA done (no file).",
                                         input_tokens=10, output_tokens=5)
                return self.inner.complete(messages, tools)

        client = FlakyOnceClient()
        result = self._orch(client).run("sequential")
        self.assertEqual(result["status"], "completed")
        self.assertTrue(any("RETRY 1" in p for p in client.prompts_seen))

    def test_contract_check_retries_positional_pipeline(self):
        # Smoke-4 regression (live run 2026-10-27): the agent's
        # pipeline parsed argv positionally, so its own positional
        # test runs passed while the harness's blind --data/--out
        # evaluation crashed on FileNotFoundError: '--data'. The model
        # stage must NOT count as done: the harness smoke-invokes the
        # pipeline with the exact contract invocation, names the crash
        # as the retry reason, and the agent fixes it in-stage.
        positional_src = (
            "import csv, sys\n"
            "data = sys.argv[1] if len(sys.argv) > 1 else 'dev.csv'\n"
            "out = sys.argv[2] if len(sys.argv) > 2 else 'pred.csv'\n"
            "rows = list(csv.DictReader(open(data)))\n"
            "with open(out, 'w', newline='') as f:\n"
            "    w = csv.writer(f)\n"
            "    w.writerow(['sample_id', 'label', 'score'])\n"
            "    for r in rows:\n"
            "        w.writerow([r['sample_id'], r['label'],"
            " float(r['gene_sig'])])\n"
        )

        class PositionalFirstClient:
            model = "positional-first"
            temperature = 0.0

            def __init__(self):
                self.inner = ScriptedClient()
                self.prompts_seen = self.inner.prompts_seen

            def complete(self, messages, tools=None):
                joined = "\n".join(
                    str(m.get("content", "")) for m in messages)
                m = re.search(r"TURN_ID:\s*(\S+)", joined)
                turn_id = m.group(1) if m else ""
                if (turn_id == "sequential_stage_model"
                        and "RETRY" not in joined):
                    already = any(
                        m.get("role") == "assistant" and m.get("tool_calls")
                        for m in messages)
                    if already:
                        return ModelResponse(
                            content="Model stage done (positional).",
                            input_tokens=10, output_tokens=5)
                    return ModelResponse(tool_calls=[
                        {"name": "write_file", "arguments": {
                            "path": "artifacts/sequential/model.md",
                            "content": "# Stage model\nPositional v1.\n"}},
                        {"name": "write_file", "arguments": {
                            "path": "final_pipeline.py",
                            "content": positional_src}},
                    ], input_tokens=10, output_tokens=5)
                return self.inner.complete(messages, tools)

        client = PositionalFirstClient()
        result = self._orch(client).run("sequential")
        self.assertEqual(result["status"], "completed", result["status"])
        checks = result["contract_checks"]
        self.assertGreaterEqual(len(checks), 2)
        self.assertFalse(checks[0]["ok"])
        self.assertIn("--data", checks[0]["error"])
        self.assertTrue(checks[-1]["ok"])
        self.assertTrue(any(
            "RETRY 1" in p and "contract check" in p
            for p in client.prompts_seen))
        manifest = json.loads(
            (Path(result["run_dir"]) / "manifest.json").read_text())
        self.assertEqual(manifest["contract_checks"], checks)
        self.assertGreater(
            manifest["evaluations"]["dev"]["auroc"], 0.7)

    def test_always_positional_pipeline_stays_incomplete(self):
        # Same failure with no fix forthcoming: every driven-build
        # attempt fails the contract check (bounded at
        # DRIVEN_MAX_ATTEMPTS), and the end-of-run gate still judges
        # the run incomplete on dev evaluation — never a fake
        # completion.
        from benchmark_harness.runner import DRIVEN_MAX_ATTEMPTS
        positional_src = (
            "import csv, sys\n"
            "rows = list(csv.DictReader(open(sys.argv[1])))\n"
            "with open(sys.argv[2], 'w', newline='') as f:\n"
            "    w = csv.writer(f)\n"
            "    w.writerow(['sample_id', 'label', 'score'])\n"
            "    for r in rows:\n"
            "        w.writerow([r['sample_id'], r['label'],"
            " float(r['gene_sig'])])\n"
        )

        class AlwaysPositionalClient:
            model = "always-positional"
            temperature = 0.0

            def __init__(self):
                self.inner = ScriptedClient()
                self.prompts_seen = self.inner.prompts_seen

            def complete(self, messages, tools=None):
                joined = "\n".join(
                    str(m.get("content", "")) for m in messages)
                m = re.search(r"TURN_ID:\s*(\S+)", joined)
                turn_id = m.group(1) if m else ""
                if turn_id == "sequential_stage_model":
                    already = any(
                        m.get("role") == "assistant" and m.get("tool_calls")
                        for m in messages)
                    if already:
                        return ModelResponse(
                            content="Model stage done (positional).",
                            input_tokens=10, output_tokens=5)
                    return ModelResponse(tool_calls=[
                        {"name": "write_file", "arguments": {
                            "path": "artifacts/sequential/model.md",
                            "content": "# Stage model\nPositional.\n"}},
                        {"name": "write_file", "arguments": {
                            "path": "final_pipeline.py",
                            "content": positional_src}},
                    ], input_tokens=10, output_tokens=5)
                return self.inner.complete(messages, tools)

        result = self._orch(AlwaysPositionalClient()).run("sequential")
        self.assertTrue(result["status"].startswith("incomplete"),
                        result["status"])
        self.assertIn("dev_evaluation_failed", result["status"])
        checks = result["contract_checks"]
        # one contract check per driven attempt, all failing
        self.assertEqual(len(checks), DRIVEN_MAX_ATTEMPTS)
        self.assertTrue(all(not c["ok"] for c in checks))
        builds = result["driven_builds"]
        self.assertEqual(len(builds), 1)
        self.assertFalse(builds[0]["ok"])
        self.assertEqual(len(builds[0]["attempts"]), DRIVEN_MAX_ATTEMPTS)

    def test_driven_build_recovers_from_syntax_error(self):
        # Driven-build feedback loop: the first reply is fenced code
        # with a syntax error; the harness names the byte-compile
        # failure and the corrected second reply passes the contract
        # check in-stage. (The free-form stage had no equivalent —
        # the model could announce over its own broken file forever.)
        from benchmark_harness.model import PIPELINE_SRC

        class SyntaxFirstClient:
            model = "syntax-first"
            temperature = 0.0

            def __init__(self):
                self.inner = ScriptedClient()
                self.prompts_seen = self.inner.prompts_seen

            def complete(self, messages, tools=None):
                joined = "\n".join(
                    str(m.get("content", "")) for m in messages)
                m = re.search(r"TURN_ID:\s*(\S+)", joined)
                turn_id = m.group(1) if m else ""
                if turn_id == "sequential_stage_model":
                    if "RETRY" not in joined:
                        return ModelResponse(
                            content="```python\nimport argparse\n"
                                    "def main(:\n    pass\n```",
                            input_tokens=10, output_tokens=5)
                    return ModelResponse(
                        content="```python\n" + PIPELINE_SRC + "```",
                        input_tokens=10, output_tokens=5)
                return self.inner.complete(messages, tools)

        client = SyntaxFirstClient()
        result = self._orch(client).run("sequential")
        self.assertEqual(result["status"], "completed", result["status"])
        builds = result["driven_builds"]
        self.assertEqual(len(builds), 1)
        self.assertTrue(builds[0]["ok"])
        self.assertEqual(len(builds[0]["attempts"]), 2)
        self.assertIn("compile_error", builds[0]["attempts"][0])
        self.assertGreater(builds[0]["dev_auroc"], 0.7)
        # the stage artifact is the harness's factual build record
        record = (Path(result["run_dir"])
                  / "artifacts/sequential/model.md").read_text()
        self.assertIn("driven build record", record)
        self.assertIn("attempt 1", record)

    def test_driven_build_recorded_in_manifest_and_state(self):
        client = ScriptedClient()
        result = self._orch(client).run("sequential")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["driven_build_count"], 1)
        build = result["driven_builds"][0]
        self.assertTrue(build["ok"])
        self.assertEqual(len(build["attempts"]), 1)
        self.assertGreater(build["dev_auroc"], 0.7)
        run_dir = Path(result["run_dir"])
        manifest = json.loads((run_dir / "manifest.json").read_text())
        self.assertEqual(manifest["driven_builds"], result["driven_builds"])
        state = json.loads((run_dir / "state.json").read_text())
        self.assertEqual(state["driven_build_count"], 1)

    def test_import_precheck_probe(self):
        # The probe verifies imported names IN the exec interpreter:
        # real names pass, a near-miss hallucination is reported with
        # the real name as the suggestion, a bogus module is reported
        # as unimportable, and unparseable source is left to the
        # byte-compile step (empty spec, no crash).
        from benchmark_harness.runner import check_imports, collect_imports
        self.assertEqual(
            check_imports("from json import dumps\nimport csv\n",
                          sys.executable), [])
        missing = check_imports("from json import dumpz\n", sys.executable)
        self.assertEqual(len(missing), 1)
        self.assertEqual(missing[0]["module"], "json")
        self.assertEqual(missing[0]["name"], "dumpz")
        self.assertIn(missing[0]["suggestion"], ("dump", "dumps"))
        missing = check_imports("import no_such_module_xyz\n",
                                sys.executable)
        self.assertEqual(len(missing), 1)
        self.assertIsNone(missing[0]["name"])
        self.assertEqual(collect_imports("def broken(:\n"), [])
        spec = dict(collect_imports(
            "import os.path\nfrom a.b import c, d\nfrom e import *\n"))
        self.assertEqual(spec["os.path"], [])
        self.assertEqual(spec["a.b"], ["c", "d"])
        self.assertEqual(spec["e"], [])

    def test_task_spec_carries_canonical_imports(self):
        # Root-cause fix (Doug-directed 2026-10-29): the contract the
        # model reads carries the canonical sklearn import lines
        # VERBATIM — above all f_classif, the token hallucinated as
        # f_classical/f_classic/f_classifer across 15 runs — so the
        # model copies rather than recalls. TASK_SPEC feeds both the
        # free-form stage prompts and the driven build, both arms.
        from benchmark_harness.runner import TASK_SPEC
        self.assertIn("CANONICAL IMPORTS", TASK_SPEC)
        self.assertIn(
            "from sklearn.feature_selection import SelectKBest, "
            "f_classif", TASK_SPEC)
        self.assertIn("f_classif", TASK_SPEC)
        self.assertNotIn("f_classical", TASK_SPEC)
        self.assertNotIn("f_classifer", TASK_SPEC)

    def test_import_repair_in_probe_and_rewrite(self):
        # Repair-grade candidates: a near-miss with a unique best
        # match earns a 'repair' name; a hopeless name earns none.
        # repair_imports rewrites ONLY inside the import statement —
        # the same word used as an ordinary name later is untouched.
        from benchmark_harness.runner import check_imports, repair_imports
        missing = check_imports("from json import dumpz\n", sys.executable)
        self.assertEqual(missing[0]["repair"], "dump")
        missing = check_imports("from json import zzzqqq\n", sys.executable)
        self.assertEqual(len(missing), 1)
        self.assertIsNone(missing[0]["repair"])
        src = ("from json import dumpz\n"
               "\n"
               "def f():\n"
               "    dumpz = 3\n"
               "    return dumpz\n")
        missing = check_imports(src, sys.executable)
        fixed, repairs = repair_imports(src, missing)
        self.assertEqual(repairs, [{"module": "json", "bad": "dumpz",
                                    "fixed": "dump"}])
        self.assertIn("from json import dump\n", fixed)
        self.assertIn("    dumpz = 3\n", fixed)
        self.assertEqual(check_imports(fixed, sys.executable), [])

    def test_driven_build_repairs_import_and_completes(self):
        # Series-3 behavior: the model NEVER fixes its typo (same
        # bad import every reply); the harness repairs it in attempt
        # 1, the delivered file carries the real name, and the run
        # completes with exactly one contract check.
        from benchmark_harness.model import PIPELINE_SRC

        bad_src = PIPELINE_SRC.replace(
            "import argparse",
            "from json import dumpz\nimport argparse", 1)

        class NeverFixesClient:
            model = "never-fixes"
            temperature = 0.0

            def __init__(self):
                self.inner = ScriptedClient()
                self.prompts_seen = self.inner.prompts_seen

            def complete(self, messages, tools=None):
                joined = "\n".join(
                    str(m.get("content", "")) for m in messages)
                m = re.search(r"TURN_ID:\s*(\S+)", joined)
                if (m.group(1) if m else "") == "sequential_stage_model":
                    return ModelResponse(
                        content="```python\n" + bad_src + "```",
                        input_tokens=10, output_tokens=5)
                return self.inner.complete(messages, tools)

        result = self._orch(NeverFixesClient()).run("sequential")
        self.assertEqual(result["status"], "completed", result["status"])
        build = result["driven_builds"][0]
        self.assertTrue(build["ok"])
        self.assertEqual(len(build["attempts"]), 1)
        self.assertEqual(build["attempts"][0]["import_repaired"],
                         [{"module": "json", "bad": "dumpz",
                           "fixed": "dump"}])
        self.assertEqual(len(result["contract_checks"]), 1)
        delivered = (Path(result["run_dir"])
                     / "final_pipeline.py").read_text("utf-8")
        self.assertIn("from json import dump\n", delivered)
        self.assertNotIn("dumpz", delivered)

    def test_driven_build_import_precheck_recovers(self):
        # Feedback path (series 2): an UNREPAIRABLE import problem —
        # a module that does not exist at all, nothing to rewrite to —
        # must be caught BEFORE any contract execution and fed back;
        # the corrected reply then passes with exactly ONE contract
        # check recorded (the successful attempt's).
        from benchmark_harness.model import PIPELINE_SRC

        bad_src = (
            "import argparse, csv\n"
            "import no_such_module_xyz\n"
            "\n"
            "def main():\n"
            "    ap = argparse.ArgumentParser()\n"
            "    ap.add_argument('--data', required=True)\n"
            "    ap.add_argument('--out', required=True)\n"
            "    a = ap.parse_args()\n"
            "    rows = list(csv.DictReader(open(a.data)))\n"
            "    with open(a.out, 'w', newline='') as f:\n"
            "        w = csv.writer(f)\n"
            "        w.writerow(['sample_id', 'label', 'score'])\n"
            "        for r in rows:\n"
            "            w.writerow([r['sample_id'], r['label'],"
            " float(r['gene_sig'])])\n"
            "\n"
            "if __name__ == '__main__':\n"
            "    main()\n"
        )

        class BadImportFirstClient:
            model = "bad-import-first"
            temperature = 0.0

            def __init__(self):
                self.inner = ScriptedClient()
                self.prompts_seen = self.inner.prompts_seen
                self.feedback_seen = []

            def complete(self, messages, tools=None):
                joined = "\n".join(
                    str(m.get("content", "")) for m in messages)
                m = re.search(r"TURN_ID:\s*(\S+)", joined)
                turn_id = m.group(1) if m else ""
                if turn_id == "sequential_stage_model":
                    if "RETRY" not in joined:
                        return ModelResponse(
                            content="```python\n" + bad_src + "```",
                            input_tokens=10, output_tokens=5)
                    self.feedback_seen.append(joined)
                    return ModelResponse(
                        content="```python\n" + PIPELINE_SRC + "```",
                        input_tokens=10, output_tokens=5)
                return self.inner.complete(messages, tools)

        client = BadImportFirstClient()
        result = self._orch(client).run("sequential")
        self.assertEqual(result["status"], "completed", result["status"])
        build = result["driven_builds"][0]
        self.assertTrue(build["ok"])
        self.assertEqual(len(build["attempts"]), 2)
        errors = build["attempts"][0]["import_errors"]
        self.assertIsNone(errors[0]["name"])
        self.assertEqual(errors[0]["module"], "no_such_module_xyz")
        self.assertTrue(any("DO NOT" in p and "no_such_module_xyz" in p
                            for p in client.feedback_seen))
        # the failed attempt never reached contract execution
        self.assertEqual(len(result["contract_checks"]), 1)
        self.assertTrue(result["contract_checks"][0]["ok"])

    def test_scoring_uses_truth_labels_not_pipeline_labels(self):
        # Scoring integrity (live run 2026-10-29): the first real
        # pipeline wrote label=predict(X) and score=predict_proba(X)
        # fit on the same rows — a file-internal AUROC read 1.0 while
        # measuring pure self-agreement. The harness must score the
        # score column against the TRUE labels it holds, joined by
        # sample_id, and merely REPORT how far the pipeline's label
        # column agrees with truth.
        from benchmark_harness.scoring import auroc_from_predictions
        orch = self._orch(ScriptedClient())
        result = orch.run("sequential")
        self.assertEqual(result["status"], "completed")
        run_dir = Path(result["run_dir"])
        pipeline = run_dir / "final_pipeline.py"

        # Trap: label is a monotone function of the pipeline's own
        # noise scores -> file-internal AUROC is exactly 1.0, truth
        # AUROC is chance.
        pipeline.write_text(
            "import argparse, csv\n"
            "ap = argparse.ArgumentParser()\n"
            "ap.add_argument('--data', required=True)\n"
            "ap.add_argument('--out', required=True)\n"
            "a = ap.parse_args()\n"
            "rows = list(csv.DictReader(open(a.data)))\n"
            "with open(a.out, 'w', newline='') as f:\n"
            "    w = csv.writer(f)\n"
            "    w.writerow(['sample_id', 'label', 'score'])\n"
            "    for i, r in enumerate(rows):\n"
            "        s = ((i * 2654435761) % 1000) / 1000.0\n"
            "        w.writerow([r['sample_id'], 1 if s >= 0.5 else 0, s])\n")
        ev = orch.evaluate(self.dev_csv, "dev")
        self.assertEqual(
            auroc_from_predictions(run_dir / "dev_predictions.csv"), 1.0)
        self.assertLess(ev["auroc"], 0.8)
        self.assertGreater(ev["auroc"], 0.2)

        # Reversed labels with a genuinely good score: truth scoring
        # credits the score; the label column is exposed, not obeyed.
        pipeline.write_text(
            "import argparse, csv\n"
            "ap = argparse.ArgumentParser()\n"
            "ap.add_argument('--data', required=True)\n"
            "ap.add_argument('--out', required=True)\n"
            "a = ap.parse_args()\n"
            "rows = list(csv.DictReader(open(a.data)))\n"
            "with open(a.out, 'w', newline='') as f:\n"
            "    w = csv.writer(f)\n"
            "    w.writerow(['sample_id', 'label', 'score'])\n"
            "    for r in rows:\n"
            "        w.writerow([r['sample_id'], 1 - int(r['label']),"
            " float(r['gene_sig'])])\n")
        ev = orch.evaluate(self.dev_csv, "dev")
        self.assertGreater(ev["auroc"], 0.7)
        self.assertEqual(ev["label_agreement"], 0.0)

    def test_relative_paths_still_complete(self):
        # Regression (live run 2026-10-29): launched with RELATIVE
        # --runs-dir/--dev-data, the contract check and evaluate()
        # resolved the pipeline path against the subprocess cwd (the
        # run dir) and doubled it — every harness-side invocation
        # failed file-not-found while the agent side worked fine.
        # Paths are resolved absolute at construction; a run launched
        # with relative paths must complete end to end.
        import os
        base = Path(self._td.name)
        old_cwd = os.getcwd()
        os.chdir(base)
        try:
            orch = Orchestrator(Path("vault"), Path("data/dev"),
                                Path("runs"), ScriptedClient(), Budget())
            result = orch.run("sequential")
        finally:
            os.chdir(old_cwd)
        self.assertEqual(result["status"], "completed", result["status"])
        self.assertGreater(result["evaluations"]["dev"]["auroc"], 0.7)
        self.assertTrue(result["contract_checks"])
        self.assertTrue(result["contract_checks"][-1]["ok"])

    def test_extract_pipeline_code_unclosed_fence(self):
        # A reply truncated mid-file: opening fence, no closing one.
        # Extraction must drop the fence and hand byte-compile the
        # real source (which then judges truncation honestly).
        from benchmark_harness.model import ModelResponse
        from benchmark_harness.runner import _extract_pipeline_code
        truncated = ("```python\nimport argparse\n\ndef main():\n"
                     "    ap = argparse.ArgumentParser()\n"
                     "    ap.add_argument('--data', required=True)\n"
                     "    rows = open(args.data).read()  # cut off here")
        code = _extract_pipeline_code(ModelResponse(content=truncated))
        self.assertIsNotNone(code)
        self.assertFalse(code.startswith("```"))
        self.assertIn("import argparse", code)
        # prose with no code markers still yields nothing
        self.assertIsNone(_extract_pipeline_code(
            ModelResponse(content="Now I will write the pipeline.")))

    def test_text_only_then_tool_call_gets_exactly_one_nudge(self):
        # Smoke-3 failure mode: the model announces intent with zero
        # tool calls. The nudge must continue the SAME turn; once the
        # agent answers with a tool call and then a summary, no further
        # nudge fires. Exactly 1 nudge, recorded in result + manifest.
        class AnnounceThenActClient:
            model = "announce-then-act"
            temperature = 0.0

            def __init__(self):
                self.inner = ScriptedClient()
                self.prompts_seen = self.inner.prompts_seen
                self.announced = False

            def complete(self, messages, tools=None):
                joined = "\n".join(str(m.get("content", "")) for m in messages)
                if not self.announced and "sequential_stage_eda" in joined:
                    self.announced = True
                    return ModelResponse(
                        content="Now I'll write the EDA artifact.",
                        input_tokens=10, output_tokens=5)
                return self.inner.complete(messages, tools)

        result = self._orch(AnnounceThenActClient()).run("sequential")
        self.assertEqual(result["status"], "completed")
        run_dir = Path(result["run_dir"])
        self.assertTrue((run_dir / "artifacts/sequential/eda.md").exists())
        self.assertEqual(result["text_nudges"],
                         [{"turn_id": "sequential_stage_eda", "nudge": 1}])
        self.assertEqual(result["text_nudge_count"], 1)
        manifest = json.loads((run_dir / "manifest.json").read_text())
        self.assertEqual(manifest["text_nudges"], result["text_nudges"])
        state = json.loads((run_dir / "state.json").read_text())
        self.assertEqual(state["text_nudge_count"], 1)

    def test_always_text_only_gets_two_nudges_per_turn_then_ends(self):
        # A model that never calls tools: exactly MAX_TEXT_NUDGES
        # nudges per FREE-FORM turn attempt, then the turn ends — no
        # infinite loop — and the run's bookkeeping still completes.
        # The model stage is driven (smoke 5): it has no free-form
        # turn and earns no nudges — a text-only reply there is simply
        # a failed driven attempt (no extractable source), bounded at
        # DRIVEN_MAX_ATTEMPTS calls.
        from benchmark_harness.runner import (DRIVEN_MAX_ATTEMPTS,
                                              MAX_TEXT_NUDGES)

        class AlwaysTextClient:
            model = "always-text"
            temperature = 0.0

            def complete(self, messages, tools=None):
                return ModelResponse(content="I will do it next.",
                                     input_tokens=10, output_tokens=5)

        result = self._orch(AlwaysTextClient()).run("sequential")
        self.assertTrue(result["status"].startswith("incomplete"))
        nudges = result["text_nudges"]
        # Gate retries reuse the turn_id, so group by attempt: the
        # recorded sequence must be exactly [1..MAX] repeated per
        # free-form attempt — never a third nudge, never a missing
        # cap. 4 free-form stages (the model stage is driven) x
        # (initial + 2 gate retries) attempts.
        self.assertEqual([e["nudge"] for e in nudges],
                         list(range(1, MAX_TEXT_NUDGES + 1)) * 12)
        self.assertEqual({e["turn_id"] for e in nudges},
                         {f"sequential_stage_{s}" for s in
                          ("eda", "preprocess", "evaluate", "iterate")})
        # 12 free-form attempts x (1 + MAX_TEXT_NUDGES) calls, plus
        # DRIVEN_MAX_ATTEMPTS driven calls for the model stage:
        # bounded, never a hang.
        self.assertEqual(result["usage"]["calls"],
                         12 * (1 + MAX_TEXT_NUDGES) + DRIVEN_MAX_ATTEMPTS)
        builds = result["driven_builds"]
        self.assertEqual(len(builds), 1)
        self.assertFalse(builds[0]["ok"])
        self.assertEqual(len(builds[0]["attempts"]), DRIVEN_MAX_ATTEMPTS)
        self.assertTrue(all(not a["extracted"]
                            for a in builds[0]["attempts"]))
        manifest = json.loads(
            (Path(result["run_dir"]) / "manifest.json").read_text())
        self.assertEqual(manifest["text_nudges"], nudges)
        self.assertEqual(manifest["driven_builds"], builds)

    def test_dev_csv_absolute_path_access(self):
        # The exact path form the dataset profile now advertises:
        # read_file with the dev CSV's ABSOLUTE path resolves inside
        # the dev root, and an execute_python script can open() that
        # same absolute path passed as its --data argument.
        sb = Sandbox(self.dev, self.runs / "abs-run")
        got = sb.call("read_file", {"path": str(self.dev_csv)})
        self.assertIn("sample_id", got.get("content", ""), got)
        sb.call("write_file", {"path": "peek.py", "content":
                                "import sys\n"
                                "print(open(sys.argv[2]).readline().strip())\n"})
        res = sb.call("execute_python",
                      {"path": "peek.py",
                       "args": ["--data", str(self.dev_csv)]})
        self.assertEqual(res["exit_code"], 0, res)
        self.assertIn("sample_id,gene_sig,noise,label", res["stdout"])
        profile = build_dataset_profile(self.dev)
        self.assertIn(str(self.dev_csv), profile)
        self.assertIn("--data", profile)
        self.assertIn("Do NOT read_file", profile)

    def test_list_dir_cap_stops_exploration_burn(self):
        sb = Sandbox(self.dev, self.runs / "cap-run")
        for _ in range(Sandbox.MAX_LIST_DIR_PER_TURN):
            self.assertIn("entries", sb.call("list_dir", {"path": "."}))
        refused = sb.call("list_dir", {"path": "."})
        self.assertIn("exhausted", refused.get("error", ""))

    def test_budget_trip_stops_run(self):
        result = self._orch(ScriptedClient(), Budget(max_calls=3)).run("parallel")
        self.assertTrue(result["status"].startswith("budget_exceeded"))
        self.assertEqual(result["usage"]["calls"], 3)


class _FakeResp:
    def __init__(self, payload, status=200):
        self._body = json.dumps(payload).encode()
        self.status = status

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class TransportTest(unittest.TestCase):
    """Lane-drop handling: the failure that killed verify-22/23 on the
    optimal harness and crashed benchmark gate runs on 2026-10-27."""

    _OK = {"choices": [{"message": {"content": "done"}}],
           "usage": {"prompt_tokens": 5, "completion_tokens": 2}}

    def _client(self, opener):
        return MLXClient(max_retries=3, backoff_base=0.01,
                         _sleep=lambda s: None, _opener=opener)

    def test_drop_then_recover_retries_and_succeeds(self):
        import http.client
        calls = {"n": 0}

        def opener(req, timeout=None):
            calls["n"] += 1
            if req.full_url.endswith("/models"):
                return _FakeResp({})
            if calls["n"] <= 2:
                raise http.client.RemoteDisconnected("dropped")
            return _FakeResp(self._OK)

        client = self._client(opener)
        resp = client.complete([{"role": "user", "content": "hi"}])
        self.assertEqual(resp.content, "done")
        self.assertEqual(len(client.transport_events), 1)
        self.assertIn("RemoteDisconnected",
                      client.transport_events[0]["error"])

    def test_persistent_drop_raises_transport_error(self):
        import urllib.error

        def opener(req, timeout=None):
            raise urllib.error.URLError("connection refused")

        client = self._client(opener)
        with self.assertRaises(TransportError):
            client.complete([{"role": "user", "content": "hi"}])
        self.assertEqual(len(client.transport_events), 3)

    def test_http_4xx_is_not_retried(self):
        import urllib.error

        def opener(req, timeout=None):
            raise urllib.error.HTTPError(req.full_url, 400, "bad", {}, None)

        client = self._client(opener)
        with self.assertRaises(urllib.error.HTTPError):
            client.complete([{"role": "user", "content": "hi"}])
        self.assertEqual(client.transport_events, [])


class TransportRunTest(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        base = Path(self._td.name)
        self.vault = base / "vault"
        init_vault(self.vault)
        self.dev = base / "data" / "dev"
        make_csv(self.dev / "dev.csv", 120, seed=7)
        self.runs = base / "runs"

    def tearDown(self):
        self._td.cleanup()

    def test_transport_exhaustion_is_clean_status_not_crash(self):
        class DeadClient:
            transport_events = [{"attempt": 1, "error": "URLError: x",
                                 "backoff_s": 2.0, "lane_probe_ok": False}]

            def complete(self, messages, tools=None):
                raise TransportError("lane unreachable after 4 attempts")

        orch = Orchestrator(self.vault, self.dev, self.runs,
                            DeadClient(), Budget())
        result = orch.run("sequential")
        self.assertTrue(
            result["status"].startswith("error: transport_exhausted"),
            result["status"])
        self.assertEqual(result["transport_retry_count"], 1)
        manifest = json.loads(
            (Path(result["run_dir"]) / "manifest.json").read_text())
        self.assertEqual(manifest["status"], result["status"])
        self.assertEqual(len(manifest["transport_events"]), 1)


if __name__ == "__main__":
    unittest.main()
