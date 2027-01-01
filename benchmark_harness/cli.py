"""Command line for the benchmark harness.

Examples (from the benchmark-harness directory):

  python -m benchmark_harness init-vault --vault ./vault-agents
  python -m benchmark_harness run --mode parallel --vault ./vault-agents \
      --dev-data ./data/dev --runs-dir ./runs --model scripted
  python -m benchmark_harness run --mode sequential --vault ./vault-agents \
      --dev-data ./data/dev --runs-dir ./runs --model mlx
  python -m benchmark_harness evaluate --run-dir ./runs/parallel/<run_id> \
      --test-data ./data/test/GSE14346.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .budget import Budget
from .model import MLXClient, ScriptedClient
from .runner import Orchestrator
from .vault import init_vault


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="benchmark_harness")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init-vault", help="write template agent nodes")
    p_init.add_argument("--vault", required=True)

    p_run = sub.add_parser("run", help="run one system (sequential|parallel)")
    p_run.add_argument("--mode", choices=["sequential", "parallel"], required=True)
    p_run.add_argument("--vault", required=True)
    p_run.add_argument("--dev-data", required=True)
    p_run.add_argument("--runs-dir", required=True)
    p_run.add_argument("--model", choices=["scripted", "mlx"], default="scripted")
    p_run.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p_run.add_argument("--rounds", type=int, default=2)
    p_run.add_argument("--max-tool-iters", type=int, default=20)
    p_run.add_argument("--transport-retries", type=int, default=3,
                       help="call-level retries on a dropped model-lane "
                            "connection before a run ends as "
                            "error: transport_exhausted (default: 3)")
    p_run.add_argument("--exec-python", default=None,
                       help="interpreter for agent code execution AND "
                            "harness scoring (default: sys.executable); "
                            "point at an isolated run venv, never the "
                            "model-serving venv")
    p_run.add_argument("--max-calls", type=int, default=200)
    p_run.add_argument("--max-tokens", type=int, default=2_000_000)
    p_run.add_argument("--max-wall", type=float, default=14_400.0)
    p_run.add_argument("--max-exec", type=float, default=3_600.0)

    p_eval = sub.add_parser("evaluate", help="harness-only hidden-test scoring")
    p_eval.add_argument("--run-dir", required=True)
    p_eval.add_argument("--test-data", required=True)
    p_eval.add_argument("--exec-python", default=None,
                        help="interpreter the pipeline is scored with; "
                             "must match the one the run used "
                             "(default: sys.executable)")

    args = ap.parse_args(argv)

    if args.cmd == "init-vault":
        written = init_vault(Path(args.vault))
        print(json.dumps({"written": [str(p) for p in written]}, indent=2))
        return 0

    if args.cmd == "run":
        client = (ScriptedClient() if args.model == "scripted" else
                  MLXClient(base_url=args.base_url,
                            max_retries=args.transport_retries))
        budget = Budget(max_calls=args.max_calls, max_tokens=args.max_tokens,
                        max_wall_seconds=args.max_wall,
                        max_exec_seconds=args.max_exec)
        orch = Orchestrator(Path(args.vault), Path(args.dev_data),
                            Path(args.runs_dir), client, budget,
                            rounds=args.rounds,
                            max_tool_iters=args.max_tool_iters,
                            exec_python=args.exec_python)
        result = orch.run(args.mode)
        print(json.dumps(result, indent=2))
        return 0

    if args.cmd == "evaluate":
        run_dir = Path(args.run_dir)
        manifest = json.loads((run_dir / "manifest.json").read_text("utf-8"))
        orch = Orchestrator(Path("."), Path("."), run_dir.parent.parent,
                            ScriptedClient(), exec_python=args.exec_python)
        orch.run_dir = run_dir
        orch.manifest = manifest
        result = orch.evaluate(Path(args.test_data), "test")
        manifest.setdefault("evaluations", {})["test"] = result
        (run_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
