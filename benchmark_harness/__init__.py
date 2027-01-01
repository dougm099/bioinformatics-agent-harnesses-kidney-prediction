"""Benchmark harness for the kidney transplant rejection prediction study.

One Python orchestrator runs the same local model in two modes —
sequential pipeline vs. time-shared multi-agent — under equal compute
budgets, with the hidden test set isolated and all scoring done by the
harness. See ../README.md and the orchestration design doc.
"""

__all__ = ["vault", "budget", "model", "tools", "scoring", "runner", "cli"]
