"""Compute budget: equal caps for both systems, enforced by the harness.

A budget trip is real by construction: the ledger counts fresh input +
output tokens from the model server's own usage fields (cache reads are
not fresh tokens), wall-clock from run start, and code-execution seconds.
When a cap is hit the run stops and the last valid submission is scored.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field


class BudgetExceeded(Exception):
    pass


@dataclass
class Budget:
    max_calls: int = 200
    max_tokens: int = 2_000_000
    max_wall_seconds: float = 14_400.0
    max_exec_seconds: float = 3_600.0

    def caps(self) -> dict:
        return {
            "max_calls": self.max_calls,
            "max_tokens": self.max_tokens,
            "max_wall_seconds": self.max_wall_seconds,
            "max_exec_seconds": self.max_exec_seconds,
        }


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    exec_seconds: float = 0.0
    _t0: float = field(default_factory=time.monotonic, repr=False)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def wall_seconds(self) -> float:
        return time.monotonic() - self._t0

    def totals(self) -> dict:
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "exec_seconds": round(self.exec_seconds, 3),
            "wall_seconds": round(self.wall_seconds, 3),
        }


class BudgetLedger:
    def __init__(self, budget: Budget):
        self.budget = budget
        self.usage = Usage()

    def check_before_call(self) -> None:
        b, u = self.budget, self.usage
        if u.calls >= b.max_calls:
            raise BudgetExceeded(f"call cap reached ({u.calls}/{b.max_calls})")
        if u.total_tokens >= b.max_tokens:
            raise BudgetExceeded(f"token cap reached ({u.total_tokens}/{b.max_tokens})")
        if u.wall_seconds >= b.max_wall_seconds:
            raise BudgetExceeded(f"wall-clock cap reached ({u.wall_seconds:.0f}s)")

    def charge_call(self, input_tokens: int, output_tokens: int) -> None:
        self.usage.calls += 1
        self.usage.input_tokens += int(input_tokens)
        self.usage.output_tokens += int(output_tokens)

    def charge_exec(self, seconds: float) -> None:
        self.usage.exec_seconds += float(seconds)
        if self.usage.exec_seconds > self.budget.max_exec_seconds:
            raise BudgetExceeded(
                f"exec-time cap exceeded ({self.usage.exec_seconds:.0f}s/"
                f"{self.budget.max_exec_seconds:.0f}s)"
            )
