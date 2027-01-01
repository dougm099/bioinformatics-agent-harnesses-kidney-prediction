"""Model clients.

MLXClient talks to the resident local model through its OpenAI-compatible
API (mlx_lm.server). ScriptedClient is a deterministic test/demo double: it
keys its behaviour off the TURN_ID tag the runner puts in each turn prompt,
performs the same tool calls a real model would, and tracks how many calls
are in flight so tests can prove the orchestrator serializes inference
(max_in_flight must stay 1 — time-sharing, never simultaneous sequences).
"""

from __future__ import annotations

import http.client
import json
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field


class TransportError(Exception):
    """The model lane dropped and did not recover within the retry
    budget. Distinct from a model/tool failure: the request never got a
    usable response. Runners must record this as a clean run status
    (data for the study's reliability accounting), never let it crash
    the run with a raw exception and no manifest."""


@dataclass
class ModelResponse:
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)  # {name, arguments}
    input_tokens: int = 0
    output_tokens: int = 0


def _est_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class MLXClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080/v1",
        model: str = "mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit",
        temperature: float = 0.2,
        timeout: float = 1200.0,
        max_retries: int = 3,
        backoff_base: float = 2.0,
        probe_timeout: float = 10.0,
        _sleep=time.sleep,
        _opener=None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        # Call-level transport retry: a dropped connection (the failure
        # that killed verify-22/23 on the optimal harness and crashed
        # benchmark gate runs on 2026-10-27) costs seconds of backoff,
        # not the whole run. Retries are NOT charged to the run's model
        # budget — no response was produced — but every retry is
        # recorded in transport_events so the study can report them.
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.probe_timeout = probe_timeout
        self._sleep = _sleep
        self._opener = _opener or urllib.request.urlopen
        self.transport_events: list[dict] = []

    def _probe_lane(self) -> bool:
        """Best-effort health probe of the model server. Never raises:
        a failed probe just means the backoff wait still applies."""
        try:
            req = urllib.request.Request(
                f"{self.base_url}/models", method="GET")
            with self._opener(req, timeout=self.probe_timeout) as resp:
                return 200 <= resp.status < 500
        except Exception:
            return False

    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> ModelResponse:
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if tools:
            payload["tools"] = tools
        data = None
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with self._opener(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except (urllib.error.URLError, http.client.RemoteDisconnected,
                    ConnectionError, TimeoutError, OSError) as e:
                if isinstance(e, urllib.error.HTTPError) and e.code < 500:
                    raise  # a 4xx is a request problem, not a lane drop
                last_exc = e
                if attempt >= self.max_retries:
                    break
                wait = self.backoff_base * (2 ** attempt)
                lane_up = self._probe_lane()
                self.transport_events.append({
                    "attempt": attempt + 1,
                    "error": f"{type(e).__name__}: {e}",
                    "backoff_s": wait,
                    "lane_probe_ok": lane_up,
                })
                self._sleep(wait)
        if data is None:
            raise TransportError(
                f"model lane unreachable after {self.max_retries + 1} "
                f"attempts: {type(last_exc).__name__}: {last_exc}")
        msg = data["choices"][0]["message"]
        tool_calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"_raw": args}
            tool_calls.append({"name": fn.get("name", ""), "arguments": args})
        usage = data.get("usage") or {}
        return ModelResponse(
            content=msg.get("content") or "",
            tool_calls=tool_calls,
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
        )


PIPELINE_SRC = '''"""Final pipeline: score samples by the gene_sig feature.
Written by the agent, executed blind by the harness on dev and test data.
"""
import argparse
import csv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.data, newline="") as f:
        rows = list(csv.DictReader(f))
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "label", "score"])
        for r in rows:
            w.writerow([r["sample_id"], r["label"], float(r["gene_sig"])])


if __name__ == "__main__":
    main()
'''


class ScriptedClient:
    """Deterministic stand-in for the model, for tests and the demo."""

    def __init__(self, delay: float = 0.01):
        self.delay = delay
        self.in_flight = 0
        self.max_in_flight = 0
        self._lock = threading.Lock()
        self.prompts_seen: list[str] = []

    # -- behaviour table -------------------------------------------------
    def _actions_for(self, turn_id: str, agent: str) -> tuple[list[dict], str]:
        slug = agent.lower()
        if turn_id.endswith("manager_decompose"):
            return (
                [{"name": "write_file", "arguments": {
                    "path": "artifacts/manager/plan.md",
                    "content": "# Plan\n- Bioinformatics: feature meaning\n"
                               "- DataStatistics: EDA + leakage checks\n"
                               "- MLEngineer: model + training code\n"}}],
                "Plan written to artifacts/manager/plan.md with three subtask specs.",
            )
        if ".specialist." in turn_id:
            rnd = "round2" if ".round2." in turn_id else "round1"
            return (
                [{"name": "write_file", "arguments": {
                    "path": f"artifacts/{slug}/{rnd}.md",
                    "content": f"# {agent} {rnd}\nFindings recorded for {rnd}; "
                               "assumptions and risks listed.\n"}}],
                f"{agent} {rnd} artifact written.",
            )
        if ".critic" in turn_id:
            rnd = "round2" if ".round2." in turn_id else "round1"
            return (
                [{"name": "write_file", "arguments": {
                    "path": f"artifacts/critic/critique_{rnd}.md",
                    "content": f"# Critique {rnd}\nLeakage checked; CV design "
                               "acceptable; minor fixes requested.\n"}}],
                f"Critique for {rnd} written; no blocking flaws.",
            )
        if turn_id.endswith("manager_merge"):
            return (
                [{"name": "write_file", "arguments": {
                    "path": "artifacts/manager/merge.md",
                    "content": "# Merge\nIntegrated plan resolving specialist "
                               "conflicts per the critique.\n"}}],
                "Merged plan written to artifacts/manager/merge.md.",
            )
        if turn_id.endswith("manager_final"):
            return ([], "Final integration complete; ready for pipeline build.")
        if turn_id.endswith("final_build") or turn_id.endswith("stage_model"):
            calls = [{"name": "write_file", "arguments": {
                "path": "final_pipeline.py", "content": PIPELINE_SRC}}]
            if turn_id.endswith("stage_model"):
                calls.insert(0, {"name": "write_file", "arguments": {
                    "path": "artifacts/sequential/model.md",
                    "content": "# Stage model\nModel designed and trained.\n"}})
            return (calls, "final_pipeline.py written.")
        if turn_id.startswith("sequential_stage_"):
            stage = turn_id.rsplit("_", 1)[-1]
            return (
                [{"name": "write_file", "arguments": {
                    "path": f"artifacts/sequential/{stage}.md",
                    "content": f"# Stage {stage}\nCompleted.\n"}}],
                f"Stage {stage} complete.",
            )
        return ([], f"{agent} turn complete.")

    # -- client interface --------------------------------------------------
    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> ModelResponse:
        with self._lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            time.sleep(self.delay)
            joined = "\n".join(str(m.get("content", "")) for m in messages)
            self.prompts_seen.append(joined)
            m = re.search(r"TURN_ID:\s*(\S+)", joined)
            turn_id = m.group(1) if m else ""
            agent = ""
            sysmsg = messages[0].get("content", "") if messages else ""
            flat_sys = re.sub(r"[^a-z0-9]", "", sysmsg.lower())
            # Identify the agent by the EARLIEST name occurrence in the
            # system prompt: every role prompt opens "You are the X", while
            # other roles are only mentioned later in the text (e.g. the ML
            # Engineer's prompt references the Data/Statistics plan). A
            # fixed-order substring check misroutes those turns.
            best_idx: int | None = None
            for name in ("Manager", "Bioinformatics", "DataStatistics",
                         "MLEngineer", "Critic", "SequentialPipeline"):
                idx = flat_sys.find(re.sub(r"[^a-z0-9]", "", name.lower()))
                if idx >= 0 and (best_idx is None or idx < best_idx):
                    agent, best_idx = name, idx
            already_called = any(
                msg.get("role") == "assistant" and msg.get("tool_calls")
                for msg in messages
            )
            flat = " ".join(joined.split())
            if already_called:
                _, final = self._actions_for(turn_id, agent or "Agent")
                return ModelResponse(
                    content=final,
                    input_tokens=_est_tokens(flat),
                    output_tokens=_est_tokens(final),
                )
            calls, final = self._actions_for(turn_id, agent or "Agent")
            if calls:
                return ModelResponse(
                    content="",
                    tool_calls=calls,
                    input_tokens=_est_tokens(flat),
                    output_tokens=16,
                )
            return ModelResponse(
                content=final,
                input_tokens=_est_tokens(flat),
                output_tokens=_est_tokens(final),
            )
        finally:
            with self._lock:
                self.in_flight -= 1
