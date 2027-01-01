# Bioinformatics Benchmark Harness — Does Agent Architecture Change Pipeline Quality?

Purpose-built Python orchestrator for an Advanced Bioinformatics course
project (December 2026) by Douglas Miranda. Paper: [`paper/paper.pdf`](paper/paper.pdf).
Results: [`results/`](results/README.md). It runs the **same local model** (Qwen3-Coder-30B-class
via the MLX server on the Mac mini) through **two agent architectures**
under **equal compute budgets**, so architecture is the only variable:

- **Sequential** — an Agentomics-style fixed stage pipeline, one
  continuous thread (EDA → preprocessing → model → dev evaluation →
  iterate).
- **Parallel** — Manager + Bioinformatics + Data/Statistics + ML Engineer
  specialists + Critic, in barrier-synchronized rounds.

Design source: `../files/orchestration-design-2026-10-27.md` (§5
time-sharing, §5a vault-node agents). This harness is deliberately **not**
Argus/Hermes: a benchmark needs deterministic orchestration its author
controls line by line.

## How it works

- **Agents are vault nodes.** Each agent is a Markdown node (role prompt +
  memory + project links) in a vault directory. The orchestrator reads the
  node at each turn, assembles that turn's context (role + memory summary
  + pointers — never pasted file contents), makes **one** model call, runs
  tool calls in the sandbox, and writes the outcome back to the node. Only
  the orchestrator writes nodes during a run.
- **Time-sharing, one live sequence.** All model calls pass through a
  single lock in the orchestrator. Many agents exist as state on disk;
  exactly one sequence is ever in the GPU. Parallel means organizational
  parallelism (separate contexts, same round, critic review), not
  simultaneous inference.
- **The harness owns the experiment.** Data gatekeeping (agents can only
  read `data/dev/` + their run dir — the GSE14346 test set is outside
  every agent-readable path), the tool allowlist (`list_dir`, `read_file`,
  `write_file`, `execute_python` — jailed, timed, no shell), the budget
  ledger (calls / fresh tokens / wall-clock / exec-seconds, identical caps
  for both systems), all code execution, and all scoring (AUROC computed
  here, never by the model).
- **Reproducibility.** Every run writes `manifest.json` (model, settings,
  budget caps, and each agent's role prompt **text + SHA-256 hash** as read
  from its vault node), `prompts.log` (every prompt/response/usage — the
  methods audit trail), `state.json`, artifacts, and `*_metrics.json`.

## Layout

```
benchmark_harness/
  vault.py    agent nodes: parse, role hash, memory write-back, templates
  budget.py   equal caps + usage ledger (fresh tokens only)
  model.py    MLXClient (OpenAI-compatible) + ScriptedClient (test double)
  tools.py    the sandbox: allowlist, path jail, timed execute_python
  scoring.py  rank-based AUROC, stdlib only
  runner.py   the orchestrator: turn loop, both modes, hidden-test eval
  cli.py      init-vault / run / evaluate
runs/{sequential|parallel}/{run_id}/   per-run outputs (created at runtime)
```

## Quick start (demo, no model needed)

```bash
cd bioinformatics-benchmark-harness
python examples/make_synth_data.py /tmp/bench-demo-data     # SYNTHETIC data
python -m benchmark_harness init-vault --vault /tmp/bench-vault
python -m benchmark_harness run --mode parallel --model scripted \
    --vault /tmp/bench-vault --dev-data /tmp/bench-demo-data/dev \
    --runs-dir /tmp/bench-runs
python -m benchmark_harness run --mode sequential --model scripted \
    --vault /tmp/bench-vault --dev-data /tmp/bench-demo-data/dev \
    --runs-dir /tmp/bench-runs
python -m benchmark_harness evaluate \
    --run-dir /tmp/bench-runs/parallel/<run_id> \
    --test-data /tmp/bench-demo-data/test/test.csv
python -m unittest discover -s tests -v
```

## Real runs (on the mini)

Stage GSE15296 as CSV in `data/dev/` and GSE14346 as CSV somewhere only
the operator can read. Point `--vault` at the vault's agent-node folder,
use `--model mlx` (defaults to `http://127.0.0.1:8080/v1`), keep the
budget flags **identical across modes**, and run replicates per system —
report mean/variance, not a single lucky run. `evaluate` is run by the
operator only, after a run submits.

## Honest limits

- `execute_python` is jailed by path and timeout, but a stdlib sandbox
  cannot hard-block network from executed code; on the mini, run with no
  external route available to the run user.
- The sequential mode's stage prompts and the parallel role prompts are
  part of the apparatus: once real runs start, freeze the vault nodes —
  the manifest hash will prove they didn't drift.


## Headline result

Across 30 runs, the parallel multi-agent system reached the best held-out
AUROC (0.9232, vs. the published 0.925 reference) but completed only 4 of
15 runs; the sequential single-agent system completed 12 of 15 with a best
of 0.9054. Ceilings match; reliability does not. See
[`results/README.md`](results/README.md) for the full summary and
[`paper/paper.pdf`](paper/paper.pdf) for methods and threats to validity.

## Acknowledgements

AI coding assistants (OpenAI Codex and Anthropic Muse) were used to help
implement the benchmark harness and analysis tooling, working from the
author's design specifications. The author designed the study, made all
methodological decisions, reviewed and executed all code, and takes full
responsibility for the analysis and its results.

## Turned-in project artifacts

This repo also carries the course-project submission artifacts:
`agent-models/` (the 16 completed agent-built pipelines — 12 sequential,
4 parallel — with their code, dev/test metrics, and MANIFEST.csv),
`human-baseline/`, `project-notebook.ipynb`, `score.py`,
`baseline_dev_predictions.csv`, and `presentation.pptx`. The GEO
datasets (66 MB) and presentation video (108 MB) are not in git; the
datasets are public at NCBI GEO (GSE15296, GSE14346).
