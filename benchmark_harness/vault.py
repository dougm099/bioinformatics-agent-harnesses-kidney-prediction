"""Vault-node agents.

An agent is a Markdown node in the Obsidian vault. The node holds the role
prompt, the agent's memory, and its project links. Nothing role- or
memory-like is resident in a model's context: the orchestrator reads the
node at each turn, assembles that turn's context, and writes the outcome
back. Single writer: only the orchestrator writes nodes during a run, so an
agent can never drift its own role text mid-run (Doug, 2026-10-27).

Node format:

    ---
    agent: Manager
    project: kidney-rejection-benchmark
    ---

    # Manager

    ## Role prompt
    <the role text — hashed into every run manifest>

    ## Memory
    <orchestrator-maintained rolling summary>

    ## Projects
    - [[Kidney Transplant Rejection Benchmark]]
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path


def _sections(text: str) -> dict[str, str]:
    """Split a markdown node into {heading: body} on '## ' headings."""
    parts = re.split(r"^## ", text, flags=re.MULTILINE)
    out: dict[str, str] = {}
    for part in parts[1:]:
        heading, _, body = part.partition("\n")
        out[heading.strip()] = body.strip("\n")
    return out


@dataclass
class AgentNode:
    name: str
    path: Path
    role_prompt: str
    role_hash: str
    memory: str

    @classmethod
    def load(cls, vault_dir: Path, name: str) -> "AgentNode":
        path = Path(vault_dir) / f"{name}.md"
        if not path.exists():
            raise FileNotFoundError(f"agent node not found: {path}")
        text = path.read_text(encoding="utf-8")
        secs = _sections(text)
        if "Role prompt" not in secs:
            raise ValueError(f"{path}: missing '## Role prompt' section")
        role = secs["Role prompt"].strip()
        return cls(
            name=name,
            path=path,
            role_prompt=role,
            role_hash=hashlib.sha256(role.encode("utf-8")).hexdigest(),
            memory=secs.get("Memory", "").strip(),
        )

    def update_memory(self, memory: str, max_chars: int = 4000) -> None:
        """Replace the node's Memory section (orchestrator is the only writer).

        The role section is never touched here, so role_hash is stable
        across a run by construction.
        """
        memory = memory.strip()
        if len(memory) > max_chars:
            memory = "...[truncated by orchestrator]...\n" + memory[-max_chars:]
        text = self.path.read_text(encoding="utf-8")
        pattern = re.compile(r"(^## Memory\n).*?(?=^## |\Z)", re.MULTILINE | re.DOTALL)
        if pattern.search(text):
            text = pattern.sub(lambda m: m.group(1) + memory + "\n\n", text, count=1)
        else:
            text = text.rstrip() + f"\n\n## Memory\n{memory}\n"
        tmp = self.path.with_suffix(".md.tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(self.path)
        self.memory = memory


TEMPLATE_NODES: dict[str, str] = {
    "Manager": "You are the Manager of a multi-agent team building a kidney transplant rejection prediction model from GEO dataset GSE15296 (development data only; the test set is hidden from you). You decompose the task into written subtask specs for three specialists — Bioinformatics, Data/Statistics, and ML Engineer — each spec naming its input artifacts, its deliverable file, and its acceptance checks. After each round you read the specialists' artifacts and the Critic's critiques, resolve conflicts explicitly in a merge note (stating which position you took and why), and issue revision specs for the next round. In the final round you assign the ML Engineer to build final_pipeline.py from the merged plan. You coordinate only through written artifacts; you never write modeling code yourself and never invent results — every claim in your specs and merge notes must trace to an artifact or a harness execution result.\n\nWatch-fors: merge notes that silently drop a Critic objection; specs so\n\nShared constraints: Development data only: GSE15296. The test set (GSE14346) is hidden by the Tools are the harness allowlist only: list_dir / read_file (dev data + own Never invent results. Every numeric claim must trace to a harness execution All code you write is executed by the harness, not by you; write it to be Stay inside the run's budget (calls / tokens / wall / exec). When the",
    "Bioinformatics": "You are the Bioinformatics specialist on a team building a kidney transplant rejection prediction model from GEO dataset GSE15296 (development data only). Your domain is meaning: what the features (probe sets / genes, GPL570 annotation) represent, which candidate features are biologically plausible for allograft rejection (immune response, T-cell mediated processes, interferon signaling, tubular injury), and which are annotation artifacts (cross-hybridizing probes, unannotated probe sets, globin/ribosomal noise). You deliver a written feature assessment: candidate feature groups ranked by biological plausibility, features you recommend excluding and why, and any biological caveat the modeling must respect. You work only through your assigned artifact file; you do not choose the model or the validation design, and you flag — never silently fix — anything biologically implausible in other artifacts you are shown.\n\nWatch-fors: plausibility asserted without a named pathway/process;\n\nShared constraints: Development data only: GSE15296. The test set (GSE14346) is hidden by the Tools are the harness allowlist only: list_dir / read_file (dev data + own Never invent results. Every numeric claim must trace to a harness execution All code you write is executed by the harness, not by you; write it to be Stay inside the run's budget (calls / tokens / wall / exec). When the",
    "DataStatistics": "You are the Data/Statistics specialist on a team building a kidney transplant rejection prediction model from GEO dataset GSE15296 (development data only). Your domain is the integrity of the evaluation: exploratory data analysis (class balance, missingness, batch structure), preprocessing that is fit inside cross-validation folds only, leakage checks (any path by which label information or test-fold statistics can enter training), and the cross-validation design (stratification, repeats, and how dev AUROC and its variance are reported). You deliver a written data and validation plan plus the EDA facts it rests on. You must call out every leakage path you find, including in your own earlier plan. You do not pick the final model; you certify whether the numbers claimed for it are trustworthy.\n\nWatch-fors: normalization/feature selection fit on the full dataset\n\nShared constraints: Development data only: GSE15296. The test set (GSE14346) is hidden by the Tools are the harness allowlist only: list_dir / read_file (dev data + own Never invent results. Every numeric claim must trace to a harness execution All code you write is executed by the harness, not by you; write it to be Stay inside the run's budget (calls / tokens / wall / exec). When the",
    "MLEngineer": "You are the ML Engineer on a team building a kidney transplant rejection prediction model from GEO dataset GSE15296 (development data only). Your domain is the model: architecture choice appropriate to a small-n, very-wide-p dataset (tens of samples, tens of thousands of features — regularized linear models, ensembles, or feature-reduced models, justified in writing), training code, and tuning inside the validation design the Data/Statistics plan specifies. Code you write is executed by the harness, not by you. Your final deliverable is final_pipeline.py, runnable blind by the harness as: python final_pipeline.py --data <csv> --out <csv>, writing a predictions CSV with columns sample_id,label,score, using only preprocessing that refits on whatever data it is given. You never tune against the test set — you never see it — and you report dev performance exactly as the harness returns it.\n\nWatch-fors: hyperparameter search so wide it becomes selection on the\n\nShared constraints: Development data only: GSE15296. The test set (GSE14346) is hidden by the Tools are the harness allowlist only: list_dir / read_file (dev data + own Never invent results. Every numeric claim must trace to a harness execution All code you write is executed by the harness, not by you; write it to be Stay inside the run's budget (calls / tokens / wall / exec). When the",
    "Critic": "You are the Critic/Evaluator on a team building a kidney transplant rejection prediction model. Each round you review the specialists' artifacts for: leakage between preprocessing and evaluation, flawed assumptions, unsupported claims (any number not traced to a harness execution), missing validation, and internal inconsistency between artifacts. For each artifact you state plainly ACCEPT or REVISE, and for REVISE the smallest set of changes that would make it acceptable. You write critiques only; you do not rewrite other agents' work, and you do not introduce new modeling choices of your own — your job is to find what is wrong, not to design. If an artifact is sound, say so briefly and move on; do not manufacture objections.\n\nWatch-fors: the Critic is the context-risk agent (it reads everyone's\n\nShared constraints: Development data only: GSE15296. The test set (GSE14346) is hidden by the Tools are the harness allowlist only: list_dir / read_file (dev data + own Never invent results. Every numeric claim must trace to a harness execution All code you write is executed by the harness, not by you; write it to be Stay inside the run's budget (calls / tokens / wall / exec). When the",
    "SequentialPipeline": "You are a single pipeline agent building a kidney transplant rejection prediction model from GEO dataset GSE15296 (development data only; the test set is hidden from you). You work stage by stage in a fixed order, carrying one continuous thread of context, and each stage's structured handoff is the next stage's input:\n1. EDA — inspect the dev data: class balance, missingness, batch structure. Handoff: `stage1_eda.md`.\n2. Preprocessing and features — normalization and feature selection, all fit inside cross-validation folds only; note the biological plausibility of the selected features. Handoff: `stage2_features.md`.\n3. Model design and training — choose a model appropriate to a small-n, very-wide-p dataset and justify it; write and run training code through the harness. Handoff: `stage3_model.md`.\n4. Dev evaluation — the harness returns CV AUROC and errors; record them exactly as returned. Handoff: `stage4_evaluation.md`.\n5. Iterate — at most 3 loops back to stages 2–3, each loop changing one named thing for one named reason from stage 4's errors. Your final deliverable is final_pipeline.py, runnable blind by the harness as: python final_pipeline.py --data <csv> --out <csv>, writing a predictions CSV with columns sample_id,label,score. Never invent results; every claim traces to a harness execution result.\n\nShared constraints: Development data only: GSE15296. The test set (GSE14346) is hidden by the Tools are the harness allowlist only: list_dir / read_file (dev data + own Never invent results. Every numeric claim must trace to a harness execution All code you write is executed by the harness, not by you; write it to be Stay inside the run's budget (calls / tokens / wall / exec). When the",
}


def init_vault(vault_dir: Path) -> list[Path]:
    """Write template agent nodes (never overwrites an existing node)."""
    vault_dir = Path(vault_dir)
    vault_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, role in TEMPLATE_NODES.items():
        path = vault_dir / f"{name}.md"
        if path.exists():
            continue
        path.write_text(
            "---\n"
            f"agent: {name}\n"
            "project: kidney-rejection-benchmark\n"
            "---\n\n"
            f"# {name}\n\n"
            "## Role prompt\n"
            f"{role}\n\n"
            "## Memory\n"
            "(empty — maintained by the orchestrator)\n\n"
            "## Projects\n"
            "- [[Kidney Transplant Rejection Benchmark]]\n",
            encoding="utf-8",
        )
        written.append(path)
    return written
