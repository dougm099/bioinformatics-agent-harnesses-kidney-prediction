# Does Agent Architecture Change Pipeline Quality?

## Sequential vs. Parallel Agent Systems for Kidney Transplant Rejection Prediction

**Douglas Miranda**
**Advanced Bioinformatics — Course Project**
**December 6, 2026**

**Code:** https://github.com/dougm099/bioinformatics-agent-hatnesses-kidney-prediction

---

## Abstract

We compared three systems for building a machine-learning pipeline that predicts acute kidney transplant rejection from peripheral-blood gene expression: a human-designed baseline, a sequential single-agent system, and a parallel multi-agent system in the style of Agentomics [2]. Both automated systems used the same local model (Qwen3-Coder-30B) under one deterministic harness that steered the builds and scored every pipeline independently, joining predictions to ground truth on sample ID — the models proposed pipelines but never graded themselves. Development used GSE15296 (75 samples); all test scores are AUROC on the held-out GSE14346 cohort. Across 30 runs (five series, one harness change per series), the parallel system produced the best test AUROC, 0.9232, effectively matching the published reference of 0.925 (Wang et al. 2021) [1], and the best sequential run scored 0.9054. The human baseline scored 0.8549 within-test and 0.7432 on true transfer. The systems differed less in their score ceiling than in completion: sequential runs finished 12 of 15 times, parallel runs 4 of 15. The strongest harness intervention was also the simplest — placing canonical code text in the build contract eliminated a recurring transcription defect that feedback and mechanical repair had failed to fix.

## 1. Introduction

Acute rejection remains a central complication of kidney transplantation, and for decades its diagnosis has rested on histology: a biopsy graded under the Banff classification. Biopsy is invasive, subject to sampling error, and grading varies between observers. That motivated a search for molecular diagnostics, and gene-expression profiling became its main instrument — first in biopsy tissue, then, more valuably, in peripheral blood, where a blood draw could in principle replace the biopsy needle. The cohorts used here come from that literature, and so does the performance benchmark: Wang et al. (2021) [1] derived a three-gene blood signature and reported a validation AUROC of 0.925 on GSE14346.

Turning an expression signature into a predictor is an unforgiving machine-learning problem. A single sample carries 54,675 probe measurements; a cohort carries tens of patients. With features outnumbering patients by nearly three orders of magnitude, a pipeline lives or dies on feature selection, regularization, and honest validation — cross-validation that keeps feature selection inside the fold, and a held-out cohort never touched during development. Building such a pipeline demands transplant biology, statistics, and software engineering at once, and in practice it is slow, manual, iterative work.

Large language models have recently been pointed at exactly that bottleneck. Agentic systems plan an analysis, write and execute code, read the results, and iterate, with the human supplying the task rather than the steps. In biomedicine, Agentomics [2] (Martinek et al. 2026) builds machine-learning pipelines autonomously across protein engineering, drug discovery, and regulatory genomics, and reports stronger results than the earlier agent frameworks it benchmarks against, including AIDE [6], MLAgentBench [7], STELLA [8], and Biomni [9]. What these systems report, however, is end performance. The harness around the model — validation gates, agent organization, structured handoffs, repair mechanisms — is not ablated, and run-to-run reliability is rarely reported at all. We therefore do not know which parts of an agent system earn its scores, or how often it fails before scoring.

This study holds the model constant and varies the system around it, to answer one question explicitly: **with the model, the data, and the compute budget held constant, does agent architecture — one agent working sequentially versus several agents working in parallel — change the quality of the machine-learning pipeline the system builds?** Three builders address the same task — predict acute rejection in GSE14346, developing only on GSE15296 [3]: a human-designed baseline; a sequential single-agent system; and a parallel multi-agent system in the style of Agentomics. Both agent systems use the same local model (Qwen3-Coder-30B) under one deterministic harness that equalizes compute budgets, isolates the test set, and scores every pipeline independently, joining predictions to ground truth by sample ID. Quality is measured two ways: the best held-out AUROC a system reaches, and how often it completes a valid pipeline at all. The answers differ: the architectures reach similar ceilings, but not with similar reliability.

## 2. Methods

**2.1 Data.** Development used GSE15296 [3]: 75 peripheral-blood samples from kidney transplant recipients, each measured on 54,675 Affymetrix HG-U133 Plus 2.0 probe sets, labeled acute rejection (51) or well-functioning graft with normal histology (24); the cohort was published by Li et al. (2012) [4]. The test cohort was GSE14346 [3], an independent 75-sample cohort on the same array (38 rejection, 37 stable), published by Kurian et al. (2014) [5]. The two cohorts use different words for the negative class; label equivalence was confirmed by the investigator before scoring — GSE15296's "well-functioning, normal histology" ≡ GSE14346's "STA = rejection absent." GSE14346 was held by the harness outside every agent-readable path for the entire study; no agent system ever read it.

**2.2 Systems compared.** (a) *Human baseline* — a hand-designed pipeline: SelectKBest (ANOVA F, k = 100) → StandardScaler → LogisticRegression (class_weight = "balanced"), evaluated by 5-fold stratified cross-validation (random state 42). (b) *Sequential* — a single agent working through fixed stages in one continuous thread: exploratory analysis → preprocessing and feature engineering → model design and training → development evaluation with a bounded iterate-and-fix loop → final pipeline submission. (c) *Parallel* — five specialist agents (Manager, Bioinformatics, Data/Statistics, ML Engineer, Critic), modeled on Agentomics [2], working in barrier-synchronized rounds, each with an independent context, exchanging structured artifacts, with Critic review between rounds. "Parallel" denotes parallel *organization*, not parallel inference: all model calls were serialized through the harness's single-model lock. Agent role definitions were frozen before the study runs and never edited mid-study.

**2.3 Model and environment.** Both agent systems used the same local model, Qwen3-Coder-30B-A3B-Instruct (4-bit), served by MLX on a Mac mini (Apple M6, 32 GB). Agent-written pipelines ran in a fixed Python environment (pandas, scikit-learn). No external API was used at any point.

**2.4 The harness.** One deterministic harness drove both agent systems. It owned: *data gatekeeping* (agents could read only the development data and their own run directory); *a path-jailed tool sandbox* for code execution; *equal budgets* for both architectures — 150 model calls, 800,000 tokens, 3,600 s wall clock, 900 s per execution, 20 tool iterations per turn; *a pipeline contract* — every submission is a program taking `--data <csv> --out <csv>` and writing one `sample_id, score, label` row per sample; and *scoring* — the harness computed every AUROC itself, joining predictions to ground truth by sample_id. The model proposed pipelines; it never graded itself. A run counted as **completed** when it produced a contract-conformant pipeline whose development evaluation succeeded; all other runs are reported as incomplete or escalated, never discarded.

**2.5 Study protocol.** Thirty runs: five series of three runs per architecture. Each series changed exactly one element of the apparatus, so differences between series are attributable: Series 1, baseline apparatus; Series 2, an import pre-check added; Series 3, mechanical repair of import errors; Series 4, canonical import text placed in the build contract; Series 5, a confirmatory series whose predictions were pre-registered before it ran.

**2.6 Metrics.** The primary metric is AUROC on the held-out cohort. For the agent systems and the baseline's pooled estimate, AUROC was computed on pooled out-of-fold predictions, truth-joined by sample_id; the baseline's per-fold mean AUROC is also reported, labeled, and the two estimators are never mixed. Completion rate is reported alongside scores as a co-primary outcome, because differential failure between arms could itself bias a score comparison.

## 3. Results

### 3.1 Completion is a result, not a filter

Sequential runs completed 12 of 15; parallel runs 4 of 15; 16 of 30 total. Incomplete and escalated runs are data, not discards: differential harness failure between arms could itself bias an AUROC comparison, so per-arm completion and escalation rates are reported alongside scores (Tables 1–2).

### 3.2 Test AUROC

Parallel completions: 0.9232, 0.9004, 0.8983, 0.8691. Sequential completions: best 0.9054; the weak-design runs sat near chance (0.4659–0.5060). Against the Wang et al. [1] reference of 0.925, the best parallel run (Series 5) scored 0.9232 and the best sequential run (Series 1) 0.9054. Every pipeline with dev AUROC ≥ 0.95, in either arm, converged independently on the same design: StandardScaler → SelectKBest(f_classif, k≈1000) → LogisticRegression, with index-aligned out-of-fold probabilities. Dev ranking tracked test ranking throughout; good runs dropped 0.07–0.11 from dev to test (Figure 1).

### 3.3 Human baseline

Spec: SelectKBest(f_classif, k=100) → StandardScaler → LogisticRegression (class_weight="balanced"), 5-fold stratified CV. Dev AUROC 0.9551 pooled OOF (0.952 ± 0.068 per-fold mean). Within-test OOF on GSE14346: **0.8549** — mid-pack among the 16 completions. True transfer (fit on dev, predict test, no refit): **0.7432**, sensitivity 0.50 / specificity 0.92 at a 0.5 threshold (Table 3).

### 3.4 Failure taxonomy

Headline classes: the recurring f_classif transcription defect (mutated across 12 Series 1 parallel final-build attempts despite corrective feedback); silent no-output builds; label self-agreement (a nominal 1.0 that was the pipeline grading itself — excluded); and design errors treated as study data (misaligned OOF assembly, RandomForest substitution).

### 3.5 Series 5 pre-registered scorecard

P1 HIT (zero flags/repairs in all 6 runs). P2 MISS (parallel 1/3, not 3/3). P3 UNTESTABLE. P4 MISS (sequential dev spread 0.0078, not ≥ 0.20).

### Table 1 — Completed runs: dev and held-out test AUROC (16 of 30)

| Series | Run | Arm | Dev AUROC | Test AUROC (GSE14346) |
|---|---|---|---|---|
| S1 | bb20b0 | sequential | 0.9518 | 0.8428 |
| S1 | 810c68 | sequential | 0.9747 | **0.9054** (best sequential) |
| S1 | 1c33c2 | sequential | 0.6029 | 0.4915 |
| S2 | bc3489 | sequential | 0.5866 | 0.4659 |
| S2 | f2804d | sequential | 0.5903 | 0.5060 |
| S2 | d9f67f | parallel | 0.9608 | 0.8691 |
| S3 | 63178c | sequential | 0.9726 | 0.8681 * |
| S3 | f3037b | sequential | 0.9146 | 0.8535 |
| S3 | b0f43f | sequential | 0.9502 | 0.8542 |
| S4 | 5b7679 | sequential | 0.9518 | 0.8428 |
| S4 | dbbdc4 | sequential | 0.9518 | 0.8428 |
| S4 | 841b2e | parallel | 0.9796 | 0.8983 |
| S4 | 2a95af | parallel | 0.9747 | 0.9004 |
| S5 | 99c8e0 | sequential | 0.9518 | 0.8428 |
| S5 | a69d9d | sequential | 0.9440 | 0.8343 |
| S5 | ae3c31 | parallel | 0.9722 | **0.9232** (best overall) |

\* 63178c carries the §5 disclosure (label agreement 0.52 on test) — retained with its disclosure, not presented clean. Published reference (Wang et al. [1]): test 0.925. The other 14 runs are incomplete and appear in Table 2, not here.

### Table 2 — Completion rates by series and arm

| Series | Sequential | Parallel |
|---|---|---|
| S1 | 3/3 | 0/3 |
| S2 | 2/3 | 1/3 |
| S3 | 3/3 | 0/3 |
| S4 | 2/3 | 2/3 |
| S5 | 2/3 | 1/3 |
| **Total** | **12/15** | **4/15** |

### Table 3 — Human baseline, two estimands (never mix them)

| Quantity | Estimand | AUROC | Accuracy |
|---|---|---|---|
| Baseline, dev (GSE15296) | Pooled OOF, truth-joined (arms' estimator); per-fold mean 0.952 ± 0.068 | 0.9551 | 0.8800 |
| Baseline, within-test OOF | Spec cross-validated inside GSE14346 — same estimand as every automated test score | 0.8549 | 0.7733 |
| Baseline, transfer | Fit on all 75 dev samples, predict GSE14346, no refit — true external validation, the only one of its kind in the study | 0.7432 | 0.7067 |

### Figures

**Figure 1.** Dev vs test AUROC scatter, 16 completions + baseline, Wang et al. [1] 0.925 reference line.

![Figure 1 — Dev vs test AUROC scatter](writeup-figure-dev-vs-test-scatter-2026-11-20.png)

**Figure 2.** Harness diagram.

![Figure 2 — Harness diagram](figure2-harness-diagram-2026-11-27.png)

*Figure 2 caption:* "One deterministic harness, two orchestration modes. The harness owns data gatekeeping (agents never see the GSE14346 test set), the tool sandbox, equal compute budgets, execution, and AUROC scoring; the agent architecture is the only variable. 'Parallel' denotes organization — independent contexts, specialist artifacts, barrier-synchronized rounds with Critic review — not parallel inference: model calls serialize through the harness's single-model lock on the 32 GB host, and fairness is protected by equalized total compute rather than elapsed concurrency."

## 4. Discussion

The headline result is a split. Architecture did not move the score ceiling: the best parallel run (0.9232) and the best sequential run (0.9054) both sit at the published reference (0.925) [1], and every high-dev pipeline in either arm converged independently on the same design — StandardScaler, SelectKBest (f_classif, k≈1000), logistic regression, index-aligned out-of-fold probabilities. What architecture moved was completion: 12 of 15 sequential runs produced a score, against 4 of 15 parallel runs, and the parallel arm's coordination cost (2–4× the tokens per run) terminated two of its runs before a deliverable existed. At this sample size the systems differ in how often they survive, not in how well they can score.

The ablation gradient is the study's clearest causal finding. For the recurring f_classif transcription defect, interventions ordered strictly by strength: corrective feedback converted 1 of 10 flagged attempts; mechanical import repair was defeated whenever the false token also appeared in body code; canonical text placed in the contract at generation time eliminated the class entirely — zero flags and zero repairs across the final 12 runs, including a pre-registered confirmatory prediction. Steering at generation time beat correcting after the fact.

Finally, the baseline's two scores carry a methodological warning. Its within-test AUROC (0.8549) and its transfer AUROC (0.7432) measure different things, and the 0.11 gap is invisible in every within-test score in the study, the automated arms included — the baseline is simply the only system measured both ways. Reporting both estimands, labeled, is what keeps the three-system comparison honest. The pattern across all three findings is the same: models by themselves are unreliable and can lie; they need to be steered and checked.

## 5. Threats to validity and limitations

- **Small n.** 3 runs per arm per series; 15 per arm overall. All rate comparisons are descriptive; no inferential claims are made. Apparent arm parity at the ceiling is an observation at n = 4 vs 12 completions, not an equivalence test.
- **Single dataset pair, single task type, single model.** The f_classif defect class and its remedies are demonstrated for this model on this task; generalization to other models is plausible (the mechanism — generation-time canonical text — is model-agnostic) but untested here.
- **Arm asymmetry (disclosed).** The sequential arm has a free-form iterate stage after its driven build; the parallel arm has no post-build second chance. Completion rates are therefore not a pure architecture contrast.
- **Budget confound.** Identical budgets are not identical effective budgets: the parallel arm spends most of its budget on coordination before building. "Same caps" is the controlled condition; "same build resources" would be a different experiment.
- **Series are sequential in time** with apparatus changes motivated by prior failures — the correct design for an ablation-by-repair study, but series effects and apparatus effects are confounded by construction. Series 5's frozen confirmatory rerun with pre-registered predictions is the control for this.
- **Estimand caveat (study-wide).** Every automated-arm "test" AUROC, and the baseline's within-test number, is a within-test cross-validation estimate: the pipeline adapts (including feature selection) to the test distribution through its folds. The single true transfer measurement in the study is the baseline's 0.7432. Cross-arm comparisons are unaffected (all arms share the estimand); absolute interpretation against externally validated literature values [1] should note the difference.
- **Label-agreement anomaly.** One completion (63178c) carries a disclosed contract violation; it is retained with its disclosure rather than excluded, and removing it changes no finding (sequential best and all rates move by ≤ 1 run).
- **Baseline disclosure gap:** the baseline side never supplied its original notebook, iteration history, or failure record.

## 6. Conclusion

With the model held constant, a sequential agent, a parallel multi-agent team, and a human designer all reached comparable peak performance on kidney transplant rejection prediction — but they differed sharply in completion rate, and the harness interventions around the model, not the architecture, were what moved reliability. Canonical contract text outperformed feedback and repair; truth-joined scoring caught failures no arm could see in itself. For agent-built biomedical pipelines, the practical implication is to invest in the steering and checking layer first.

## Acknowledgements

AI coding assistants (OpenAI Codex and Anthropic Muse) were used to help implement the benchmark harness and analysis tooling, working from the author's design specifications. The author designed the study, made all methodological decisions, reviewed and executed all code, and takes full responsibility for the analysis and its results.

## References

1. Wang Y, Zhang D, Hu X (2021). A Three-Gene Peripheral Blood Potential Diagnosis Signature for Acute Rejection in Renal Transplantation. *Frontiers in Molecular Biosciences* 8:661661. doi: 10.3389/fmolb.2021.661661
2. Martinek V, Gariboldi A, Tzimotoudis D, Galea M, Zacharopoulou E, Alberdi Escudero A, Blake E, Čechák D, Cassar L, Balestrucci A, Alexiou P (2026). Agentomics: an agentic system that autonomously develops novel state-of-the-art solutions for biomedical machine learning tasks. *Bioinformatics* 42 (Supplement_1): btag250. (Preprint: arXiv:2506.05542.)
3. GEO accessions: GSE15296 (development, 75 samples); GSE14346 (held-out test).
4. Li L, Khatri P, Sigdel TK, et al. (2012). A Peripheral Blood Diagnostic Test for Acute Rejection in Renal Transplantation. *American Journal of Transplantation* 12(10): 2710–2718. doi: 10.1111/j.1600-6143.2012.04253.x — GSE15296 provenance, as cited by Wang et al. (2021).
5. Kurian SM, Williams AN, Gelbart T, et al. (2014). Molecular Classifiers for Acute Kidney Transplant Rejection in Peripheral Blood by Whole Genome Gene Expression Profiling. *American Journal of Transplantation* 14(5): 1164–1172. doi: 10.1111/ajt.12671 — GSE14346 provenance, as cited by Wang et al. (2021).
6. Jiang Z, Schmidt D, Srikanth D, Xu D, Kaplan I, Jacenko D, Wu Y (2025). AIDE: AI-Driven Exploration in the Space of Code. arXiv:2502.13138.
7. Huang Q, Vora J, Liang P, Leskovec J (2024). MLAgentBench: Evaluating Language Agents on Machine Learning Experimentation. *Proceedings of the 41st International Conference on Machine Learning*, PMLR 235: 20271-20309.
8. Jin R, Zhang Z, Wang M, Cong L (2025). STELLA: Self-Evolving LLM Agent for Biomedical Research. arXiv:2507.02004.
9. Huang K, Zhang S, Wang H, et al. (2025). Biomni: A General-Purpose Biomedical AI Agent. *bioRxiv*. doi: 10.1101/2025.05.30.656746.
