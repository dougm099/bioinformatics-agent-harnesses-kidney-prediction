# Results summary

Study: 30 runs (15 sequential, 15 parallel), same local model
(Qwen3-Coder-30B-A3B-Instruct, 4-bit, MLX on Mac mini), equal compute
budgets enforced by the harness. Development data: GSE15296 (75 samples,
54,675 probe sets). Held-out test: GSE14346 (75 samples), never readable
by any agent system during the study. All scores are AUROC computed by
the harness, joining predictions to ground truth on sample ID.

## Headline numbers

| System | Completions | Best test AUROC | Mean test AUROC (completions) |
|---|---|---|---|
| Parallel multi-agent | 4 / 15 | **0.9232** | 0.8978 ± 0.0222 |
| Sequential single-agent | 12 / 15 | 0.9054 | 0.7625 ± 0.1669 |
| Human-designed baseline | — | 0.7432 (true transfer) | 0.8549 within-test |

- Published reference (Wang et al. 2021, three-gene signature): 0.925.
- Parallel completions: 0.9232, 0.9004, 0.8983, 0.8691.
- Sequential mean excluding three design-error runs (Series 1):
  test 0.8541 ± 0.0216 (n = 9).
- Human baseline: SelectKBest(f_classif, k=100) → StandardScaler →
  balanced logistic regression; pooled out-of-fold dev AUROC 0.9551,
  true transfer to GSE14346 0.7432, within-test 0.8549. Transfer and
  within-test numbers measure different things and are never mixed.

## Reading

The architectures reach similar ceilings; they do not complete with
similar reliability. The strongest harness intervention was placing
canonical code text in the build contract, which eliminated a recurring
transcription defect (corrupted `f_classif` references) that feedback
and mechanical repair had failed to fix. Full methods, failure classes,
and threats to validity are in [`../paper/paper.pdf`](../paper/paper.pdf).

## Data note

GEO datasets GSE15296 and GSE14346 are not redistributed here; download
them from NCBI GEO. The harness's synthetic demo data
(`examples/make_synth_data.py`) exercises the full loop with no model
and no real data.
