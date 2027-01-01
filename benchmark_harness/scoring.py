"""Scoring: the harness computes AUROC itself; the model never scores.

Rank-based (Mann-Whitney) AUROC with average ranks for ties — the same
statistic sklearn's roc_auc_score computes, in pure stdlib Python so the
benchmark has no dependency surprises on the mini.
"""

from __future__ import annotations

import csv
from pathlib import Path


def auroc(labels: list[int], scores: list[float]) -> float:
    if len(labels) != len(scores) or not labels:
        raise ValueError("labels and scores must be non-empty and equal length")
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC undefined for a single-class label set")
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0  # 1-based ranks i+1 .. j+1
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    rank_sum_pos = sum(r for r, y in zip(ranks, labels) if y == 1)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def read_predictions(path: Path) -> tuple[list[int], list[float]]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    labels = [int(float(r["label"])) for r in rows]
    scores = [float(r["score"]) for r in rows]
    return labels, scores


def auroc_from_predictions(path: Path) -> float:
    labels, scores = read_predictions(path)
    return auroc(labels, scores)


def read_truth(data_csv: Path) -> dict[str, int]:
    """Ground-truth labels by sample_id, read from a data CSV the
    HARNESS holds — never from anything the agent wrote."""
    with open(data_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {r["sample_id"]: int(float(r["label"])) for r in rows}


def auroc_against_truth(predictions_csv: Path,
                        data_csv: Path) -> tuple[float, float]:
    """AUROC of a predictions file's score column against the TRUE
    labels in the harness-held data CSV, joined by sample_id.

    Returns (auroc, label_agreement). The predictions file's own
    label column is NOT trusted as truth — it is only compared
    against truth to produce label_agreement, a transparency metric:
    a pipeline that writes its predicted class as 'label' (instead
    of echoing the true label, as the contract requires) is visible
    here instead of silently inflating its own score. (Live run
    2026-10-29: a pipeline wrote label=predict(X), score=
    predict_proba(X) fit on the same rows — the file-internal AUROC
    read 1.0 while measuring nothing but self-agreement.)

    Raises ValueError when the predictions' sample_id set does not
    match the truth set exactly: a pipeline that drops or invents
    rows is not scoreable."""
    truth = read_truth(data_csv)
    with open(predictions_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    pred_ids = [r["sample_id"] for r in rows]
    if set(pred_ids) != set(truth) or len(pred_ids) != len(truth):
        raise ValueError(
            "predictions sample_id set does not match the data set "
            f"({len(pred_ids)} predictions vs {len(truth)} samples)")
    scores = {r["sample_id"]: float(r["score"]) for r in rows}
    agree = sum(1 for r in rows
                if int(float(r["label"])) == truth[r["sample_id"]])
    labels = [truth[sid] for sid in pred_ids]
    return auroc(labels, [scores[sid] for sid in pred_ids]), \
        agree / len(rows)
