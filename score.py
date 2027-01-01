#!/usr/bin/env python3
"""Score a predictions CSV against a dataset CSV (truth-joined AUROC).

Usage:
    python3 score.py run16_predictions.csv data/GSE14346.csv

The predictions CSV must have columns: sample_id, score.
The dataset CSV must have columns: sample_id, label.
This is the same truth-join the harness used for every score in the report:
predictions are matched to ground truth by sample_id, never by row order.
"""
import sys

import pandas as pd
from sklearn.metrics import roc_auc_score


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    pred = pd.read_csv(sys.argv[1])
    truth = pd.read_csv(sys.argv[2], usecols=["sample_id", "label"])
    merged = pred.merge(truth, on="sample_id", suffixes=("_pred", "_true"))
    if len(merged) != len(truth):
        raise SystemExit(
            f"Only {len(merged)} of {len(truth)} samples matched by sample_id."
        )
    auroc = roc_auc_score(merged["label_true"], merged["score"])
    print(f"AUROC = {auroc:.4f}  (n = {len(merged)})")


if __name__ == "__main__":
    main()
