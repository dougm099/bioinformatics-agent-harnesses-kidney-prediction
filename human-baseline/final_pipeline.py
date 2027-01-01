#!/usr/bin/env python3
#Standardized rerun of the historical human baseline specification.

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SAMPLE_COL = "sample_id"
LABEL_COL = "label"
STATE_FILE = Path(__file__).with_name("human_baseline_gse15296.joblib")

# Frozen development accession IDs recorded for GSE15296.
DEV_SAMPLE_IDS = {f"GSM{i}" for i in range(382248, 382323)}


def build_pipeline() -> Pipeline:
    """Return the frozen human-baseline estimator exactly as specified."""
    return Pipeline(
        [
            ("feature_selection", SelectKBest(score_func=f_classif, k=100)),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=5000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def read_dataset(path: Path) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    df = pd.read_csv(path)
    missing = {SAMPLE_COL, LABEL_COL} - set(df.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {sorted(missing)}")

    if df[SAMPLE_COL].isna().any() or df[SAMPLE_COL].duplicated().any():
        raise ValueError("sample_id must be non-null and unique")

    y = pd.to_numeric(df[LABEL_COL], errors="raise").astype(int)
    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("label must contain only 0 and 1")

    X = df.drop(columns=[SAMPLE_COL, LABEL_COL])
    if X.shape[1] < 100:
        raise ValueError(f"Expected at least 100 expression features; got {X.shape[1]}")

    X = X.apply(pd.to_numeric, errors="raise")
    if X.isna().any().any():
        raise ValueError("Expression matrix contains missing values")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Expression matrix contains non-finite values")

    return X, y, df[SAMPLE_COL].astype(str)


def is_frozen_dev_set(sample_ids: pd.Series) -> bool:
    return len(sample_ids) == 75 and set(sample_ids) == DEV_SAMPLE_IDS


def save_predictions(path: Path, sample_ids: pd.Series, score: np.ndarray) -> None:
    score = np.asarray(score, dtype=float)
    if score.shape != (len(sample_ids),):
        raise ValueError("Score vector length does not match sample count")
    pred = (score >= 0.5).astype(int)
    out = pd.DataFrame(
        {
            SAMPLE_COL: sample_ids.to_numpy(),
            "score": score,
            LABEL_COL: pred,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)


def run_dev(X: pd.DataFrame, y: pd.Series, sample_ids: pd.Series, out_path: Path) -> None:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipeline = build_pipeline()

    # One score per development sample, generated only when that sample was
    # held out from training. This is directly truth-joinable by sample_id.
    oof_score = cross_val_predict(
        pipeline,
        X,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=None,
    )[:, 1]
    save_predictions(out_path, sample_ids, oof_score)

    # Freeze a final model on all development data for external inference.
    final_model = build_pipeline()
    final_model.fit(X, y)
    state = {
        "model": final_model,
        "feature_names": list(X.columns),
        "train_sample_ids": list(sample_ids),
        "train_label_counts": y.value_counts().sort_index().to_dict(),
        "specification": {
            "feature_selection": "SelectKBest(f_classif, k=100)",
            "scaler": "StandardScaler",
            "classifier": "LogisticRegression(max_iter=5000, class_weight='balanced', random_state=42)",
            "cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        },
    }
    joblib.dump(state, STATE_FILE)


def run_external(X: pd.DataFrame, sample_ids: pd.Series, out_path: Path) -> None:
    if not STATE_FILE.exists():
        raise RuntimeError(
            "Frozen GSE15296 model state is missing. Run this program on "
            "GSE15296 first; refusing to fit on a non-development dataset."
        )

    state = joblib.load(STATE_FILE)
    expected = state["feature_names"]
    missing = [c for c in expected if c not in X.columns]
    extra = [c for c in X.columns if c not in set(expected)]
    if missing or extra:
        raise ValueError(
            f"Feature mismatch relative to GSE15296 model: "
            f"missing={len(missing)}, extra={len(extra)}"
        )

    # Enforce exact development feature order. No fitting occurs here.
    X_aligned = X.loc[:, expected]
    score = state["model"].predict_proba(X_aligned)[:, 1]
    save_predictions(out_path, sample_ids, score)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    X, y, sample_ids = read_dataset(args.data)
    if is_frozen_dev_set(sample_ids):
        run_dev(X, y, sample_ids, args.out)
        print(f"mode=development rows={len(sample_ids)} output={args.out} - final_pipeline.py:157")
        print(f"model_state={STATE_FILE} - final_pipeline.py:158")
    else:
        run_external(X, sample_ids, args.out)
        print(f"mode=external rows={len(sample_ids)} output={args.out} - final_pipeline.py:161")
        print("fit_on_external=false - final_pipeline.py:162")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc} - final_pipeline.py:170", file=sys.stderr)
        raise
