"""Known-theory benchmarks (paper §2.2, Fig 1 and Fig 11; stage 2 of
docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md).

Each known theory (`paper_theories.KNOWN`) and all five together (`ALL_FIVE`) is a linear regression of ΔF with an
intercept on its terms, missing terms zero-filled (Table A4).
* `pooled_cv_r2` (Fig 1, targets K1/K2): rotating 5-fold over folds 1-5, R^2 of the pooled out-of-fold predictions.
* `fold5_r2` (Fig 11): fit on folds 1-4, R^2 on fold 5.
R^2 = 1 - SSE/SST around the scored sample's mean (as in `fit.r2`); NaN when it can't be computed (no rows scored
or no variance).
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .fit import SCORE_FOLD, SEARCH_FOLDS
from .paper_theories import ALL_FIVE, KNOWN

CV_FOLDS = (1, 2, 3, 4, 5)


def _design(df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    X = df[list(cols)].to_numpy(dtype=float)
    return np.column_stack([np.ones(len(df)), np.where(np.isfinite(X), X, 0.0)])


def _ols_predict(A: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    beta = np.linalg.lstsq(A[train], y[train], rcond=None)[0]
    return A[test] @ beta


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) == 0:
        return float("nan")
    sst = float(np.sum((y - y.mean()) ** 2))
    return float(1.0 - np.sum((y - p) ** 2) / sst) if sst > 0 else float("nan")


def pooled_cv_r2(df: pd.DataFrame, cols: Sequence[str], y, folds, cv_folds=CV_FOLDS) -> float:
    """R^2 of rotating-CV predictions pooled over the rows of `cv_folds` with a finite target."""
    y, folds = np.asarray(y, dtype=float), np.asarray(folds)
    A = _design(df, cols)
    ok = np.isfinite(y) & np.isin(folds, cv_folds)
    pred = np.full(len(y), np.nan)
    for i in cv_folds:
        train, test = ok & (folds != i), ok & (folds == i)
        if train.any() and test.any():
            pred[test] = _ols_predict(A, y, train, test)
    scored = ok & np.isfinite(pred)
    return _r2(y[scored], pred[scored])


def fold5_r2(df: pd.DataFrame, cols: Sequence[str], y, folds) -> float:
    """R^2 on fold 5 of the regression fit on folds 1-4."""
    y, folds = np.asarray(y, dtype=float), np.asarray(folds)
    ok = np.isfinite(y)
    train, test = ok & np.isin(folds, SEARCH_FOLDS), ok & (folds == SCORE_FOLD)
    if not train.any() or not test.any():
        return float("nan")
    return _r2(y[test], _ols_predict(_design(df, cols), y, train, test))


def known_theory_report(df: pd.DataFrame, y, folds) -> dict[str, dict[str, float]]:
    """{theory: {"pooled_cv": R^2, "fold5": R^2}} for each known theory and "all_five"."""
    specs = dict(KNOWN) | {"all_five": ALL_FIVE}
    return {name: {"pooled_cv": pooled_cv_r2(df, cols, y, folds), "fold5": fold5_r2(df, cols, y, folds)}
            for name, cols in specs.items()}
