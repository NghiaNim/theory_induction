"""The black box m-hat: an out-of-fold ML prediction of the forecast revision ΔF that the search imitates (paper
§2.2, §A.4, Fig A2, Fig A10; stage 4 of docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md).

* Features (§A.4: fundamentals dated t or earlier, forecast information dated t-1 or earlier): every non-machine
  vocabulary column (consensus, disagreement and revision readings stop at F_{t-1}; realized EPS and errors resolve
  by F_t; market data stop the month before F_t), the `fr_*` fundamentals, the Table A1 lag windows of EPS and
  fundamentals (`win_*`, stage 2b), the Table A1 coverage columns (`cov_*`, stage 1b), `mcap` and `fqtr`. Never
  time-t forecast information (`F_t`, `numest_t`), the target (`dF`, `Y_next*`), the Ê and theory columns (Table A1
  has no Ê), keys, dates or folds.
* Rows: in-panel rows of folds 1-5 with a finite ΔF, the rows every R^2 is scored on. Each base model is fit out of
  fold over them (`yhat.fit_oof`, rotating over folds 1-5); other rows (the holdout fold 0 among them) are never
  read and stay NaN.
* Stack (§A.4): non-negative least squares without an intercept on the pooled out-of-fold predictions. Three
  boosting configurations stand in for the paper's 24 GBT/NN/sequence models (a replication choice).
* Report: K3 (m-hat on ΔF, §2.2), K4 (the five known theories combined against m-hat, Fig A2), S1 (sticky against
  m-hat with rotating CV inside folds 1-4, the search's R^2, Fig A10).
"""
from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from functools import partial

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.ensemble import HistGradientBoostingRegressor

from .fit import SEARCH_FOLDS
from .known import _r2, pooled_cv_r2
from .paper_theories import ALL_FIVE, KNOWN
from .targets import check
from .vocab import quarterly_vocabulary
from .yhat import fit_oof

MACHINE_ROLES = ("ml_estimate", "theory_revision")  # yhat_* and theory_* (Fig A8 Panel D)
EXTRA_FEATURES = ("mcap", "fqtr")
# Shared by every base model: up to 2,000 rounds, early stopping on a 10% validation split with patience 50.
MHAT_COMMON = {"loss": "squared_error", "max_iter": 2000, "early_stopping": True, "validation_fraction": 0.1,
               "n_iter_no_change": 50}
MHAT_MODELS: dict[str, dict] = {
    "hgb_fast": {"learning_rate": 0.1, "max_leaf_nodes": 255, "min_samples_leaf": 200},
    "hgb_deep": {"learning_rate": 0.05, "max_leaf_nodes": 127, "min_samples_leaf": 100, "l2_regularization": 1.0},
    "hgb_shallow": {"learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 50},
}
TARGET_IDS = ("K3_mhat", "K4_all_five_on_mhat", "S1_sticky_on_mhat")


def mhat_feature_columns(columns: Iterable[str]) -> list[str]:
    """m-hat's features among `columns`, in their order: non-machine vocabulary columns, `fr_*`, `win_*`, `cov_*`,
    `mcap`, `fqtr`."""
    roles = {c: col.role for c, col in quarterly_vocabulary().columns.items()}
    return [c for c in columns
            if (c in roles and roles[c] not in MACHINE_ROLES) or c in EXTRA_FEATURES
            or c.startswith(("fr_", "win_", "cov_"))]


def mhat_models(seed: int = 0) -> dict[str, Callable[[], HistGradientBoostingRegressor]]:
    """A zero-argument factory per `MHAT_MODELS` configuration, seeded with `seed`."""
    return {name: partial(HistGradientBoostingRegressor, **MHAT_COMMON, **cfg, random_state=seed)
            for name, cfg in MHAT_MODELS.items()}


def scored_rows(df: pd.DataFrame) -> np.ndarray:
    """In-panel rows of folds 1-5 with a finite ΔF (every row is in the panel if `in_panel` is absent)."""
    fold = pd.to_numeric(df["fold"], errors="coerce").to_numpy(dtype=float)
    dF = pd.to_numeric(df["dF"], errors="coerce").to_numpy(dtype=float)
    in_panel = df["in_panel"].to_numpy(dtype=bool) if "in_panel" in df else np.ones(len(df), bool)
    return in_panel & (fold >= 1) & (fold <= 5) & np.isfinite(dF)


def nnls_stack(P, y) -> np.ndarray:
    """Non-negative weights, no intercept, of the columns of `P` for `y` (scipy `nnls`)."""
    return nnls(np.asarray(P, dtype=float), np.asarray(y, dtype=float))[0]


def _stack_rows(P: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Scored rows where every base model has a prediction."""
    return rows & np.isfinite(P).all(axis=1)


def fit_mhat(df: pd.DataFrame, features: Sequence[str], models: dict[str, Callable[[], object]] | None = None,
             seed: int = 0, log: Callable[[str], None] | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """m-hat and each base model's out-of-fold predictions (columns in `models` order), aligned to `df.index`, NaN
    off the scored rows. `models` maps a name to a zero-argument factory (default `mhat_models(seed)`)."""
    models = mhat_models(seed) if models is None else models
    rows = scored_rows(df)
    X = df.loc[rows, list(features)]
    y = pd.to_numeric(df["dF"], errors="coerce").to_numpy(dtype=float)
    folds = pd.to_numeric(df["fold"], errors="coerce").to_numpy(dtype=float)
    P = np.full((len(df), len(models)), np.nan)
    for j, (name, make) in enumerate(models.items()):
        t0 = time.time()
        P[rows, j] = fit_oof(X, y[rows], folds[rows], make)
        if log:
            ok = rows & np.isfinite(P[:, j])
            log(f"m-hat base {name}: {ok.sum()} rows predicted, R^2 on ΔF {_r2(y[ok], P[ok, j]):.4f}, "
                f"{time.time() - t0:.0f}s")
    ok = _stack_rows(P, rows)
    mhat = np.full(len(df), np.nan)
    if ok.any():
        mhat[ok] = P[ok] @ nnls_stack(P[ok], y[ok])
    return pd.Series(mhat, index=df.index, name="mhat"), pd.DataFrame(P, index=df.index, columns=list(models))


def mhat_report(df: pd.DataFrame, mhat: pd.Series, base: pd.DataFrame) -> dict:
    """K3 (m-hat on ΔF, pooled folds 1-5), K4 (`ALL_FIVE` on m-hat, `known.pooled_cv_r2`), S1 (sticky on m-hat,
    rotating CV inside folds 1-4), each base model's pooled R^2 on ΔF, the stack weights, and `targets.check`
    verdicts. Scored rows only; an R^2 that can't be computed is NaN."""
    rows = scored_rows(df)
    y = pd.to_numeric(df["dF"], errors="coerce").to_numpy(dtype=float)
    m = np.where(rows, np.asarray(mhat, dtype=float), np.nan)
    folds = pd.to_numeric(df["fold"], errors="coerce").to_numpy(dtype=float)
    P = base.to_numpy(dtype=float)
    ok = _stack_rows(P, rows)
    weights = nnls_stack(P[ok], y[ok]) if ok.any() else np.full(P.shape[1], np.nan)

    def pooled(p: np.ndarray) -> float:
        s = rows & np.isfinite(p)
        return _r2(y[s], p[s])

    rep = {
        "K3_mhat": pooled(m),
        "K4_all_five_on_mhat": pooled_cv_r2(df, ALL_FIVE, m, folds),
        "S1_sticky_on_mhat": pooled_cv_r2(df, KNOWN["sticky"], m, folds, cv_folds=SEARCH_FOLDS),
        "base_models": {name: pooled(P[:, j]) for j, name in enumerate(base.columns)},
        "stack_weights": {name: float(w) for name, w in zip(base.columns, weights)},
        "rows": int(np.isfinite(m).sum()),
    }
    rep["checks"] = {tid: check(tid, rep[tid]) for tid in TARGET_IDS}
    return rep
