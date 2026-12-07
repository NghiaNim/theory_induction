"""The forecast-blind ML expectation Ê, out of fold, and the known theories' revision columns (stage 2 of
docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md; paper Fig A8, Table A3 "Estimated", §A.5, fn 40).

* Ê_hj (j = 1, 2, 3) predicts `Y_next{,2,3}` from announced EPS, market data, fundamentals, their Table A1 lag
  windows (`win_*`, stage 2b) and the fiscal quarter: nothing containing a consensus, forecast error, revision,
  dispersion or analyst count. Out of fold: the model for fold i trains on the other folds of 1-5; holdout (0) and
  non-panel (-1) rows are never used and stay NaN.
* `yhat_q_h<j>_b<N>qtr` at row t = Ê_hj of row t-N (the ticker's rows ordered by `stmt`), on row t's share basis.
* `theory_<name>_q_b<N>qtr`: FIRE, sticky, adaptive, diagnostic-only and constant-gain (gamma = 1) revisions at row
  t-N, on row t's basis. Ê_r[T] is row r's Ê for target period T, matched on `target_pends{,2,3}`.

Every function takes rows in any order and returns results aligned to the input index.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .panel import _winsorize_by_month
from .vocab import THEORY_NAMES, quarterly_vocabulary

LAGS = range(13)
HORIZONS = (1, 2, 3)
TARGETS = ("Y_next", "Y_next2", "Y_next3")
TARGET_PERIODS = ("target_pends", "target_pends2", "target_pends3")
FEATURE_ROLES = ("eps_level", "price", "return")
QUARTER_DAYS = 365.25 / 4
# Fits on fewer training rows run on one OpenMP thread. Speed only: the boosting's predictions were bitwise identical
# at 1, 2 and 6 threads (2026-12-05), and on a busy 6-core laptop 6 threads made a 4,000-row fit 11x slower.
SMALL_FIT = 20_000


# ---------------------------------------------------------------- Ê


def ehat_feature_columns(columns: Iterable[str]) -> list[str]:
    """Forecast-blind features among `columns`: announced EPS, returns, prices, `mcap`, `fqtr`, fundamentals and
    the lag windows of EPS and fundamentals (`win_*`)."""
    roles = {c: col.role for c, col in quarterly_vocabulary().columns.items()}
    return [c for c in columns
            if roles.get(c) in FEATURE_ROLES or c in ("mcap", "fqtr") or c.startswith(("fr_", "win_"))]


def fiscal_quarter(rows: pd.DataFrame, annual: pd.DataFrame | None = None) -> np.ndarray:
    """Fiscal quarter (1-4) of each row's `pends`, counted from the ticker's fiscal year-end month: the month of the
    latest annual `pends` in `annual` (columns `ticker`, `pends`) at or before it, else the next one, else December."""
    pends = pd.to_datetime(rows["pends"], errors="coerce").astype("datetime64[ns]")
    fye = np.full(len(rows), 12.0)
    if annual is not None and len(annual):
        a = pd.DataFrame({"ticker": annual["ticker"].astype(str),
                          "fye": pd.to_datetime(annual["pends"], errors="coerce").astype("datetime64[ns]")})
        a = a.dropna().drop_duplicates().sort_values("fye")
        r = pd.DataFrame({"ticker": rows["ticker"].astype(str).to_numpy(), "pends": pends.to_numpy(),
                          "i": np.arange(len(rows))}).dropna(subset=["pends"]).sort_values("pends")
        found = np.full(len(r), np.nan)
        for direction in ("forward", "backward"):  # backward last, so it wins where both exist
            m = pd.merge_asof(r, a, left_on="pends", right_on="fye", by="ticker", direction=direction)
            found = np.where(m["fye"].notna(), m["fye"].dt.month.to_numpy(dtype=float), found)
        fye[r["i"].to_numpy()] = np.where(np.isfinite(found), found, 12.0)
    month = pends.dt.month.to_numpy(dtype=float)
    return np.where(np.isfinite(month), (month - fye - 1) % 12 // 3 + 1, np.nan)


def default_model(seed: int = 0) -> HistGradientBoostingRegressor:
    """The spec's boosting model for Ê (a replication choice; the paper does not name one)."""
    return HistGradientBoostingRegressor(
        loss="squared_error", learning_rate=0.05, max_iter=1000, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=30, max_leaf_nodes=63, min_samples_leaf=100, l2_regularization=1.0, random_state=seed)


def _take(X, rows, cols=None):
    """Rows (a mask) and column positions of a DataFrame (kept a DataFrame) or an array."""
    if hasattr(X, "iloc"):
        return X.iloc[rows] if cols is None else X.iloc[rows, cols]
    X = np.asarray(X)
    return X[rows] if cols is None else X[rows][:, cols]


def _varying_columns(X) -> np.ndarray:
    """Positions of the columns with at least two distinct finite values (boosting can't bin the others)."""
    keep = []
    for j in range(X.shape[1]):
        a = np.asarray(X.iloc[:, j] if hasattr(X, "iloc") else X[:, j], dtype=float)
        a = a[np.isfinite(a)]
        if a.size and a.min() < a.max():
            keep.append(j)
    return np.array(keep, dtype=int)


def fit_oof(X, y, folds, make_model: Callable[[], object], n_folds: int = 5, min_train: int = 2) -> np.ndarray:
    """Out-of-fold predictions (fn 40): fold i's rows from a model fit on the other folds of 1..n_folds with a
    finite target, on the columns with at least two distinct finite values among those training rows. Rows outside
    1..n_folds, and folds with nothing to predict, fewer than `min_train` rows to train on (early stopping's
    validation split needs a row on each side) or no such column, stay NaN."""
    y = np.asarray(y, dtype=float)
    folds = np.asarray(folds)
    pred = np.full(len(y), np.nan)
    trainable = (folds >= 1) & (folds <= n_folds) & np.isfinite(y)
    for i in range(1, n_folds + 1):
        test, train = folds == i, trainable & (folds != i)
        if not test.any() or train.sum() < max(min_train, 1):
            continue
        X_train = _take(X, train)
        cols = _varying_columns(X_train)
        if not len(cols):
            continue
        if len(cols) < X_train.shape[1]:
            X_train = _take(X_train, slice(None), cols)
        model = make_model()
        with threadpool_limits(limits=1 if train.sum() < SMALL_FIT else None, user_api="openmp"):
            model.fit(X_train, y[train])
            pred[test] = model.predict(_take(X, test, cols))
    return pred


# ---------------------------------------------------------------- the row walk


class _Walk:
    """The ticker's rows ordered by `stmt`: sort, lag within ticker, and restore the input order."""

    def __init__(self, panel: pd.DataFrame):
        tk = pd.factorize(panel["ticker"])[0]
        stmt = pd.to_datetime(panel["stmt"]).astype("datetime64[ns]").to_numpy().view(np.int64)
        pends = pd.to_datetime(panel["pends"]).astype("datetime64[ns]").to_numpy().view(np.int64)
        self.order = np.lexsort((pends, stmt, tk))
        self.inv = np.empty_like(self.order)
        self.inv[self.order] = np.arange(len(self.order))
        self.tk = tk[self.order]

    def sort(self, values) -> np.ndarray:
        return np.asarray(values, dtype=float)[self.order]

    def unsort(self, values: np.ndarray) -> np.ndarray:
        return values[self.inv]

    def lag(self, v: np.ndarray, k: int) -> np.ndarray:
        """v of the row k rows earlier in the same ticker (NaN if none); v sorted."""
        if k == 0:
            return v
        out = np.full_like(v, np.nan)
        if k < len(v):
            same = self.tk[k:] == self.tk[:-k]
            out[k:][same] = v[:-k][same]
        return out


def _cfac(panel: pd.DataFrame) -> pd.Series:
    """The row's own share factor, in the input order. A missing or non-positive one is not a split: it takes the
    ticker's previous known factor in statement order (the `_Walk` order), else its next; a ticker with none gets 1."""
    f = pd.to_numeric(panel["cfacshr"], errors="coerce").astype(float).to_numpy()
    w = _Walk(panel)
    known = pd.Series(w.sort(np.where(np.isfinite(f) & (f > 0), f, np.nan)))
    carried = known.groupby(w.tk).ffill().groupby(w.tk).bfill().fillna(1.0).to_numpy()
    return pd.Series(w.unsort(carried), index=panel.index)


def _days(dates) -> np.ndarray:
    """Dates as float days since the epoch (exact for equality), NaN where missing."""
    d = pd.to_datetime(pd.Series(dates), errors="coerce").astype("datetime64[ns]")
    return np.where(d.notna(), d.to_numpy().view(np.int64) // 86_400_000_000_000, np.nan).astype(float)


def _aligned(yhat: pd.DataFrame, panel: pd.DataFrame) -> np.ndarray:
    y = yhat if yhat.index.equals(panel.index) else yhat.reindex(panel.index)
    return y[[f"yhat_h{j}" for j in HORIZONS]].to_numpy(dtype=float)


def _winsorize_within_month(a: np.ndarray, panel: pd.DataFrame, lower: float, upper: float) -> None:
    """In place: clip every column of `a` (rows in `panel`'s order) to its [lower, upper] linear quantiles over the
    `in_panel` rows (all rows without that column) of the calendar month of `stmt`, as the panel clips its value
    columns (`panel._winsorize_by_month`). Rows without a `stmt` are left as is."""
    stmt = pd.to_datetime(panel["stmt"], errors="coerce").astype("datetime64[ns]").to_numpy()
    month = stmt.astype("datetime64[M]").astype(np.int64)
    sample = ~np.isnat(stmt)
    if "in_panel" in panel:
        sample &= panel["in_panel"].to_numpy(dtype=bool, na_value=False)
    _winsorize_by_month(a, np.arange(a.shape[1]), month, sample, lower, upper)


def _lag_columns(w: _Walk, cf: np.ndarray, series: dict[str, np.ndarray], panel: pd.DataFrame, lags=LAGS,
                 winsor: tuple[float, float] | None = None) -> pd.DataFrame:
    """`<prefix>_b<N>qtr` = series at row t-N, converted to row t's basis; each series sorted and on its row's basis.
    float32; with `winsor`, then clipped within the statement month (`_winsorize_within_month`)."""
    lags = list(lags)
    names = [f"{prefix}_b{n}qtr" for prefix in series for n in lags]
    out = np.empty((len(panel), len(names)), dtype=np.float32, order="F")
    ratio = {n: cf / w.lag(cf, n) for n in lags}
    j = 0
    for v in series.values():
        for n in lags:
            out[:, j] = w.unsort(w.lag(v, n) * ratio[n])
            j += 1
    if winsor is not None:
        _winsorize_within_month(out, panel, *winsor)
    return pd.DataFrame(out, index=panel.index, columns=names, copy=False)


def yhat_columns(panel: pd.DataFrame, yhat: pd.DataFrame, winsor: tuple[float, float] | None = (0.01, 0.99),
                 lags=LAGS) -> pd.DataFrame:
    """`yhat_q_h<j>_b<N>qtr` = Ê_hj of row t-N x cfacshr(t)/cfacshr(t-N). `yhat` has `yhat_h1..3` per row.

    After the basis conversion each column is clipped to its `winsor` quantiles over the month's `in_panel` rows,
    within the statement month and for every row of it (the panel's value-column rule); `winsor=None` skips it."""
    w = _Walk(panel)
    E = w.sort(_aligned(yhat, panel))
    series = {f"yhat_q_h{j}": E[:, j - 1] for j in HORIZONS}
    return _lag_columns(w, w.sort(_cfac(panel)), series, panel, lags, winsor)


# ---------------------------------------------------------------- theory columns (Table A3, estimated)


def constant_gain_revision(panel: pd.DataFrame, winsor: tuple[float, float] | None = (0.01, 0.99)) -> pd.Series:
    """Constant-gain (gamma = 1) revision F_CG(r) - F_CG_prev(r) on row r's basis (Table A3, §A.5).

    Ya = `EPS_quarter_b0qtr` / cfacshr (adjusted EPS). (a_r, b_r) = expanding OLS of Ya(s) on Ya(s-1) over the pairs
    of consecutive rows in consecutive fiscal quarters with s <= r (>= 2 pairs, non-zero variance);
    F_CG(r) = a_r + b_r Ya(r), F_CG_prev(r) = a_{r-1}(1 + b_{r-1}) + b_{r-1}^2 Ya(r-1). Winsorized at the
    `winsor` quantiles of its fold 1-5 values.
    """
    w = _Walk(panel)
    cf = w.sort(_cfac(panel))
    ya = w.sort(pd.to_numeric(panel["EPS_quarter_b0qtr"], errors="coerce")) / cf
    x = w.lag(ya, 1)
    days = w.sort(_days(panel["pends"]))
    gap = (days - w.lag(days, 1)) / QUARTER_DAYS
    pair = np.isfinite(x) & np.isfinite(ya) & (np.rint(np.nan_to_num(gap, nan=0.0)) == 1)
    xs, ys = np.where(pair, x, 0.0), np.where(pair, ya, 0.0)
    s = pd.DataFrame({"n": pair.astype(float), "x": xs, "y": ys, "xx": xs * xs, "xy": xs * ys}).groupby(w.tk).cumsum()
    n, sx, sy, sxx, sxy = (s[c].to_numpy() for c in ("n", "x", "y", "xx", "xy"))
    den = n * sxx - sx * sx
    ok = (n >= 2) & (den > 1e-12 * n * sxx)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = np.where(ok, (n * sxy - sx * sy) / den, np.nan)
        a = np.where(ok, (sy - b * sx) / n, np.nan)
    b1 = w.lag(b, 1)
    rev = ((a + b * ya) - (w.lag(a, 1) * (1 + b1) + b1 ** 2 * w.lag(ya, 1))) * cf
    if winsor is not None and "fold" in panel:
        fold = w.sort(pd.to_numeric(panel["fold"], errors="coerce"))
        train = (fold >= 1) & (fold <= 5) & np.isfinite(rev)
        if train.any():
            lo, hi = np.quantile(rev[train], winsor)
            rev = np.clip(rev, lo, hi)
    return pd.Series(w.unsort(rev), index=panel.index, name="theory_constant_gain_q_b0qtr")


def theory_columns(panel: pd.DataFrame, yhat: pd.DataFrame, cg_winsor: tuple[float, float] | None = (0.01, 0.99),
                   winsor: tuple[float, float] | None = (0.01, 0.99), lags=LAGS) -> pd.DataFrame:
    """`theory_<name>_q_b<N>qtr` for the five known theories (Table A3, "Estimated"), float32.

    At row r, with T1 = `target_pends`(r) and Ê_{r-k}[T1] converted to r's basis:
    FIRE = Ê_r[T1] - Ê_{r-1}[T1]; sticky = Ê_r[T1] - `F_prev`; adaptive = `fe_q_b1qtr`;
    diagnostic = FIRE - (Ê_{r-1}[T1] - Ê_{r-2}[T1]); constant_gain = `constant_gain_revision` (pooled `cg_winsor`
    clip). After the basis conversion every column, constant-gain included, is clipped within the statement month as
    in `yhat_columns` (`winsor`; None skips it).
    """
    w = _Walk(panel)
    cf = w.sort(_cfac(panel))
    E = w.sort(_aligned(yhat, panel))
    T = np.column_stack([w.sort(_days(panel[c])) for c in TARGET_PERIODS])
    t1 = T[:, 0]

    def ehat_back(k: int) -> np.ndarray:
        """Ê_{r-k}[T1(r)] on row r's basis: the horizon of row r-k whose target period is T1(r)."""
        Ek, Tk = w.lag(E, k), w.lag(T, k)
        hit = [Tk[:, j] == t1 for j in range(len(HORIZONS))]  # NaN never matches
        return np.select(hit, [Ek[:, j] for j in range(len(HORIZONS))], np.nan) * cf / w.lag(cf, k)

    e0, e1, e2 = ehat_back(0), ehat_back(1), ehat_back(2)
    fire = e0 - e1
    rows = {
        "adaptive": w.sort(pd.to_numeric(panel["fe_q_b1qtr"], errors="coerce")),
        "fire": fire,
        "sticky": e0 - w.sort(pd.to_numeric(panel["F_prev"], errors="coerce")),
        "diagnostic": fire - (e1 - e2),
        "constant_gain": w.sort(constant_gain_revision(panel, winsor=cg_winsor)),
    }
    series = {f"theory_{name}_q": rows[name] for name in THEORY_NAMES}
    return _lag_columns(w, cf, series, panel, lags, winsor)


def ehat_frame(panel: pd.DataFrame, features: Sequence[str], make_model: Callable[[], object],
               log: Callable[[str], None] | None = None) -> pd.DataFrame:
    """Ê for the three horizons out of fold: columns `yhat_h1..3`, aligned to `panel`."""
    X = panel[list(features)]
    out = {}
    for j, target in zip(HORIZONS, TARGETS):
        out[f"yhat_h{j}"] = fit_oof(X, panel[target], panel["fold"], make_model)
        if log:
            log(f"Ê h{j}: {np.isfinite(out[f'yhat_h{j}']).sum()} rows predicted")
    return pd.DataFrame(out, index=panel.index)
