"""Fitting and R^2 protocols (paper Appendix A.3 and section 5.1).

A prediction is ``intercept + sum_j coef_j * f_j(x; inner constants)``. Outer coefficients (intercept, coefs) have a
closed form (OLS); inner constants (thresholds, windows, decay rates, ...) are found numerically by variable
projection: for given inner constants the outer coefficients are profiled out by OLS and the SSE is minimized.

* Search R^2 (A.3): inner constants fit once on folds 1-4; outer coefficients by rotating CV within folds 1-4.
* Evaluation R^2 (5.1): everything fit on folds 1-4, R^2 on fold 5.

Non-finite predictions are zero-filled; rows with a non-finite target are dropped. R^2 = 1 - SSE/SST around the
mean of the scored sample.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.optimize import minimize

from .expr import Call, Expr, Fam, Memo, Node, Param, _walk, make_expr
from .expr import evaluate as _evaluate
from .frame import Frame

Mode = Literal["search", "final"]
DECAY_BOUND = 1.0
SEARCH_WINDOWS = (2, 3, 4, 6, 8, 12)


@dataclass
class FitResult:
    params: dict[str, float]
    intercept: float
    coefs: np.ndarray
    r2: float
    extras: dict = field(default_factory=dict)


def r2(y, yhat) -> float:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    m = np.isfinite(y)
    if not m.any():
        return 0.0
    y, p = y[m], np.where(np.isfinite(yhat[m]), yhat[m], 0.0)
    sst = float(np.sum((y - y.mean()) ** 2))
    if sst <= 0:
        return 0.0
    return float(1.0 - np.sum((y - p) ** 2) / sst)


# ---------------------------------------------------------------- params


@dataclass(frozen=True)
class ParamInfo:
    name: str
    kind: str  # window | decay | threshold | softness | deadwidth | linear
    ref: Node | None = None
    m: int = 0


def param_info(expr: Expr, vocab) -> dict[str, ParamInfo]:
    info: dict[str, ParamInfo] = {}
    for nd in _walk(expr.root):
        if not isinstance(nd, Call):
            continue
        a = nd.args
        if nd.fn.startswith("agg_") and isinstance(a[1], Param) and a[1].name not in info:
            assert isinstance(a[0], Fam)
            if nd.fn == "agg_decay":
                info[a[1].name] = ParamInfo(a[1].name, "decay")
            else:
                info[a[1].name] = ParamInfo(a[1].name, "window", m=len(vocab.families[a[0].name].members))
        elif nd.fn == "gate" and isinstance(a[1], Param) and a[1].name not in info:
            info[a[1].name] = ParamInfo(a[1].name, "threshold", ref=a[0])
        elif nd.fn == "sgate":
            if isinstance(a[1], Param) and a[1].name not in info:
                info[a[1].name] = ParamInfo(a[1].name, "threshold", ref=a[0])
            if isinstance(a[2], Param) and a[2].name not in info:
                info[a[2].name] = ParamInfo(a[2].name, "softness", ref=a[0])
        elif nd.fn == "dead" and isinstance(a[1], Param) and a[1].name not in info:
            info[a[1].name] = ParamInfo(a[1].name, "deadwidth", ref=a[0])
    for p in expr.params:
        info.setdefault(p, ParamInfo(p, "linear"))
    return {p: info[p] for p in expr.params}


INIT = {"window": 3.0, "decay": 0.25, "linear": 1.0}


def threshold_grid(x: np.ndarray, n: int = 9) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.array([0.0])
    return np.unique(np.quantile(x, np.linspace(0.05, 0.95, n)))


def _grid(info: ParamInfo, ref_vals: np.ndarray | None, mode: Mode) -> np.ndarray:
    if info.kind == "window":
        ks = range(2, info.m + 1) if mode == "final" else [k for k in SEARCH_WINDOWS if k <= info.m] + [info.m]
        return np.unique(np.array(list(ks), dtype=float))
    if info.kind == "decay":
        return np.array([0.0, 0.25, 0.5, 0.75] + ([-0.25, 0.1, 0.4, 0.9] if mode == "final" else []))
    if info.kind == "threshold":
        return threshold_grid(ref_vals, 49 if mode == "final" else 9)
    if info.kind == "softness":
        sd = float(np.nanstd(ref_vals)) if ref_vals is not None and np.isfinite(ref_vals).any() else 1.0
        return np.array([0.05, 0.2, 0.5]) * (sd if sd > 0 else 1.0)
    if info.kind == "deadwidth":
        v = np.abs(ref_vals[np.isfinite(ref_vals)]) if ref_vals is not None else np.array([])
        return np.unique(np.quantile(v, [0.1, 0.25, 0.5, 0.75])) if v.size else np.array([0.0])
    return np.array([1.0, 0.5, 0.0, -0.5, 2.0])


# ------------------------------------------------------- design and OLS


def _expr_params(exprs: Sequence[Expr]) -> list[dict[str, str]]:
    """Map each expr's local param name to its key in the joint parameter dict."""
    if len(exprs) == 1:
        return [{p: p for p in exprs[0].params}]
    return [{p: f"e{i}:{p}" for p in e.params} for i, e in enumerate(exprs)]


def _local(params: dict[str, float], keymap: dict[str, str]) -> dict[str, float]:
    return {p: params[k] for p, k in keymap.items()}


HUGE = 1e100  # predictions beyond this are treated as non-finite (zero-filled)


def _column(expr: Expr, frame: Frame, local: dict[str, float], memo: Memo | None = None) -> np.ndarray:
    v = _evaluate(expr, frame, local, memo)
    return np.where(np.isfinite(v) & (np.abs(v) < HUGE), v, 0.0)


def design(exprs: Sequence[Expr], frame: Frame, params: dict[str, float],
           memos: Sequence[Memo] | None = None) -> np.ndarray:
    if not exprs:
        return np.zeros((frame.n, 0))
    maps = _expr_params(exprs)
    memos = memos or [None] * len(exprs)
    return np.column_stack([_column(e, frame, _local(params, mp), m) for e, mp, m in zip(exprs, maps, memos)])


def _controls(controls: np.ndarray | None, rows: np.ndarray) -> np.ndarray:
    """Fixed control regressors (e.g. earlier rounds' theories) on `rows`, zero-filled."""
    if controls is None:
        return np.zeros((len(rows), 0))
    C = np.asarray(controls, dtype=float).reshape(len(controls), -1)[rows]
    return np.where(np.isfinite(C), C, 0.0)


def _ols(X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    coefs = np.zeros(X.shape[1])
    keep = np.flatnonzero(X.std(axis=0) > 1e-12) if len(y) else np.array([], dtype=int)
    if keep.size == 0:
        return float(y.mean()) if len(y) else 0.0, coefs
    Z = np.column_stack([np.ones(len(y)), X[:, keep]])
    beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
    coefs[keep] = beta[1:]
    return float(beta[0]), coefs


def _sse(X: np.ndarray, y: np.ndarray) -> float:
    ic, co = _ols(X, y)
    resid = y - ic - X @ co
    return float(resid @ resid)


# ------------------------------------------------------------- fitting


def fit_inner(exprs: Sequence[Expr], frame: Frame, y: np.ndarray, rows: np.ndarray, *,
              mode: Mode = "search", seed: int = 0, init: dict[str, float] | None = None,
              controls: np.ndarray | None = None) -> FitResult:
    """Fit inner constants (and outer coefficients) of `exprs` jointly on `rows`; in-sample R^2.

    `controls` (n x q, aligned with `frame`) enter the regression with free coefficients but no inner constants,
    so the SSE being minimized is that of the joint model: ranking by it ranks by marginal R^2 over the controls.
    """
    rows = np.asarray(rows)
    rows = rows[np.isfinite(y[rows])]
    sub = frame.take(rows)
    ys = np.asarray(y[rows], dtype=float)
    C = _controls(controls, rows)

    def sse(Xe: np.ndarray) -> float:
        return _sse(np.hstack([Xe, C]), ys)

    maps = _expr_params(exprs)
    infos: dict[str, ParamInfo] = {}
    owner: dict[str, int] = {}
    for i, (e, mp) in enumerate(zip(exprs, maps)):
        for p, inf in param_info(e, frame.vocab).items():
            infos[mp[p]] = inf
            owner[mp[p]] = i
    cur = {k: INIT.get(inf.kind, 0.0) for k, inf in infos.items()}
    if init:
        cur.update({k: v for k, v in init.items() if k in cur})
    memos = [Memo(sub) for _ in exprs]
    X = design(exprs, sub, cur, memos)
    best = sse(X)

    def ref_values(key: str) -> np.ndarray | None:
        inf = infos[key]
        if inf.ref is None:
            return None
        i = owner[key]
        v = _evaluate(make_expr(inf.ref), sub, _local(cur, maps[i]))
        return np.where(np.isfinite(v) & (np.abs(v) < HUGE), v, np.nan)

    def with_param(key: str, val: float) -> np.ndarray:
        i = owner[key]
        trial = dict(cur)
        trial[key] = val
        Xt = X.copy()
        Xt[:, i] = _column(exprs[i], sub, _local(trial, maps[i]), memos[i])
        return Xt

    keys = list(infos)
    for sweep in range(2):
        for key in keys:
            grid = _grid(infos[key], ref_values(key), mode)
            if sweep == 1 and infos[key].kind in ("decay", "linear", "softness"):
                c0 = cur[key]
                grid = np.unique(np.r_[grid, c0 * np.array([0.7, 0.85, 1.15, 1.3]), c0 + np.array([-0.05, 0.05])])
            for val in grid:
                Xt = with_param(key, float(val))
                s = sse(Xt)
                if s < best - 1e-15:
                    best, X = s, Xt
                    cur[key] = float(val)

    cont = [k for k in keys if infos[k].kind != "window"]
    if cont:
        def obj(v: np.ndarray) -> float:
            trial = dict(cur)
            trial.update(zip(cont, v))
            for k in cont:
                if infos[k].kind == "decay":
                    trial[k] = float(np.clip(trial[k], -DECAY_BOUND, DECAY_BOUND))
            return sse(design(exprs, sub, trial, memos))

        rng = np.random.default_rng(seed)
        starts = [np.array([cur[k] for k in cont])]
        if mode == "final":
            starts += [starts[0] * (1 + 0.2 * rng.normal(size=len(cont))) for _ in range(2)]
        maxiter = (200 if mode == "final" else 8) * len(cont)
        for x0 in starts:
            res = minimize(obj, x0, method="Nelder-Mead",
                           options={"maxiter": maxiter, "xatol": 1e-5, "fatol": 1e-14})
            if res.fun < best - 1e-15:
                best = float(res.fun)
                cur.update(zip(cont, (float(v) for v in res.x)))
        for k in cont:
            if infos[k].kind == "decay":
                cur[k] = float(np.clip(cur[k], -DECAY_BOUND, DECAY_BOUND))
        X = design(exprs, sub, cur, memos)
    for k in keys:
        if infos[k].kind == "window":
            cur[k] = float(round(cur[k]))
    XC = np.hstack([X, C])
    ic, co = _ols(XC, ys)
    return FitResult(cur, ic, co[: X.shape[1]], r2(ys, ic + XC @ co), extras={"control_coefs": co[X.shape[1]:]})


def predict(exprs: Sequence[Expr], frame: Frame, res: FitResult) -> np.ndarray:
    return res.intercept + design(exprs, frame, res.params) @ res.coefs


def cv_r2(exprs: Sequence[Expr], frame: Frame, y: np.ndarray, folds: np.ndarray, params: dict[str, float],
          fit_folds: Sequence[int] = (1, 2, 3, 4), controls: np.ndarray | None = None) -> float:
    """Rotating-fold CV R^2: inner constants fixed, outer coefficients (and control coefficients) refit on the
    other fit folds. With `controls`, this is the joint model's R^2; subtract the controls-only value for the
    marginal R^2 the paper's later rounds maximize."""
    rows = np.flatnonzero(np.isin(folds, fit_folds) & np.isfinite(y))
    X = np.hstack([design(exprs, frame.take(rows), params), _controls(controls, rows)])
    ys, fs = y[rows], folds[rows]
    pred = np.empty(len(rows))
    for f in fit_folds:
        tr, te = fs != f, fs == f
        if te.any():
            ic, co = _ols(X[tr], ys[tr])
            pred[te] = ic + X[te] @ co
    return r2(ys, pred)


def eval_r2(exprs: Sequence[Expr], frame: Frame, y: np.ndarray, folds: np.ndarray,
            train: Sequence[int] = (1, 2, 3, 4), test: int = 5, seed: int = 0, mode: Mode = "final",
            params: dict[str, float] | None = None, init: dict[str, float] | None = None) -> FitResult:
    """Fit inner constants and outer coefficients on `train` folds; R^2 on the `test` fold."""
    tr = np.flatnonzero(np.isin(folds, train) & np.isfinite(y))
    te = np.flatnonzero((folds == test) & np.isfinite(y))
    if params is None:
        params = fit_inner(exprs, frame, y, tr, mode=mode, seed=seed, init=init).params
    ic, co = _ols(design(exprs, frame.take(tr), params), y[tr])
    pred = ic + design(exprs, frame.take(te), params) @ co
    return FitResult(dict(params), ic, co, r2(y[te], pred), extras={"test_rows": te, "test_pred": pred})


def firm_bootstrap(stat_fn: Callable[[np.ndarray], float], firms: np.ndarray, n_draws: int = 200,
                   seed: int = 0) -> tuple[float, float]:
    """95% CI of stat_fn(row indices) under resampling firms with replacement."""
    _, inv = np.unique(firms, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    groups = np.split(order, np.cumsum(np.bincount(inv))[:-1])
    rng = np.random.default_rng(seed)
    stats = [stat_fn(np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))]))
             for _ in range(n_draws)]
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def residualize(y: np.ndarray, preds: Sequence[np.ndarray], rows: np.ndarray) -> np.ndarray:
    """y minus its OLS projection on [1, preds], fit on `rows` (Frisch-Waugh residual for the next round)."""
    X = np.column_stack([np.where(np.isfinite(p), p, 0.0) for p in preds]) if preds else np.zeros((len(y), 0))
    rows = np.asarray(rows)
    rows = rows[np.isfinite(y[rows])]
    ic, co = _ols(X[rows], y[rows])
    return y - ic - X @ co
