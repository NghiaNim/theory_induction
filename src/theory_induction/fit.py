"""Fitting and R^2 protocols (paper Appendix A.3 and section 5.1).

A prediction is ``intercept + sum_j coef_j * f_j(x; inner constants)`` (+ fixed controls, see below). Outer
coefficients have a closed form (OLS); inner constants (thresholds, windows, decay rates, ...) are found
numerically by variable projection: for given inner constants the outer coefficients are profiled out by OLS and
the SSE is minimized.

* Search R^2 (A.3): inner constants fit once on folds 1-4; outer coefficients by rotating CV within folds 1-4.
* Evaluation R^2 (5.1): everything fit on folds 1-4, R^2 on fold 5.
* Later rounds (4.7): theories already found enter as fixed `controls`, so candidates are ranked by marginal R^2.

Unusable predictions (non-finite or |value| >= HUGE) are zero-filled; rows with a non-finite target are dropped.
R^2 = 1 - SSE/SST around the mean of the scored sample.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.optimize import minimize

from .expr import AGG_TABLE, Call, Expr, Memo, Node, Param, _walk, evaluate, evaluate_node
from .frame import Frame

Mode = Literal["search", "final"]
SEARCH_FOLDS = (1, 2, 3, 4)
SCORE_FOLD = 5
DECAY_BOUND = 1.0  # fitted decay rates are kept in [-1, 1] (docs/replication/decisions.md)
HUGE = 1e100  # predictions beyond this are treated as unusable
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


def usable(v: np.ndarray, fill: float = 0.0) -> np.ndarray:
    """`v` with non-finite and absurdly large (>= HUGE) entries replaced by `fill`."""
    v = np.asarray(v, dtype=float)
    return np.where(np.isfinite(v) & (np.abs(v) < HUGE), v, fill)


# ---------------------------------------------------------------- params


@dataclass(frozen=True)
class ParamInfo:
    kind: str  # window | decay | threshold | softness | deadwidth | linear
    ref: Node | None = None  # sub-expression whose values set the grid's scale
    m: int = 0  # family size, for windows


# (function, argument position) -> kind of the Param found there; the first occurrence of a param wins.
_SLOT_KIND = {("gate", 1): "threshold", ("sgate", 1): "threshold", ("sgate", 2): "softness", ("dead", 1): "deadwidth"}
INIT = {"window": 3.0, "decay": 0.25, "linear": 1.0}


def param_info(expr: Expr, vocab) -> dict[str, ParamInfo]:
    info: dict[str, ParamInfo] = {}
    for nd in _walk(expr.root):
        if not isinstance(nd, Call):
            continue
        a = nd.args
        if nd.fn in AGG_TABLE:
            if isinstance(a[1], Param):
                window = AGG_TABLE[nd.fn][1] == "k"
                info.setdefault(a[1].name, ParamInfo("window", m=len(vocab.families[a[0].name].members))
                                if window else ParamInfo("decay"))
            continue
        for i, arg in enumerate(a):
            kind = _SLOT_KIND.get((nd.fn, i))
            if kind and isinstance(arg, Param):
                info.setdefault(arg.name, ParamInfo(kind, ref=a[0]))
    return {p: info.get(p, ParamInfo("linear")) for p in expr.params}


def _quantile_grid(x: np.ndarray | None, qs) -> np.ndarray:
    x = np.asarray(x if x is not None else [], dtype=float)
    x = x[np.isfinite(x)]
    return np.unique(np.quantile(x, qs)) if x.size else np.array([0.0])


def threshold_grid(x: np.ndarray, n: int = 9) -> np.ndarray:
    return _quantile_grid(x, np.linspace(0.05, 0.95, n))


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
        return _quantile_grid(None if ref_vals is None else np.abs(ref_vals), [0.1, 0.25, 0.5, 0.75])
    return np.array([1.0, 0.5, 0.0, -0.5, 2.0])


def _project(params: dict[str, float], infos: dict[str, ParamInfo]) -> dict[str, float]:
    """Apply each kind's bounds to a trial parameter dict (decay rates into [-DECAY_BOUND, DECAY_BOUND])."""
    return {k: float(np.clip(v, -DECAY_BOUND, DECAY_BOUND)) if infos[k].kind == "decay" else float(v)
            for k, v in params.items()}


# ------------------------------------------------------- design and OLS


def _expr_params(exprs: Sequence[Expr]) -> list[dict[str, str]]:
    """Map each expr's local param name to its key in the joint parameter dict."""
    if len(exprs) == 1:
        return [{p: p for p in exprs[0].params}]
    return [{p: f"e{i}:{p}" for p in e.params} for i, e in enumerate(exprs)]


def joint_params(per_expr: Sequence[dict[str, float]]) -> dict[str, float]:
    """Combine one parameter dict per expression into the joint dict that fit_inner/eval_r2 use."""
    if len(per_expr) == 1:
        return dict(per_expr[0])
    return {f"e{i}:{k}": v for i, p in enumerate(per_expr) for k, v in p.items()}


def _local(params: dict[str, float], keymap: dict[str, str]) -> dict[str, float]:
    return {p: params[k] for p, k in keymap.items()}


def _column(expr: Expr, frame: Frame, local: dict[str, float], memo: Memo | None = None) -> np.ndarray:
    return usable(evaluate(expr, frame, local, memo))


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
    return usable(np.asarray(controls, dtype=float).reshape(len(controls), -1)[rows])


def _keep(X: np.ndarray) -> np.ndarray:
    return np.flatnonzero(X.std(axis=0) > 1e-12)


def _ols(X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    coefs = np.zeros(X.shape[1])
    if not len(y):
        return 0.0, coefs
    keep = _keep(X)
    if keep.size == 0:
        return float(y.mean()), coefs
    Z = np.column_stack([np.ones(len(y)), X[:, keep]])
    beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
    coefs[keep] = beta[1:]
    return float(beta[0]), coefs


class _Projector:
    """SSE of regressing y on [1, controls, X] for many candidate X, via Frisch-Waugh.

    The intercept and the fixed controls are factored out once (QR); each call only residualizes X's columns.
    Both the target and the candidates are residualized, so the SSE equals the joint regression's.
    """

    def __init__(self, y: np.ndarray, C: np.ndarray):
        Z = np.column_stack([np.ones(len(y)), C[:, _keep(C)]])
        self.Q, _ = np.linalg.qr(Z)
        self.yr = self._resid(y)
        self.syy = float(self.yr @ self.yr)

    def _resid(self, v: np.ndarray) -> np.ndarray:
        return v - self.Q @ (self.Q.T @ v)

    def sse(self, X: np.ndarray) -> float:
        keep = _keep(X)
        if keep.size == 0:
            return self.syy
        Xr = self._resid(X[:, keep])
        if Xr.shape[1] == 1:
            xr = Xr[:, 0]
            sxx = float(xr @ xr)
            if sxx <= 1e-12 * float(X[:, keep[0]] @ X[:, keep[0]]):  # collinear with intercept/controls
                return self.syy
            return self.syy - float(xr @ self.yr) ** 2 / sxx
        beta, *_ = np.linalg.lstsq(Xr, self.yr, rcond=None)
        r = self.yr - Xr @ beta
        return float(r @ r)


def _subset(frame: Frame, rows: np.ndarray) -> Frame:
    """frame.take(rows), skipping the copy when rows is every row in order."""
    if len(rows) == frame.n and np.array_equal(rows, np.arange(frame.n)):
        return frame
    return frame.take(rows)


# ------------------------------------------------------------- fitting


def fit_inner(exprs: Sequence[Expr], frame: Frame, y: np.ndarray, rows: np.ndarray, *,
              mode: Mode = "search", seed: int = 0, init: dict[str, float] | None = None,
              controls: np.ndarray | None = None) -> FitResult:
    """Fit inner constants (and outer coefficients) of `exprs` jointly on `rows`; in-sample R^2.

    `controls` (n x q, aligned with `frame`) enter the regression with free coefficients but no inner constants,
    so the SSE being minimized is that of the joint model: ranking by it ranks by marginal R^2 over the controls.
    `extras["X"]` holds the fitted design on the rows used (finite target), for reuse by cv_r2.
    """
    rows = np.asarray(rows)
    rows = rows[np.isfinite(y[rows])]
    sub = _subset(frame, rows)
    ys = np.asarray(y[rows], dtype=float)
    C = _controls(controls, rows)
    proj = _Projector(ys, C)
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
    cur = _project(cur, infos)
    memos = [Memo(sub) for _ in exprs]
    X = design(exprs, sub, cur, memos)
    best = proj.sse(X)

    def ref_values(key: str) -> np.ndarray | None:
        inf = infos[key]
        if inf.ref is None:
            return None
        i = owner[key]
        return usable(evaluate_node(inf.ref, sub, _local(cur, maps[i]), memos[i]), fill=np.nan)

    def with_param(key: str, val: float) -> tuple[np.ndarray, float]:
        i = owner[key]
        trial = _project({**cur, key: val}, infos)
        Xt = X.copy()
        Xt[:, i] = _column(exprs[i], sub, _local(trial, maps[i]), memos[i])
        return Xt, trial[key]

    keys = list(infos)
    for sweep in range(2):
        for key in keys:
            grid = _grid(infos[key], ref_values(key), mode)
            if sweep == 1 and infos[key].kind in ("decay", "linear", "softness"):
                c0 = cur[key]
                grid = np.unique(np.r_[grid, c0 * np.array([0.7, 0.85, 1.15, 1.3]), c0 + np.array([-0.05, 0.05])])
            for val in grid:
                Xt, val = with_param(key, float(val))
                s = proj.sse(Xt)
                if s < best - 1e-15:
                    best, X = s, Xt
                    cur[key] = val

    cont = [k for k in keys if infos[k].kind != "window"]
    if cont:
        def obj(v: np.ndarray) -> float:
            return proj.sse(design(exprs, sub, _project({**cur, **dict(zip(cont, v))}, infos), memos))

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
                cur.update(_project(dict(zip(cont, (float(v) for v in res.x))), infos))
        X = design(exprs, sub, cur, memos)
    for k in keys:
        if infos[k].kind == "window":
            cur[k] = float(round(cur[k]))
    XC = np.hstack([X, C])
    ic, co = _ols(XC, ys)
    return FitResult(cur, ic, co[: X.shape[1]], r2(ys, ic + XC @ co), extras={"X": X})


def predict(exprs: Sequence[Expr], frame: Frame, res: FitResult) -> np.ndarray:
    return res.intercept + design(exprs, frame, res.params) @ res.coefs


def cv_r2(exprs: Sequence[Expr], frame: Frame, y: np.ndarray, folds: np.ndarray, params: dict[str, float],
          fit_folds: Sequence[int] = SEARCH_FOLDS, controls: np.ndarray | None = None,
          X: np.ndarray | None = None) -> float:
    """Rotating-fold CV R^2: inner constants fixed, outer coefficients (and control coefficients) refit on the
    other fit folds. With `controls`, this is the joint model's R^2; subtract the controls-only value for the
    marginal R^2 the paper's later rounds maximize. `X` may pass the already-evaluated design on those rows."""
    rows = np.flatnonzero(np.isin(folds, fit_folds) & np.isfinite(y))
    if X is None:
        X = design(exprs, _subset(frame, rows), params)
    elif len(X) != len(rows):
        raise ValueError(f"precomputed design has {len(X)} rows, expected {len(rows)}")
    X = np.hstack([X, _controls(controls, rows)])
    ys, fs = y[rows], folds[rows]
    pred = np.empty(len(rows))
    for f in fit_folds:
        tr, te = fs != f, fs == f
        if te.any():
            ic, co = _ols(X[tr], ys[tr])
            pred[te] = ic + X[te] @ co
    return r2(ys, pred)


def eval_r2(exprs: Sequence[Expr], frame: Frame, y: np.ndarray, folds: np.ndarray,
            train: Sequence[int] = SEARCH_FOLDS, test: int = SCORE_FOLD, seed: int = 0, mode: Mode = "final",
            params: dict[str, float] | None = None, init: dict[str, float] | None = None) -> FitResult:
    """Fit inner constants and outer coefficients on `train` folds; R^2 on the `test` fold.

    Pass `params` to score fixed inner constants (e.g. the paper's published ones) without refitting them.
    """
    tr = np.flatnonzero(np.isin(folds, train) & np.isfinite(y))
    te = np.flatnonzero((folds == test) & np.isfinite(y))
    if params is None:
        fit = fit_inner(exprs, frame, y, tr, mode=mode, seed=seed, init=init)
        params, ic, co = fit.params, fit.intercept, fit.coefs
    else:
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
