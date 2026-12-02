"""Operations and aggregates of the search space (paper Table A6).

Elementwise ops take and return float64 arrays. Aggregates take a family matrix ``F`` of shape (n, m) whose
columns are ordered newest first (age a = 0 is column 0). Missing members are dropped row by row and weights
renormalized. Every op propagates NaN and never emits +/-inf (non-finite results become NaN).
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit

PDIV_EPS = 1e-6
LOG_FLOOR = np.exp(-10.0)
DECAY_C_MAX = 50.0


def _finite(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    inf = np.isinf(x)
    return np.where(inf, np.nan, x) if inf.any() else x


def _arr(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def add(a, b):
    with np.errstate(all="ignore"):
        return _finite(_arr(a) + _arr(b))


def sub(a, b):
    with np.errstate(all="ignore"):
        return _finite(_arr(a) - _arr(b))


def mul(a, b):
    with np.errstate(all="ignore"):
        return _finite(_arr(a) * _arr(b))


def pdiv(a, b):
    """a / b if |b| >= 1e-6, else 1 (NaN if either input is NaN)."""
    a, b = np.broadcast_arrays(_arr(a), _arr(b))
    out = np.ones(a.shape)
    with np.errstate(all="ignore"):
        np.divide(a, b, out=out, where=np.abs(b) >= PDIV_EPS)
    out[np.isnan(a) | np.isnan(b)] = np.nan
    return _finite(out)


def gate(a, b):
    """1{a >= b}."""
    a, b = np.broadcast_arrays(_arr(a), _arr(b))
    out = (a >= b).astype(float)
    return np.where(np.isnan(a) | np.isnan(b), np.nan, out)


def sign(a):
    return np.sign(_arr(a))


def abs_(a):
    return np.abs(_arr(a))


def square(a):
    with np.errstate(all="ignore"):
        return _finite(_arr(a) ** 2)


def exp_(a):
    with np.errstate(all="ignore"):
        return _finite(np.exp(_arr(a)))


def log_(a):
    """log(max(a, e^-10))."""
    with np.errstate(all="ignore"):
        return np.log(np.maximum(_arr(a), LOG_FLOOR))


def sgate(a, c, s):
    """Logistic step sigma((a - c) / |s|); |s| -> 0 recovers the hard gate."""
    s = np.maximum(np.abs(_arr(s)), 1e-300)
    with np.errstate(all="ignore"):
        z = (_arr(a) - _arr(c)) / s
    return expit(z)


def dead(a, c):
    """sign(a) * max(|a| - |c|, 0): zero inside a band of half-width |c|."""
    a = _arr(a)
    return np.sign(a) * np.maximum(np.abs(a) - np.abs(_arr(c)), 0.0)


# ---------------------------------------------------------------- aggregates


def _window(F: np.ndarray, k) -> np.ndarray:
    F = np.atleast_2d(_arr(F))
    m = F.shape[1]
    k = int(min(max(int(round(float(k))), 2), m))
    return F[:, :k]


def _require(out: np.ndarray, n_ok: np.ndarray, min_finite: int) -> np.ndarray:
    """NaN for rows with fewer than `min_finite` finite members."""
    return np.where(n_ok >= min_finite, out, np.nan)


def _masked_mean(W: np.ndarray, ok: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Mean of the finite members of each row, or the |w|-normalized weighted mean when `w` is given."""
    W0 = np.where(ok, W, 0.0)
    with np.errstate(all="ignore"):
        if w is None:
            return W0.sum(axis=1) / ok.sum(axis=1)
        return (W0 @ w) / (ok @ np.abs(w))


def _window_ok(F, k) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    W = _window(F, k)
    ok = np.isfinite(W)
    return W, ok, ok.sum(axis=1)


def agg_mean(F, k):
    W, ok, n = _window_ok(F, k)
    return _require(_masked_mean(W, ok), n, 1)


def agg_max(F, k):
    W, ok, n = _window_ok(F, k)
    return _require(np.max(np.where(ok, W, -np.inf), axis=1), n, 1)


def agg_min(F, k):
    W, ok, n = _window_ok(F, k)
    return _require(np.min(np.where(ok, W, np.inf), axis=1), n, 1)


def agg_range(F, k):
    W, ok, n = _window_ok(F, k)
    hi = np.max(np.where(ok, W, -np.inf), axis=1)
    lo = np.min(np.where(ok, W, np.inf), axis=1)
    with np.errstate(all="ignore"):
        return _require(_finite(hi - lo), n, 2)


def agg_std(F, k):
    """Population standard deviation over the k newest members."""
    W, ok, n = _window_ok(F, k)
    mean = _masked_mean(W, ok)
    with np.errstate(all="ignore"):
        var = np.where(ok, (W - mean[:, None]) ** 2, 0.0).sum(axis=1) / n
    return _require(np.sqrt(var), n, 2)


def agg_trend(F, k):
    """OLS slope of the k newest members on the time index, oldest = 0 ... newest = k - 1."""
    W, ok, n = _window_ok(F, k)
    kk = W.shape[1]
    tau = (kk - 1 - np.arange(kk, dtype=float))[None, :]  # column 0 (newest) has the largest time index
    with np.errstate(all="ignore"):
        tbar = np.where(ok, tau, 0.0).sum(axis=1) / n
        xbar = _masked_mean(W, ok)
        dt = np.where(ok, tau - tbar[:, None], 0.0)
        dx = np.where(ok, W - xbar[:, None], 0.0)
        out = (dt * dx).sum(axis=1) / (dt ** 2).sum(axis=1)
    return _finite(_require(out, n, 2))


def decay_weights(c: float, m: int) -> np.ndarray:
    """w_a = c^a (c >= 0); w_0 = 1, w_a = -|c|^a (c < 0); |c| clipped to 50."""
    c = float(np.clip(float(c), -DECAY_C_MAX, DECAY_C_MAX))
    w = np.abs(c) ** np.arange(m, dtype=float)
    w[0] = 1.0
    if c < 0:
        w[1:] = -w[1:]
    return w


def agg_decay(F, c):
    """Weighted mean over all members with decay_weights(c), normalized by the sum of |w| over finite members."""
    F = np.atleast_2d(_arr(F))
    ok = np.isfinite(F)
    return agg_decay_parts(np.where(ok, F, 0.0), ok.astype(float), ok.any(axis=1), c)


def agg_decay_parts(F0: np.ndarray, okf: np.ndarray, any_ok: np.ndarray, c) -> np.ndarray:
    """agg_decay from a family's cached zero-filled values, finite mask (as float) and any-finite rows."""
    w = decay_weights(c, F0.shape[1])
    with np.errstate(all="ignore"):
        out = (F0 @ w) / (okf @ np.abs(w))
    return _finite(np.where(any_ok, out, np.nan))
