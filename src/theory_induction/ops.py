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
    return np.where(np.isinf(x), np.nan, x)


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
    with np.errstate(all="ignore"):
        out = np.where(np.abs(b) >= PDIV_EPS, a / np.where(np.abs(b) >= PDIV_EPS, b, 1.0), 1.0)
    out = np.where(np.isnan(a) | np.isnan(b), np.nan, out)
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


def _require(W: np.ndarray, min_finite: int, out: np.ndarray) -> np.ndarray:
    n_ok = np.isfinite(W).sum(axis=1)
    return np.where(n_ok >= min_finite, out, np.nan)


def agg_mean(F, k):
    W = _window(F, k)
    with np.errstate(all="ignore"):
        out = np.nansum(W, axis=1) / np.isfinite(W).sum(axis=1)
    return _require(W, 1, out)


def agg_max(F, k):
    W = _window(F, k)
    out = np.max(np.where(np.isfinite(W), W, -np.inf), axis=1)
    return _require(W, 1, out)


def agg_min(F, k):
    W = _window(F, k)
    out = np.min(np.where(np.isfinite(W), W, np.inf), axis=1)
    return _require(W, 1, out)


def agg_range(F, k):
    W = _window(F, k)
    return _require(W, 2, _finite(agg_max(F, k) - agg_min(F, k)))


def agg_std(F, k):
    """Population standard deviation over the k newest members."""
    W = _window(F, k)
    ok = np.isfinite(W)
    n = ok.sum(axis=1)
    with np.errstate(all="ignore"):
        mean = np.where(ok, W, 0.0).sum(axis=1) / n
        var = np.where(ok, (W - mean[:, None]) ** 2, 0.0).sum(axis=1) / n
    return _require(W, 2, np.sqrt(var))


def agg_trend(F, k):
    """OLS slope of the k newest members on the time index, oldest = 0 ... newest = k - 1."""
    W = _window(F, k)
    kk = W.shape[1]
    tau = (kk - 1 - np.arange(kk, dtype=float))[None, :]  # column 0 (newest) has the largest time index
    ok = np.isfinite(W)
    n = ok.sum(axis=1)
    with np.errstate(all="ignore"):
        tbar = np.where(ok, tau, 0.0).sum(axis=1) / n
        xbar = np.where(ok, W, 0.0).sum(axis=1) / n
        dt = np.where(ok, tau - tbar[:, None], 0.0)
        dx = np.where(ok, W - xbar[:, None], 0.0)
        out = (dt * dx).sum(axis=1) / (dt ** 2).sum(axis=1)
    return _finite(_require(W, 2, out))


def agg_decay(F, c):
    """Weighted mean over all members: w_a = c^a (c >= 0); w_0 = 1, w_a = -|c|^a (c < 0); |c| <= 50."""
    F = np.atleast_2d(_arr(F))
    c = float(np.clip(float(c), -DECAY_C_MAX, DECAY_C_MAX))
    ages = np.arange(F.shape[1], dtype=float)
    w = np.abs(c) ** ages
    w[0] = 1.0
    if c < 0:
        w[1:] = -w[1:]
    ok = np.isfinite(F)
    with np.errstate(all="ignore"):
        num = np.where(ok, F * w[None, :], 0.0).sum(axis=1)
        den = np.where(ok, np.abs(w)[None, :], 0.0).sum(axis=1)
        out = num / den
    return _finite(_require(F, 1, out))
