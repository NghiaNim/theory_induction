"""Synthetic firm-quarter panels on the paper's vocabulary, with a planted theory of forecast revisions.

World: per-firm AR(1) quarterly EPS with a known conditional expectation (the "objective forecast" Ê);
consensus forecasts at quarterly horizons h = 2, 3 follow plain stickiness; the one-quarter-ahead revision follows
the planted rule

    signal_t = beta * (1 + delta * 1{e_t <= -kappa}) * decay_gamma(g_t, g_{t-1}, ..., g_{t-12})
               + ret_beta * min(r_{t,1}, r_{t,2}, r_{t,3}) * |F_{t-1}[Y_{t+1}]|
    dF_t     = signal_t + noise,   mhat_t = signal_t + small noise

with g_t = Ê_t[Y_{t+1}] - F_{t-1}[Y_{t+1}] and e_t = Y_t - F_{t-1}[Y_t] ("sticky unless bad news" at the paper's
fold-5 constants, plus an optional "worst recent return" term). Monthly fixed-target snapshots interpolate between
quarterly snapshots. Disagreement and analyst-count columns are distractors. Every lag column is a within-firm
shift of its base series, as in the real feature builder.

Noise scales are relative: ``noise_sd`` and ``mhat_noise_sd`` are multiples of the planted signal's SD.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import ndtri

from . import ops
from .paper_theories import PUBLISHED_FOLD5
from .vocab import AQ_HORIZONS, COUNT_STATS, DISPERSION_STATS, quarterly_vocabulary

BURN_IN = 40  # quarters simulated before the first kept row, so every lag (up to 9 years) exists
RHO, SIG_Y, LAMBDA, LOWBALL = 0.5, 0.08, 0.4, 0.02


_BAD_NEWS = PUBLISHED_FOLD5["sticky_unless_bad_news"]


@dataclass(frozen=True)
class PlantedSpec:
    """Planted constants default to the paper's fold-5 fit of sticky unless bad news (Table A16)."""
    beta: float = _BAD_NEWS["beta"]
    gamma: float = _BAD_NEWS["params"]["c1"]
    delta: float = _BAD_NEWS["params"]["c2"]
    kappa: float = _BAD_NEWS["params"]["c3"]
    ret_beta: float = 0.0  # set e.g. to PUBLISHED_FOLD5["worst_recent_return"]["beta"] to plant a second term
    noise_sd: float = 1.5
    mhat_noise_sd: float = 0.1


def assign_folds(firms: np.ndarray, seed: int, holdout: float = 0.3, n_folds: int = 5) -> np.ndarray:
    """Firm-level split: a `holdout` share gets fold 0, the rest round-robin into folds 1..n_folds."""
    firms = np.asarray(firms)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(firms))
    n_hold = int(round(holdout * len(firms)))
    folds = np.empty(len(firms), dtype=np.int64)
    folds[order[:n_hold]] = 0
    folds[order[n_hold:]] = np.arange(len(firms) - n_hold) % n_folds + 1
    return folds


def _hash_normal(seed: int, stream: int, *keys: np.ndarray) -> np.ndarray:
    """Deterministic standard normals keyed by integer arrays (splitmix64)."""
    with np.errstate(over="ignore"):
        x = np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(stream) * np.uint64(0xD1B54A32D192ED03)
        for k in keys:
            x = x * np.uint64(0x100000001B3) + np.asarray(k, dtype=np.uint64)
            x = x + np.uint64(0x9E3779B97F4A7C15)
            x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            x = x ^ (x >> np.uint64(31))
    u = ((x >> np.uint64(11)).astype(np.float64) + 0.5) / 2.0**53
    return ndtri(u)


def make_synthetic_panel(n_firms: int, n_quarters: int, spec: PlantedSpec = PlantedSpec(),
                         seed: int = 0, burn_in: int = BURN_IN) -> pd.DataFrame:
    """`burn_in` quarters are simulated before the first kept row; below ~36, early rows have missing lags
    (short firm histories), as in real data."""
    rng = np.random.default_rng(seed)
    n, S = n_firms, burn_in + n_quarters

    # --- earnings and the objective forecast Ê_s[Y_{s+h}]
    mu = rng.normal(0.3, 0.5, (n, 1))
    Y = np.empty((n, S))
    Y[:, 0] = mu[:, 0] + rng.normal(0, SIG_Y / np.sqrt(1 - RHO**2), n)
    for s in range(1, S):
        Y[:, s] = mu[:, 0] + RHO * (Y[:, s - 1] - mu[:, 0]) + SIG_Y * rng.normal(size=n)
    E = {h: mu + RHO**h * (Y - mu) + rng.normal(0, 0.01, (n, S)) for h in (1, 2, 3)}

    # --- consensus at horizons 3 and 2 (plain stickiness toward Ê, slightly lowballed)
    anchor = mu - LOWBALL + rng.normal(0, 0.05, (n, 1))
    F3 = (1 - LAMBDA) * anchor + LAMBDA * (E[3] - LOWBALL) + rng.normal(0, 0.01, (n, S))
    F2 = np.empty((n, S))
    F2[:, 0] = E[2][:, 0] - LOWBALL
    for s in range(1, S):
        F2[:, s] = F3[:, s - 1] + LAMBDA * (E[2][:, s] - LOWBALL - F3[:, s - 1]) + 0.01 * rng.normal(size=n)
    g = np.full((n, S), np.nan)
    g[:, 1:] = E[1][:, 1:] - F2[:, :-1]

    # --- monthly returns and prices; statement month of snapshot s is M(s) = 3s + 1
    n_months = 3 * S + 3
    r = rng.normal(0.01, 0.08, (n, n_months))
    logp = np.log(20.0) + rng.normal(0, 0.5, (n, 1)) + np.cumsum(np.log1p(r), axis=1)
    P = np.exp(logp)
    def M(s):  # statement month of snapshot s
        return 3 * s + 1

    rmin = np.full((n, S), np.nan)
    for s in range(1, S):
        rmin[:, s] = r[:, [M(s) - 1, M(s) - 2, M(s) - 3]].min(axis=1)

    # --- planted one-quarter-ahead revision; a noise-free pilot pass measures sd(signal) for the noise scale
    z_dF, z_mhat = rng.normal(size=(n, S)), rng.normal(size=(n, S))

    def recurse(noise_scale: float):
        F1, dF, signal = np.empty((n, S)), np.full((n, S), np.nan), np.full((n, S), np.nan)
        F1[:, 0] = E[1][:, 0] - LOWBALL
        for s in range(1, S):
            e = Y[:, s] - F1[:, s - 1]
            G = np.column_stack([g[:, s - j] if s - j >= 1 else np.full(n, np.nan) for j in range(13)])
            sig = spec.beta * (1 + spec.delta * (e <= -spec.kappa)) * ops.agg_decay(G, spec.gamma)
            sig = sig + spec.ret_beta * rmin[:, s] * np.abs(F2[:, s - 1])
            signal[:, s] = sig
            dF[:, s] = sig + noise_scale * z_dF[:, s]
            F1[:, s] = F2[:, s - 1] + dF[:, s]
        return F1, dF, signal

    sd_signal = float(np.nanstd(recurse(0.0)[2][:, burn_in:]))
    F1, dF, signal = recurse(spec.noise_sd * sd_signal)
    mhat = signal + spec.mhat_noise_sd * sd_signal * z_mhat
    Fh = np.stack([F1, F2, F3])

    # --- constant-gain learning: expanding within-firm OLS of Y_{u+1} on Y_u (equal weights)
    cg_rev = np.full((n, S), np.nan)
    a_prev = b_prev = None
    sx = sy = sxx = sxy = np.zeros(n)
    for s in range(1, S):
        x0, y0 = Y[:, s - 1], Y[:, s]
        sx, sy, sxx, sxy = sx + x0, sy + y0, sxx + x0 * x0, sxy + x0 * y0
        with np.errstate(all="ignore"):
            b = (s * sxy - sx * sy) / (s * sxx - sx * sx)
            a = (sy - b * sx) / s
        if a_prev is not None:
            cg_rev[:, s] = (a + b * Y[:, s]) - (a_prev * (1 + b_prev) + b_prev**2 * Y[:, s - 1])
        a_prev, b_prev = a, b

    # --- rows
    firm = np.repeat(np.arange(n), n_quarters)
    s_idx = np.tile(np.arange(burn_in, S), n)

    def at(arr, idx):
        """arr[firm, idx], missing where the index falls before the start of the simulated history."""
        return np.where(idx >= 0, arr[firm, np.maximum(idx, 0)], np.nan)

    def q(arr, lag=0):
        return at(arr, s_idx - lag)

    def mo(arr, lag):
        return at(arr, M(s_idx) - lag)

    def far(tau):
        return anchor[firm, 0] + 0.02 * _hash_normal(seed, 1, firm, tau)

    def consensus(tau, m):
        """Monthly consensus for fixed target quarter tau observed in month m."""
        u = (m - 1) // 3
        frac = (m - M(u)) / 3.0

        def V(uu):
            h = tau - uu
            val = far(tau)
            for hh in (1, 2, 3):
                val = np.where(h == hh, at(Fh[hh - 1], uu), val)
            return np.where(uu >= 0, val, np.nan)

        noise = (frac > 0) * 0.01 * _hash_normal(seed, 2, firm, tau, np.maximum(m, 0))
        return V(u) * (1 - frac) + V(u + 1) * frac + noise

    cols: dict[str, np.ndarray] = {}
    for h in (1, 2, 3):
        for N in range(1, 13):
            cols[f"Fq{h}_b{N}qtr"] = q(Fh[h - 1], N)
    for h in (1, 2):
        for N in range(1, 9):
            cols[f"Fy{h}_b{N}yr"] = 4 * q(Fh[h - 1], 4 * N)
    anchor_m = M(s_idx - 1)
    targets = {"q1": s_idx, "q2": s_idx + 1, "q3": s_idx + 2}
    for hz in AQ_HORIZONS:
        for N in range(13):
            m = anchor_m - N
            if hz in targets:
                val = consensus(targets[hz], m)
            elif hz == "y1":
                val = 4 * consensus(s_idx + 1, m) + 0.02 * _hash_normal(seed, 3, firm, m)
            else:
                val = 4 * far(s_idx + 5) + 0.02 * _hash_normal(seed, 4, firm, m)
            cols[f"F_aq_{hz}_b{N}mo"] = val
        for N in range(12):
            cols[f"drev_aq_{hz}_b{N}mo"] = cols[f"F_aq_{hz}_b{N}mo"] - cols[f"F_aq_{hz}_b{N + 1}mo"]
    for N in range(1, 13):
        cols[f"forecast_revision_q_b{N}qtr"] = q(dF, N)
    for N in range(1, 9):
        cols[f"forecast_revision_y_b{N}yr"] = 4 * q(dF, 4 * N)
    rows = len(firm)
    coverage = 1 + rng.poisson(5, n)[firm]
    for stat in DISPERSION_STATS + COUNT_STATS:
        for hz in AQ_HORIZONS:
            for N in range(13):
                name = f"{stat}_aq_{hz}_b{N}mo"
                if stat == "stdev":
                    cols[name] = 0.01 + 0.04 * np.abs(rng.normal(size=rows))
                elif stat == "range":
                    cols[name] = 0.02 + 0.1 * np.abs(rng.normal(size=rows))
                elif stat == "meanmed":
                    cols[name] = 0.01 * rng.normal(size=rows)
                elif stat == "numest":
                    cols[name] = rng.poisson(coverage).astype(float)
                else:
                    cols[name] = rng.binomial(coverage, 0.25).astype(float)
    def annual(lag):  # four-quarter sum of realized EPS
        return sum(q(Y, lag + j) for j in range(4))

    for N in range(13):
        cols[f"EPS_quarter_b{N}qtr"] = q(Y, N)
    for N in range(1, 9):
        cols[f"EPS_quarter_b{N}yr"] = q(Y, 4 * N)
    for N in range(9):
        cols[f"EPS_annual_b{N}yr"] = annual(4 * N)
    for N in range(1, 13):
        cols[f"fe_q_b{N}qtr"] = q(Y, N - 1) - q(F1, N)
    for N in range(1, 9):
        cols[f"fe_y_b{N}yr"] = annual(4 * N - 4) - 4 * q(F1, 4 * N)
    for N in range(1, 13):
        cols[f"ret_t_b{N}mo"] = mo(r, N)
        cols[f"prc_t_b{N}mo"] = mo(P, N)
    for j in (1, 2, 3):
        for N in range(13):
            cols[f"yhat_q_h{j}_b{N}qtr"] = q(E[j], N)
    lo, hi = np.nanpercentile(cg_rev[:, burn_in:], [1, 99])
    cg = np.clip(cg_rev, lo, hi)
    for N in range(13):
        fire = q(E[1], N) - q(E[2], N + 1)
        cols[f"theory_fire_q_b{N}qtr"] = fire
        cols[f"theory_sticky_q_b{N}qtr"] = q(g, N)
        cols[f"theory_adaptive_q_b{N}qtr"] = q(Y, N) - q(F1, N + 1)
        cols[f"theory_diagnostic_q_b{N}qtr"] = fire - (q(E[2], N + 1) - q(E[3], N + 2))
        cols[f"theory_constant_gain_q_b{N}qtr"] = q(cg, N)

    vocab = quarterly_vocabulary()
    missing = set(vocab.columns) - set(cols)
    assert not missing, f"synthetic generator misses {sorted(missing)[:5]}"
    folds = assign_folds(np.arange(n), seed=seed)
    out = {"firm": firm, "t": s_idx - burn_in, "fold": folds[firm],
           "dF": q(dF), "mhat": q(mhat), "signal": q(signal)}
    out.update({name: cols[name].astype(np.float32) for name in vocab.columns})
    return pd.DataFrame(out)
