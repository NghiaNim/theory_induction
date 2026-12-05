"""Table A1 lag-window features: a trend and a volatility over every lag window (stage 2b of
docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md).

Table A1 counts, for each rich variable with lag depth L, its L lags plus "a trend and a volatility over every window
k = 2...L" (its notes: "no constructed features beyond per-variable trend and volatility over the lag windows").
Trend and volatility are Table A6's aggregates over the k newest lags (`ops.agg_trend`, `ops.agg_std`: missing
members dropped row by row, NaN with fewer than two finite members), stored as float32.
* `eps_windows`: `win_epsq_*` over `EPS_quarter_b0..b12qtr`, `win_epsy_*` over `EPS_quarter_b1..b8yr`,
  `win_epsa_*` over `EPS_annual_b0..b8yr` (54 columns).
* `fundamental_windows`: `win_fr_<r>_{trend,vol}<k>`, k = 2..12, over each ratio's `fr_<r>_b1..b12mo` (22 per ratio).
Built from announced EPS and fundamentals only, so they are forecast-blind features of both Ê and m-hat.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import ops

STATS = (("trend", ops.agg_trend), ("vol", ops.agg_std))
EPS_LADDERS = {  # newest first
    "epsq": tuple(f"EPS_quarter_b{n}qtr" for n in range(13)),
    "epsy": tuple(f"EPS_quarter_b{n}yr" for n in range(1, 9)),
    "epsa": tuple(f"EPS_annual_b{n}yr" for n in range(9)),
}
FR_WINDOW_LAGS = tuple(range(1, 13))  # Table A1: fundamentals, monthly clock, 12 months
_FR_COLUMN = re.compile(r"^fr_(.+)_b(\d+)mo$")


def window_names(prefix: str, depth: int) -> list[str]:
    """`{prefix}_trend{k}` and `{prefix}_vol{k}` for k = 2..depth, in `window_features` order."""
    return [f"{prefix}_{stat}{k}" for k in range(2, depth + 1) for stat, _ in STATS]


def _float32(x: np.ndarray) -> np.ndarray:
    """float32 copy; a value beyond float32's range becomes NaN, not inf (Table A6: ops never emit inf)."""
    with np.errstate(over="ignore"):
        out = x.astype(np.float32)
    out[np.isinf(out)] = np.nan
    return out


def window_features(M, prefix: str) -> dict[str, np.ndarray]:
    """Trend and volatility of the (n, L) newest-first ladder `M` over every window k = 2..L, float32."""
    # ops works in float64: convert once, column-major so each window M[:, :k] is contiguous (1.5x faster)
    M = np.asarray(M, dtype=float, order="F")
    out = {}
    for k in range(2, M.shape[1] + 1):
        for stat, agg in STATS:
            out[f"{prefix}_{stat}{k}"] = _float32(agg(M, k))
    return out


def _ladder(df: pd.DataFrame, cols) -> np.ndarray:
    return df[list(cols)].to_numpy(dtype=float, na_value=np.nan)


def eps_windows(panel: pd.DataFrame) -> pd.DataFrame:
    """The 54 `win_eps{q,y,a}_*` columns over the panel's three announced-EPS ladders, aligned to its index."""
    out: dict[str, np.ndarray] = {}
    for name, cols in EPS_LADDERS.items():
        out.update(window_features(_ladder(panel, cols), f"win_{name}"))
    return pd.DataFrame(out, index=panel.index)


def fundamental_windows(fund: pd.DataFrame) -> pd.DataFrame:
    """`win_fr_<r>_{trend,vol}<k>` (k = 2..12) for every ratio with all of `fr_<r>_b1mo..b12mo`, aligned to `fund`'s
    index; one float32 block (column-major, pandas' own layout: no copy), filled ratio by ratio."""
    ladders: dict[str, dict[int, str]] = {}
    for c in fund.columns:
        m = _FR_COLUMN.match(str(c))
        if m:
            ladders.setdefault(m.group(1), {})[int(m.group(2))] = c
    ratios = [r for r, lags in ladders.items() if all(n in lags for n in FR_WINDOW_LAGS)]
    per = 2 * (len(FR_WINDOW_LAGS) - 1)
    data = np.empty((len(fund), per * len(ratios)), dtype=np.float32, order="F")
    cols: list[str] = []
    for i, r in enumerate(ratios):
        feats = window_features(_ladder(fund, (ladders[r][n] for n in FR_WINDOW_LAGS)), f"win_fr_{r}")
        for j, (name, values) in enumerate(feats.items()):
            data[:, i * per + j] = values
            cols.append(name)
    return pd.DataFrame(data, index=fund.index, columns=cols, copy=False)
