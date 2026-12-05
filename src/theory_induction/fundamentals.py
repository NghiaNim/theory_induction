"""Fundamentals features from the WRDS firm-ratio suite (Table A1 fundamentals rows; stage 2 of
docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md).

`wrdsapps_finratio.firm_ratio` is monthly by PERMNO (`public_date` = month end). Every numeric ratio except the
identifiers and the two forward PEG ratios (they embed analyst forecasts) is winsorized 1/99 within `public_date`
month, then read at N = 1..12 months before the statement month S_t (Table A1: monthly clock, 12 months; stage 2b):
`fr_<name>_b<N>mo`, float32. Ratios carry no share basis. A replication choice standing in for Table A1's
99 fundamentals x 3 clocks (only the monthly clock is built).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FR_EXCLUDE = ("gvkey", "permno", "adate", "qdate", "public_date", "ticker", "cusip",
              "peg_1yrforward", "peg_ltgforward")
FR_LAGS = tuple(range(1, 13))


def month_index(dates) -> np.ndarray:
    """Months since year 0 (year * 12 + month - 1) as float, NaN where the date is missing."""
    d = pd.to_datetime(pd.Series(dates), errors="coerce")
    return (d.dt.year * 12 + d.dt.month - 1).to_numpy(dtype=float)


def ratio_columns(firm_ratio: pd.DataFrame) -> list[str]:
    """Numeric ratio columns (object columns whose values all parse as numbers count as numeric)."""
    cols = []
    for c in firm_ratio.columns:
        if c in FR_EXCLUDE:
            continue
        s = firm_ratio[c]
        if pd.api.types.is_bool_dtype(s):
            continue
        if pd.api.types.is_numeric_dtype(s):
            cols.append(c)
        elif s.dtype == object or pd.api.types.is_string_dtype(s):
            try:
                pd.to_numeric(s.dropna())
            except (TypeError, ValueError):
                continue
            if s.notna().any():
                cols.append(c)
    return cols


def winsorize_within(values: np.ndarray, groups: np.ndarray, lower: float, upper: float) -> np.ndarray:
    """Clip each column of `values` to its (lower, upper) quantiles (pandas' linear) within each group; NaN stays."""
    v = pd.DataFrame(values)
    g = v.groupby(groups)
    lo = g.quantile(lower).reindex(groups).to_numpy()
    hi = g.quantile(upper).reindex(groups).to_numpy()
    out = v.to_numpy()
    out = np.where(out < lo, lo, out)
    return np.where(out > hi, hi, out)


def build_fundamentals(firm_ratio: pd.DataFrame, rows: pd.DataFrame, lags=FR_LAGS,
                       winsor: tuple[float, float] | None = (0.01, 0.99)) -> pd.DataFrame:
    """`fr_<ratio>_b<N>mo` for each row of `rows` (columns `permno`, `stmt`), aligned to its index."""
    names = ratio_columns(firm_ratio)
    month = month_index(firm_ratio["public_date"])
    permno = pd.to_numeric(firm_ratio["permno"], errors="coerce").to_numpy(dtype=float)
    keep = np.isfinite(month) & np.isfinite(permno)
    vals = np.column_stack([pd.to_numeric(firm_ratio[c], errors="coerce").to_numpy(dtype=float)[keep]
                            for c in names]) if names else np.empty((int(keep.sum()), 0))
    month, permno = month[keep].astype(np.int64), permno[keep].astype(np.int64)
    if winsor is not None and len(vals):
        vals = winsorize_within(vals, month, *winsor)

    key = pd.Index(permno * 100_000 + month)
    first = ~key.duplicated()  # one record per (permno, month): the first as stored
    key, vals = key[first], vals[first].astype(np.float32)
    vals = np.vstack([vals, np.full((1, len(names)), np.nan, dtype=np.float32)])  # row -1: no record

    rp = pd.to_numeric(rows["permno"], errors="coerce").to_numpy(dtype=float)
    rm = month_index(rows["stmt"])
    ok = np.isfinite(rp) & np.isfinite(rm)
    rkey = np.where(ok, np.nan_to_num(rp).astype(np.int64) * 100_000 + np.nan_to_num(rm).astype(np.int64), -1)
    blocks, cols = [], []
    for n in lags:
        pos = key.get_indexer(np.where(ok, rkey - n, -1))
        blocks.append(vals[pos])
        cols += [f"fr_{c}_b{n}mo" for c in names]
    data = np.hstack(blocks) if blocks else np.empty((len(rows), 0), dtype=np.float32)
    return pd.DataFrame(data, index=rows.index, columns=cols)
