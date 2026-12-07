"""Panel build: raw WRDS parquet -> firm-quarter rows with keys, target, folds, the 661 non-ML vocabulary columns and
the 5 Table A1 coverage columns.

Spec: docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md, "Stage 1: the panel build" and "Stage 1b:
coverage variables" (Tables A1-A2, section 2.1 fn 3, Fig A8, section A.2; ZZL conventions where the paper is silent).
Evals: tests/test_panel.py.

One base row per (IBES ticker, announced quarter with a statement date S_t), ordered by S_t. Quarter lags walk these
rows, year lags walk the fiscal-year report rows, the fixed-target monthly columns count calendar months back from the
previous row's statement date, and the market columns from S_t's month. Every per-share value goes on the share basis
of S_t's month: a value observed in month d is multiplied by f(S_t)/f(d), f = CRSP cfacshr (cfacpr for prices) of
the row's PERMNO. A month without a usable factor (NaN, non-positive, no msf row, or outside CRSP's months) is not a
split: it takes the PERMNO's previous known factor, else its next; a PERMNO without any counts as 1. A row with no
PERMNO link at S_t has no basis information: its own conversions use ratio 1, and its `cfacshr` column is NaN
(unknown, not 1), so stage 2 carries the ticker's nearest known factor across it instead of reading a split.

Coverage (`cov_*`, Table A1): a coverage run is a maximal sequence of a ticker's base rows whose `pends` are one
quarter (3 calendar months) apart; per row, the length of its run so far, the quarters missing before the run, the
ticker's earlier runs, its run starts (not the first row) in the four fiscal quarters ending at the row's, and its
rows so far. Grouped cumulative sums over the sorted base rows.

Winsorization (Table A2 notes) comes last, once: raw series are not winsorized. After every value is on the row's
basis, each value column (F_t, F_prev, Y_next*, every non-count vocabulary column: levels, disagreement statistics,
revisions, errors, prices, returns) is clipped to its 1%/99% quantiles within the row's statement month, the bounds
being pandas' default (linear) quantiles over the in-panel rows of that month, applied to every base row of that month.
dF is winsorized F_t minus winsorized F_prev, not winsorized again; the counts (numest, numup, numdown, numest_t,
cov_*), keys, cfacshr and mcap are not winsorized.

Vectorized throughout: tables join through integer keys (ticker code, month, fiscal-period month), lags are index
arithmetic on the sorted base rows, CRSP values are dense (PERMNO, month) arrays. Fiscal periods (`pends`,
`fpedats`) are identified by their calendar month; one consensus snapshot per (ticker, month), the latest `statpers`.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .vocab import AQ_HORIZONS, COUNT_STATS, DISPERSION_STATS, quarterly_vocabulary

log = logging.getLogger(__name__)

RAW_TABLES: tuple[str, ...] = (
    "ibes.statsumu_epsus", "ibes.actu_epsus", "crsp.msf", "crsp.msenames", "wrdsapps_link_crsp_ibes.ibcrsphist",
)
# What build_panel reads from each table (scripts/build_panel.py passes this to read_raw).
RAW_COLUMNS: dict[str, tuple[str, ...]] = {
    "ibes.statsumu_epsus": ("ticker", "statpers", "measure", "fpi", "curcode", "usfirm", "fpedats", "meanest",
                            "medest", "stdev", "highest", "lowest", "numest", "numup", "numdown"),
    "ibes.actu_epsus": ("ticker", "anndats", "pends", "pdicity", "measure", "curr_act", "usfirm", "value"),
    "crsp.msf": ("permno", "date", "ret", "prc", "shrout", "cfacpr", "cfacshr"),
    "crsp.msenames": ("permno", "namedt", "nameendt", "shrcd", "exchcd"),
    "wrdsapps_link_crsp_ibes.ibcrsphist": ("ticker", "permno", "sdate", "edate", "score"),
}
KEY_COLUMNS = ("ticker", "permno", "pends", "anndats", "stmt", "target_pends", "target_pends2", "target_pends3",
               "in_panel", "fold", "F_t", "F_prev", "dF", "Y_next", "Y_next2", "Y_next3", "numest_t", "mcap",
               "cfacshr")
# Table A1 "Coverage" (stage 1b): counts over the ticker's base rows, built by _coverage.
COVERAGE_COLUMNS = ("cov_run_length", "cov_gap_before", "cov_prior_runs", "cov_breaks_past_year",
                    "cov_history_length")
QUARTER_FPI, ANNUAL_FPI = (6, 7, 8, 9), (1, 2)
NEXT_ANN_DAYS = 92  # statement window when the ticker announces no later quarter
COMMON_SHRCD, MAJOR_EXCHCD = (10, 11), (1, 2, 3)
LAGS_QTR, LAGS_YR, LAGS_MO = 12, 8, 12

_M = 1 << 12  # month slots: months since 1900-01
_D = 1 << 17  # day slots: days since 1900-01-01
_EPOCH_M, _EPOCH_D = 840, 25567  # 1970-01 in those units


@dataclass(frozen=True)
class PanelConfig:
    start: str = "1984-01-01"
    end: str = "2024-12-31"
    winsor: tuple[float, float] | None = (0.01, 0.99)
    fold_seed: int = 0
    holdout: float = 0.3
    n_folds: int = 5


def read_raw(raw_dir, tables=RAW_TABLES, columns: dict[str, tuple[str, ...]] | None = None) -> dict[str, pd.DataFrame]:
    """Each table's chunks <raw_dir>/<table>/*.parquet concatenated as stored; `columns` limits what is read."""
    out = {}
    for table in tables:
        files = sorted((Path(raw_dir) / table).glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"no parquet chunks in {Path(raw_dir) / table}")
        want = None if columns is None else columns.get(table)
        frames = []
        for f in files:
            have = set(pq.read_schema(f).names)
            frames.append(pd.read_parquet(f, columns=None if want is None else [c for c in want if c in have]))
        out[table] = pd.concat([df for df in frames if len(df)] or frames[:1], ignore_index=True)
    return out


def winsorize_by(values: pd.Series, groups: pd.Series, lower: float, upper: float) -> pd.Series:
    """Clip `values` to their group's [lower, upper] quantiles (linear interpolation); NaN stays NaN."""
    g = values.groupby(np.asarray(groups), sort=False)
    lo = g.transform("quantile", lower).to_numpy(dtype=float)
    hi = g.transform("quantile", upper).to_numpy(dtype=float)
    v = values.to_numpy(dtype=float, na_value=np.nan)
    return pd.Series(np.where(v < lo, lo, np.where(v > hi, hi, v)), index=values.index, name=values.name)


def assign_folds_stratified(coverage, size, seed: int, holdout: float = 0.3, n_folds: int = 5) -> np.ndarray:
    """Per-firm folds (section A.2): `holdout` share at random to fold 0; the rest sorted by (coverage quintile x
    size quintile, seeded random key) and dealt to folds 1..n_folds in turn, so folds and cells balance to +-1."""
    coverage, size = np.asarray(coverage, dtype=float), np.asarray(size, dtype=float)
    n = len(coverage)
    rng = np.random.default_rng(seed)
    folds = np.zeros(n, dtype=np.int64)
    rest = np.ones(n, dtype=bool)
    rest[rng.permutation(n)[:int(round(holdout * n))]] = False
    idx = np.flatnonzero(rest)
    cell = _quintile(coverage[idx]) * 5 + _quintile(size[idx])
    order = np.lexsort((rng.random(len(idx)), cell))
    folds[idx[order]] = np.arange(len(idx)) % n_folds + 1
    return folds


def panel_summary(panel: pd.DataFrame) -> dict[str, float]:
    """Table A2 / section 2.1 statistics (D1-D4 of evals/paper_targets.yaml) on the in-panel rows."""
    p = panel[panel["in_panel"].to_numpy(dtype=bool)]
    per_firm = p.groupby("ticker").size()
    d = p["dF"].dropna()
    both = p[["F_t", "F_prev"]].dropna()
    return {
        "D1_firm_quarters": float(len(p)),
        "D1_firms": float(len(per_firm)),
        "D1_median_quarters_per_firm": float(per_firm.median()),
        "D2_revision_n": float(len(d)),
        "D2_revision_mean": float(d.mean()),
        "D2_revision_sd": float(d.std()),
        "D2_revision_p10": float(d.quantile(0.1)),
        "D2_revision_p50": float(d.quantile(0.5)),
        "D2_revision_p90": float(d.quantile(0.9)),
        "D3_forecast_mean": float(p["F_t"].mean()),
        "D3_forecast_sd": float(p["F_t"].std()),
        "D3_analysts_mean": float(p["numest_t"].mean()),
        "D4_lagged_consensus_r2": float(both["F_t"].corr(both["F_prev"]) ** 2),
    }


def build_panel(raw: dict[str, pd.DataFrame], cfg: PanelConfig = PanelConfig()) -> pd.DataFrame:
    """Base rows of every IBES ticker (in_panel marks the sample), keys, target, folds and the vocabulary columns."""
    cons = _consensus(raw["ibes.statsumu_epsus"])
    act = _actuals(raw["ibes.actu_epsus"])
    codes = pd.Index(sorted(set(cons["ticker"].unique()) | set(act["ticker"].unique())))
    C = _Cons(cons, codes)
    qa = _Acts(act[act["pdicity"] == "QTR"], codes)
    aa = _Acts(act[act["pdicity"] == "ANN"], codes)
    del cons, act
    log.info("consensus %d records, quarterly actuals %d, annual actuals %d", len(C.tc), len(qa.tc), len(aa.tc))

    src, stmt = _statement_rows(qa, C)
    tc, pm, eps_raw, eps_m = qa.tc[src], qa.pm[src], qa.value[src], qa.ann_m[src]
    M = _month_of_day(stmt)
    n = len(tc)
    pos = np.arange(n) - np.searchsorted(tc, tc, side="left")
    log.info("base rows %d", n)

    def back(k: int) -> np.ndarray:
        return np.where(pos >= k, np.arange(n) - k, -1)

    permno = _link(tc, stmt, raw["wrdsapps_link_crsp_ibes.ibcrsphist"], codes)
    common = _common_stock(permno, stmt, raw["crsp.msenames"])
    perms = np.unique(permno[permno >= 0])
    X = _Crsp(raw["crsp.msf"], perms)
    pidx = np.searchsorted(perms, permno)
    pidx = np.where(permno >= 0, pidx, -1)
    fs, fp = X.factor(X.cfs, pidx, M), X.factor(X.cfp, pidx, M)

    def eps(v: np.ndarray, m: np.ndarray) -> np.ndarray:
        """Per-share values observed in month m, on the row's share basis."""
        return v * (fs / X.factor(X.cfs, pidx, m))

    # The row's own snapshot: quarterly fpi 6-8 (h = 1..3) and annual fpi 1-2.
    own_q = {h: C.at(tc, M, 5 + h) for h in (1, 2, 3)}
    own_y = {h: C.at(tc, M, h) for h in (1, 2)}
    qmean = {h: _take(C.meanest, i) for h, i in own_q.items()}
    qpm = {h: _take(C.pm, i, -1) for h, i in own_q.items()}
    ymean = {h: _take(C.meanest, i) for h, i in own_y.items()}
    ypm = {h: _take(C.pm, i, -1) for h, i in own_y.items()}

    prev = back(1)
    M_prev = _take(M, prev, -1)
    F_t = qmean[1]
    Fprev_raw = _take(C.meanest, C.period(tc, M_prev, 0, qpm[1], prev >= 0))
    F_prev = eps(Fprev_raw, M_prev)
    Y = {}
    for h in (1, 2, 3):
        i = qa.find(tc, qpm[h])
        Y[h] = eps(_take(qa.value, i), _take(qa.ann_m, i, -1))

    cols = [c for c in quarterly_vocabulary().columns if not c.startswith(("yhat_", "theory_"))]
    col_of = {c: j for j, c in enumerate(cols)}
    out = np.full((n, len(cols)), np.nan, dtype=np.float32, order="F")

    def put(name: str, v: np.ndarray) -> None:
        out[:, col_of[name]] = v

    # Rolling quarter clock.
    feq_ok = _take(qpm[1], prev, -1) == pm  # the previous row's fpi-6 consensus targeted this row's quarter
    feq_cons, feq_m = np.where(feq_ok, _take(F_t, prev), np.nan), np.where(feq_ok, M_prev, -1)
    for k in range(LAGS_QTR + 1):
        s = back(k)
        put(f"EPS_quarter_b{k}qtr", eps(_take(eps_raw, s), _take(eps_m, s, -1)))
        if k == 0:
            continue
        c, s1 = s, back(k - 1)
        Mc = _take(M, c, -1)
        for h in (1, 2, 3):
            put(f"Fq{h}_b{k}qtr", eps(_take(qmean[h], c), Mc))
        put(f"forecast_revision_q_b{k}qtr", eps(_take(F_t, c), Mc) - eps(_take(Fprev_raw, c), _take(M_prev, c, -1)))
        put(f"fe_q_b{k}qtr", eps(_take(eps_raw, s1), _take(eps_m, s1, -1))
            - eps(_take(feq_cons, s1), _take(feq_m, s1, -1)))
    for k in range(1, LAGS_YR + 1):
        i = qa.find(tc, np.where(pm >= 12 * k, pm - 12 * k, -1))
        put(f"EPS_quarter_b{k}yr", eps(_take(qa.value, i), _take(qa.ann_m, i, -1)))

    # Annual clock: year slots are the earlier rows whose quarter closes a fiscal year with an annual actual.
    is_rep = (aa.find(tc, pm) >= 0).astype(np.int64)
    cx = np.cumsum(is_rep) - is_rep
    n_before = cx - _take(cx, np.searchsorted(tc, tc, side="left"), 0)
    rep_rows = np.flatnonzero(is_rep)

    def slot(k: int) -> np.ndarray:
        return np.where(n_before >= k, _take(rep_rows, cx - k, -1), -1)

    s_prev = slot(1)
    M_sprev = _take(M, s_prev, -1)
    yrev_cons = _take(C.meanest, C.period(tc, M_sprev, 1, ypm[1], s_prev >= 0))
    for k in range(1, LAGS_YR + 1):
        s = slot(k)
        Ms = _take(M, s, -1)
        for h in (1, 2):
            put(f"Fy{h}_b{k}yr", eps(_take(ymean[h], s), Ms))
        put(f"forecast_revision_y_b{k}yr",
            eps(_take(ymean[1], s), Ms) - eps(_take(yrev_cons, s), _take(M_sprev, s, -1)))

    # Annual actuals: the latest announced before S_t, walked back over fiscal years.
    j_prev = np.arange(len(aa.tc)) - 1
    same = _take(aa.tc, j_prev, -1) == aa.tc
    b = _rows_index(tc, pm).get_indexer(np.where(same, aa.tc * _M + _take(aa.pm, j_prev, 0), -1))
    fey_ok = (b >= 0) & (_take(ypm[1], b, -1) == aa.pm)  # FY1 at the previous fiscal year's report row targets it
    fey_cons, fey_m = np.where(fey_ok, _take(ymean[1], b), np.nan), np.where(fey_ok, _take(M, b, -1), -1)
    fey_row = np.where(fey_ok, b, -1)
    order = np.argsort(aa.tc * _D + aa.ann_day, kind="stable")
    keys = (aa.tc * _D + aa.ann_day)[order]
    i = np.searchsorted(keys, tc * _D + stmt, side="left") - 1
    latest = np.where(_take(keys, i, -1) // _D == tc, _take(order, i, -1), -1)

    def fiscal_back(k: int) -> np.ndarray:
        j = np.where(latest >= k, latest - k, -1)
        return np.where(_take(aa.tc, j, -1) == tc, j, -1)

    for k in range(LAGS_YR + 1):
        j = fiscal_back(k)
        put(f"EPS_annual_b{k}yr", eps(_take(aa.value, j), _take(aa.ann_m, j, -1)))
        if k == 0:
            continue
        j = fiscal_back(k - 1)
        j = np.where((j >= 0) & (_take(fey_row, j, -1) >= 0) & (_take(fey_row, j, -1) < np.arange(n)), j, -1)
        put(f"fe_y_b{k}yr",
            eps(_take(aa.value, j), _take(aa.ann_m, j, -1)) - eps(_take(fey_cons, j), _take(fey_m, j, -1)))

    # Fixed target, monthly: targets fixed at the anchor S_{t-1}, snapshots counted back from the anchor's month.
    targets = {"q1": (0, qpm[1]), "q2": (0, qpm[2]), "q3": (0, qpm[3]), "y1": (1, ypm[1]), "y2": (1, ypm[2])}
    for hz in AQ_HORIZONS:
        kind, tpm = targets[hz]
        tpm = _take(tpm, prev, -1)
        level = {}
        for k in range(LAGS_MO + 1):
            m = np.where(prev >= 0, M_prev - k, -1)
            r = C.period(tc, m, kind, tpm, (prev >= 0) & (tpm >= 0))
            level[k] = eps(_take(C.meanest, r), m)
            put(f"F_aq_{hz}_b{k}mo", level[k])
            for stat in DISPERSION_STATS:
                put(f"{stat}_aq_{hz}_b{k}mo", eps(_take(getattr(C, stat), r), m))
            for stat in COUNT_STATS:
                put(f"{stat}_aq_{hz}_b{k}mo", _take(getattr(C, stat), r))
        for k in range(LAGS_MO):
            put(f"drev_aq_{hz}_b{k}mo", level[k] - level[k + 1])

    # Market: the months before S_t's month.
    for k in range(1, LAGS_MO + 1):
        put(f"ret_t_b{k}mo", X.cell(X.ret, pidx, M - k))
        put(f"prc_t_b{k}mo", X.cell(X.prc, pidx, M - k) * (fp / X.factor(X.cfp, pidx, M - k)))

    in_window = (stmt >= _day_of(cfg.start)) & (stmt <= _day_of(cfg.end))
    in_panel = in_window & (permno >= 0) & common & np.isfinite(F_t) & np.isfinite(Y[1])
    mcap = X.cell(X.mcap, pidx, M - 1)
    fold = _folds(tc, in_panel, mcap, cfg)
    log.info("in panel %d rows, %d firms", in_panel.sum(), len(np.unique(tc[in_panel])))

    # Winsorization: every value column on the row's basis, within the statement month (bounds from in-panel rows).
    levels = np.column_stack([F_t, F_prev, Y[1], Y[2], Y[3]])
    if cfg.winsor:
        counts = tuple(f"{stat}_aq_" for stat in COUNT_STATS)
        values = np.array([j for j, c in enumerate(cols) if not c.startswith(counts)], dtype=np.int64)
        _winsorize_by_month(out, values, M, in_panel, *cfg.winsor)
        _winsorize_by_month(levels, np.arange(levels.shape[1]), M, in_panel, *cfg.winsor)
    F_t, F_prev, Y[1], Y[2], Y[3] = levels.T

    perm_col = pd.array(np.where(permno >= 0, permno, 0), dtype="Int64")
    perm_col[permno < 0] = pd.NA
    keys_df = pd.DataFrame({
        "ticker": codes.to_numpy()[tc] if n else np.array([], dtype=object),
        "permno": perm_col,
        "pends": _from_day(qa.pends_day[src]),
        "anndats": _from_day(qa.ann_day[src]),
        "stmt": _from_day(stmt),
        "target_pends": _from_day(_take(C.fped_day, own_q[1], -1)),
        "target_pends2": _from_day(_take(C.fped_day, own_q[2], -1)),
        "target_pends3": _from_day(_take(C.fped_day, own_q[3], -1)),
        "in_panel": in_panel,
        "fold": fold.astype(np.int8),
        "F_t": F_t, "F_prev": F_prev, "dF": F_t - F_prev, "Y_next": Y[1], "Y_next2": Y[2], "Y_next3": Y[3],
        "numest_t": _take(C.numest, own_q[1]),
        "mcap": mcap,
        "cfacshr": np.where(pidx >= 0, fs, np.nan),  # unknown (NaN) without a PERMNO link, not the default 1
    })
    cov = pd.DataFrame(_coverage(tc, pm, pos), columns=list(COVERAGE_COLUMNS))
    return pd.concat([keys_df[list(KEY_COLUMNS)], pd.DataFrame(out, columns=cols, copy=False), cov], axis=1)


# ------------------------------------------------------------------------------------------------ raw tables


def _consensus(df: pd.DataFrame) -> pd.DataFrame:
    """US-firm USD EPS consensus at fpi 1-2 and 6-9, one snapshot per (ticker, month), as stored (not winsorized)."""
    fpi = pd.to_numeric(df["fpi"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    keep = np.isin(fpi, QUARTER_FPI + ANNUAL_FPI) & _is(df, "measure", "EPS") & _flag(df, "usfirm") \
        & _usd(df, "curcode")
    df = df.loc[keep]
    out = pd.DataFrame({"ticker": df["ticker"].to_numpy(dtype=object), "fpi": fpi[keep].astype(np.int64),
                        "day": _day(_dates(df["statpers"])), "fped_day": _day(_dates(df["fpedats"]))})
    for c in ("meanest", "medest", "stdev", "highest", "lowest", "numest", "numup", "numdown"):
        out[c] = _num(df[c])
    out = out[out["ticker"].notna().to_numpy() & (out["day"] >= 0).to_numpy() & (out["fped_day"] >= 0).to_numpy()
              & out["meanest"].notna().to_numpy()]
    out["m"] = _month_of_day(out["day"].to_numpy())
    out["pm"] = _month_of_day(out["fped_day"].to_numpy())
    out["tm"] = pd.factorize(out["ticker"])[0].astype(np.int64) * _M + out["m"]
    out = out[(out["day"] == out.groupby("tm")["day"].transform("max")).to_numpy()]
    out = out.drop_duplicates(["tm", "fpi"])
    out["range"] = out["highest"] - out["lowest"]
    out["meanmed"] = out["meanest"] - out["medest"]
    return out


def _actuals(df: pd.DataFrame) -> pd.DataFrame:
    """US-firm USD EPS actuals, one per (ticker, periodicity, fiscal period): the earliest announcement; not
    winsorized."""
    pdicity = df["pdicity"].to_numpy(dtype=object)
    keep = np.isin(pdicity, ["QTR", "ANN"]) & _is(df, "measure", "EPS") & _flag(df, "usfirm") & _usd(df, "curr_act")
    df = df.loc[keep]
    out = pd.DataFrame({"ticker": df["ticker"].to_numpy(dtype=object), "pdicity": pdicity[keep],
                        "ann_day": _day(_dates(df["anndats"])), "pends_day": _day(_dates(df["pends"])),
                        "value": _num(df["value"])})
    out = out[out["ticker"].notna().to_numpy() & (out["ann_day"] >= 0).to_numpy() & (out["pends_day"] >= 0).to_numpy()
              & out["value"].notna().to_numpy()]
    out["ann_m"] = _month_of_day(out["ann_day"].to_numpy())
    out["pm"] = _month_of_day(out["pends_day"].to_numpy())
    return out.sort_values("ann_day", kind="stable").drop_duplicates(["ticker", "pdicity", "pm"])


class _Cons:
    """Consensus records as arrays, found by (ticker, month, fpi) or (ticker, month, quarterly/annual, period)."""

    def __init__(self, df: pd.DataFrame, codes: pd.Index):
        self.tc = codes.get_indexer(df["ticker"]).astype(np.int64)
        for c in ("m", "pm", "fpi", "day", "fped_day"):
            setattr(self, c, df[c].to_numpy(dtype=np.int64))
        for c in ("meanest", "stdev", "range", "meanmed", "numest", "numup", "numdown"):
            setattr(self, c, df[c].to_numpy(dtype=float))
        self.by_fpi = pd.Index((self.tc * _M + self.m) * 16 + self.fpi)
        k = self._period_key(self.tc, self.m, (self.fpi < 6).astype(np.int64), self.pm)
        order = np.lexsort((self.fpi, k))
        uniq, first = np.unique(k[order], return_index=True)
        self.by_period, self.period_rec = pd.Index(uniq), order[first]

    @staticmethod
    def _period_key(tc, m, kind, pm):
        return ((tc * _M + m) * 2 + kind) * _M + pm

    def at(self, tc, m, fpi) -> np.ndarray:
        return self.by_fpi.get_indexer(np.where(m >= 0, (tc * _M + m) * 16 + fpi, -1))

    def period(self, tc, m, kind, pm, valid) -> np.ndarray:
        q = np.where(valid & (m >= 0) & (pm >= 0), self._period_key(tc, m, kind, pm), -1)
        return _take(self.period_rec, self.by_period.get_indexer(q), -1)


class _Acts:
    """Actuals of one periodicity as arrays sorted by (ticker, fiscal period), found by (ticker, period month)."""

    def __init__(self, df: pd.DataFrame, codes: pd.Index):
        tc = codes.get_indexer(df["ticker"]).astype(np.int64)
        order = np.lexsort((df["pm"].to_numpy(), tc))
        self.tc = tc[order]
        for c in ("pm", "ann_m", "ann_day", "pends_day"):
            setattr(self, c, df[c].to_numpy(dtype=np.int64)[order])
        self.value = df["value"].to_numpy(dtype=float)[order]
        self.by_period = pd.Index(self.tc * _M + self.pm)

    def find(self, tc, pm) -> np.ndarray:
        return self.by_period.get_indexer(np.where(pm >= 0, tc * _M + pm, -1))


def _statement_rows(qa: _Acts, C: _Cons) -> tuple[np.ndarray, np.ndarray]:
    """(quarterly-actual index, statement day) per base row, sorted by (ticker, statement date). S_t is the second
    snapshot strictly between the announcement and the ticker's next one (A + 92 days if none), else the only one;
    a statement date shared by two quarters goes to the later quarter."""
    big = np.iinfo(np.int64).max
    q = C.fpi >= 6
    snaps = np.append(np.unique(C.tc[q] * _D + C.day[q]), [big, big])
    ann = qa.tc * _D + qa.ann_day
    anns = np.append(np.unique(ann), big)
    nxt = anns[np.searchsorted(anns, ann, side="right")]
    end = np.where(nxt // _D == qa.tc, nxt, ann + NEXT_ANN_DAYS)
    i = np.searchsorted(snaps, ann, side="right")
    first, second = snaps[i], snaps[i + 1]
    has = np.flatnonzero(first < end)
    key = np.where(second < end, second, first)[has]
    order = np.lexsort((qa.pm[has], key))
    has, key = has[order], key[order]
    last = np.append(key[1:] != key[:-1], True)
    return has[last], key[last] % _D


def _link(tc, day, links: pd.DataFrame, codes: pd.Index) -> np.ndarray:
    """PERMNO of the ibcrsphist link covering each row's statement date (lowest score wins), -1 if none."""
    L = pd.DataFrame({"tc": codes.get_indexer(links["ticker"]), "permno": _num(links["permno"]),
                      "s": _day(_dates(links["sdate"])), "e": _day(_dates(links["edate"])),
                      "score": _num(links["score"])})
    L = L[(L["tc"] >= 0).to_numpy() & L["permno"].notna().to_numpy()]
    L["e"] = L["e"].where(L["e"] >= 0, _D)
    L["score"] = L["score"].fillna(np.inf)
    m = pd.DataFrame({"r": np.arange(len(tc)), "tc": tc, "day": day}).merge(L, on="tc")
    m = m[((m["s"] <= m["day"]) & (m["day"] <= m["e"])).to_numpy()]
    m = m.sort_values(["r", "score", "permno"], kind="stable").drop_duplicates("r")
    out = np.full(len(tc), -1, dtype=np.int64)
    out[m["r"].to_numpy()] = m["permno"].to_numpy(dtype=np.int64)
    return out


def _common_stock(permno, day, names: pd.DataFrame) -> np.ndarray:
    """Whether msenames at the statement date has share code 10/11 and exchange code 1-3 (ZZL)."""
    N = pd.DataFrame({"permno": _num(names["permno"]), "s": _day(_dates(names["namedt"])),
                      "e": _day(_dates(names["nameendt"])), "shrcd": _num(names["shrcd"]),
                      "exchcd": _num(names["exchcd"])})
    N = N[N["permno"].notna().to_numpy()]
    N["permno"] = N["permno"].astype(np.int64)
    N["e"] = N["e"].where(N["e"] >= 0, _D)
    r = np.flatnonzero(permno >= 0)
    m = pd.DataFrame({"r": r, "permno": permno[r], "day": day[r]}).merge(N, on="permno")
    m = m[((m["s"] <= m["day"]) & (m["day"] <= m["e"])).to_numpy()]
    m = m.sort_values(["r", "s"], kind="stable").drop_duplicates("r", keep="last")
    ok = np.isin(m["shrcd"], COMMON_SHRCD) & np.isin(m["exchcd"], MAJOR_EXCHCD)
    out = np.zeros(len(permno), dtype=bool)
    out[m["r"].to_numpy()[ok]] = True
    return out


class _Crsp:
    """Monthly CRSP values as dense (PERMNO, month) arrays for the rows' PERMNOs; the extra last row and column hold
    the defaults (factor 1, value NaN) for a missing PERMNO or month. Values as stored (not winsorized); a zero price
    is missing (CRSP's no-price code). A month without a usable factor (NaN, non-positive, no msf row) is not a split:
    it carries the PERMNO's previous known factor, else its next, and a PERMNO without any gets 1 (`_factors`)."""

    def __init__(self, msf: pd.DataFrame, perms: np.ndarray):
        p = _num(msf["permno"])
        p = np.where(np.isfinite(p), p, -1).astype(np.int64)
        m = _month_of_day(_day(_dates(msf["date"])))
        ret = _num(msf["ret"])
        prc = np.abs(_num(msf["prc"]))
        prc[prc == 0] = np.nan
        mcap = prc * _num(msf["shrout"])
        i = np.minimum(np.searchsorted(perms, p), max(len(perms) - 1, 0))
        hit = np.flatnonzero((m >= 0) & (p >= 0) & (_take(perms, i, -1) == p)) if len(perms) else np.array([], int)
        self.m0 = int(m[hit].min()) if len(hit) else 0
        self.n_months = int(m[hit].max()) - self.m0 + 1 if len(hit) else 0
        shape = (len(perms) + 1, self.n_months + 1)
        pi, mi = i[hit], m[hit] - self.m0
        self.cfs, self.cfp = (self._factors(_num(msf[c])[hit], pi, mi, shape) for c in ("cfacshr", "cfacpr"))
        self.ret, self.prc, self.mcap = (np.full(shape, np.nan) for _ in range(3))
        self.ret[pi, mi], self.prc[pi, mi], self.mcap[pi, mi] = ret[hit], prc[hit], mcap[hit]

    @staticmethod
    def _factors(f: np.ndarray, pi: np.ndarray, mi: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        """A factor grid: the finite positive factors at their cells, each PERMNO's carried along its months (the
        previous known month's, else the next's, so months before its first record and after its last take its
        nearest one); 1 for a PERMNO without any and in the outside row and column."""
        a = np.full(shape, np.nan)
        ok = np.isfinite(f) & (f > 0)
        a[pi[ok], mi[ok]] = f[ok]
        a[:, :-1] = _carry_along_rows(a[:, :-1])
        a[np.isnan(a)] = 1.0
        return a

    def cell(self, a: np.ndarray, pidx: np.ndarray, m: np.ndarray) -> np.ndarray:
        mi = m - self.m0
        return a[pidx, np.where((m >= 0) & (mi >= 0) & (mi < self.n_months), mi, -1)]

    def factor(self, a: np.ndarray, pidx: np.ndarray, m: np.ndarray) -> np.ndarray:
        """A factor grid (`cfs`, `cfp`) in month m. A month before or after the grid takes the PERMNO's first or last
        grid month (its nearest known factor, as inside the grid); a missing month (-1) or PERMNO counts as 1."""
        mi = np.clip(m - self.m0, 0, max(self.n_months - 1, 0))
        return a[pidx, np.where(m >= 0, mi, -1)]


def _coverage(tc: np.ndarray, pm: np.ndarray, pos: np.ndarray) -> dict[str, np.ndarray]:
    """Table A1's coverage columns (float32 counts) of the base rows sorted by (ticker, statement date); `pm` is the
    row's fiscal-period month, `pos` its position within the ticker. A coverage run starts at the ticker's first row
    and at every row whose `pends` is not exactly 3 months after the previous row's. The gap before a run is the
    number of quarters missing between the previous row's `pends` and the run's first (the month difference in
    quarters, rounded to the nearest whole quarter, minus 1, at least 0); 0 for the ticker's first run. Breaks in
    the past year count the run starts other than the ticker's first row among its rows whose `pends` month lies in
    (t's - 12, t's], the four fiscal quarters ending at t's."""
    n = len(tc)
    idx = np.arange(n)
    first = pos == 0
    step = np.where(first, 0, pm - _take(pm, idx - 1, 0))
    start = first | (step != 3)
    gap = np.where(first, 0, np.maximum(np.rint(step / 3) - 1, 0))
    run0 = np.maximum.accumulate(np.where(start, idx, 0))  # the current run's first row
    runs = np.cumsum(start)
    breaks = (start & ~first).astype(np.int64)
    key = tc * _M + pm  # unique per base row: one actual per (ticker, fiscal period)
    order = np.argsort(key, kind="stable")
    sk, cb = key[order], np.r_[0, np.cumsum(breaks[order])]
    past_year = cb[np.searchsorted(sk, key, side="right")] - cb[np.searchsorted(sk, key - 12, side="right")]
    f32 = np.float32
    return {
        "cov_run_length": (idx - run0 + 1).astype(f32),
        "cov_gap_before": _take(gap, run0, 0).astype(f32),
        "cov_prior_runs": (runs - _take(runs, idx - pos, 0)).astype(f32),
        "cov_breaks_past_year": past_year.astype(f32),
        "cov_history_length": (pos + 1).astype(f32),
    }


def _folds(tc, in_panel, mcap, cfg: PanelConfig) -> np.ndarray:
    """Per-row fold of its firm (section A.2); firms without panel rows get -1."""
    firms, coverage = np.unique(tc[in_panel], return_counts=True)
    size = pd.Series(mcap[in_panel]).groupby(tc[in_panel]).median().reindex(firms).to_numpy()
    folds = assign_folds_stratified(coverage, size, cfg.fold_seed, cfg.holdout, cfg.n_folds)
    out = np.full(len(tc), -1, dtype=np.int64)
    i = np.searchsorted(firms, tc)
    hit = (i < len(firms)) & (_take(firms, np.minimum(i, len(firms) - 1), -1) == tc)
    out[hit] = folds[i[hit]]
    return out


# ------------------------------------------------------------------------------------------------ helpers


def _winsorize_by_month(a: np.ndarray, cols: np.ndarray, month: np.ndarray, sample: np.ndarray, lower: float,
                        upper: float, chunk: int = 64) -> None:
    """In place: clip columns `cols` of `a` (rows x columns) to their [lower, upper] quantiles within each month. The
    bounds are pandas' default (linear) quantiles over the month's `sample` rows, NaN skipped, and apply to every row
    of the month; a month (or a column within it) without sample values is left as is, and NaN stays NaN."""
    n = len(month)
    if n == 0 or len(cols) == 0:
        return
    order = np.lexsort((~sample, month))  # by month, its sample rows first
    m = month[order]
    start = np.flatnonzero(np.r_[True, m[1:] != m[:-1]])
    stop = np.r_[start[1:], n]
    n_sample = np.add.reduceat(sample[order].astype(np.int64), start)
    blocks = [(s, s + k, e) for s, k, e in zip(start, n_sample, stop) if k > 0]
    for c in range(0, len(cols), chunk):
        cc = cols[c:c + chunk]
        A = np.empty((n, len(cc)), dtype=a.dtype, order="F")  # the chunk's columns, rows in month order
        for jj, j in enumerate(cc):  # column by column: contiguous gathers and scatters
            np.take(a[:, j], order, out=A[:, jj])
        for s, k, e in blocks:
            lo, hi = _linear_quantiles(A[s:k], lower, upper)
            B = A[s:e]  # a view: the month's rows
            np.copyto(B, lo, casting="same_kind", where=B < lo)
            np.copyto(B, hi, casting="same_kind", where=B > hi)
        for jj, j in enumerate(cc):
            a[order, j] = A[:, jj]


def _linear_quantiles(block: np.ndarray, *qs: float) -> list[np.ndarray]:
    """Per-column quantiles of `block` (rows x columns) by linear interpolation, NaN skipped (pandas' default); NaN
    for a column without values."""
    s = np.sort(block, axis=0).astype(np.float64)  # NaN sorts last
    k = len(s) - np.isnan(s).sum(axis=0)
    top = np.maximum(k - 1, 0)
    j = np.arange(s.shape[1])
    out = []
    for q in qs:
        pos = q * top
        i = np.floor(pos).astype(np.int64)
        lo, hi = s[i, j], s[np.minimum(i + 1, top), j]
        out.append(lo + (hi - lo) * (pos - i))
    return out


def _quintile(x: np.ndarray) -> np.ndarray:
    """Quintile (0-4) of rank(method="first"); missing values rank lowest."""
    if len(x) < 2:
        return np.zeros(len(x), dtype=np.int64)
    ranks = pd.Series(x).rank(method="first", na_option="top")
    return np.asarray(pd.qcut(ranks, 5, labels=False), dtype=np.int64)


def _rows_index(tc, pm) -> pd.Index:
    return pd.Index(tc * _M + pm)


def _carry_along_rows(a: np.ndarray) -> np.ndarray:
    """Each row's NaN cells take the row's previous non-NaN value, else its next; NaN where the row has none."""
    w = a.shape[1]
    cols = np.arange(w, dtype=np.int32)
    known = ~np.isnan(a)
    prev = np.maximum.accumulate(np.where(known, cols, -1), axis=1)  # last known column at or before, -1 if none
    nxt = np.minimum.accumulate(np.where(known, cols, w)[:, ::-1], axis=1)[:, ::-1]  # first at or after, w if none
    j = np.where(prev >= 0, prev, nxt)
    return np.where(j < w, np.take_along_axis(a, np.minimum(j, w - 1), axis=1), np.nan)


def _take(a: np.ndarray, i: np.ndarray, fill=np.nan) -> np.ndarray:
    """a[i], `fill` where i < 0."""
    if len(a) == 0:
        return np.full(len(i), fill)
    return np.where(i >= 0, a[i], fill)


def _num(s: pd.Series) -> np.ndarray:
    return pd.to_numeric(s, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _is(df: pd.DataFrame, col: str, value: str) -> np.ndarray:
    return (df[col] == value).to_numpy(dtype=bool) if col in df else np.ones(len(df), dtype=bool)


def _flag(df: pd.DataFrame, col: str) -> np.ndarray:
    return _num(df[col]) == 1 if col in df else np.ones(len(df), dtype=bool)


def _usd(df: pd.DataFrame, col: str) -> np.ndarray:
    """USD or not recorded."""
    if col not in df:
        return np.ones(len(df), dtype=bool)
    return ((df[col] == "USD") | df[col].isna()).to_numpy(dtype=bool)


def _dates(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, format="ISO8601", errors="coerce")


def _day(d) -> np.ndarray:
    """Days since 1900-01-01; -1 for a missing date."""
    a = np.asarray(d)
    days = a.astype("datetime64[D]").astype(np.int64) + _EPOCH_D
    return np.where(np.isnat(a), -1, days)


def _day_of(s: str) -> int:
    return int(_day(np.array([pd.Timestamp(s).to_datetime64()]))[0])


def _month_of_day(day: np.ndarray) -> np.ndarray:
    """Months since 1900-01 of a day number; -1 for -1."""
    d = np.where(day >= 0, day - _EPOCH_D, 0).astype("datetime64[D]")
    return np.where(day >= 0, d.astype("datetime64[M]").astype(np.int64) + _EPOCH_M, -1)


def _from_day(day: np.ndarray) -> np.ndarray:
    nat = np.iinfo(np.int64).min
    return np.where(day >= 0, day - _EPOCH_D, nat).astype("datetime64[D]").astype("datetime64[us]")
