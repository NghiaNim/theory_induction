"""Hand-built raw WRDS tables for the panel-build evals (tests/test_panel.py).

The tables look as pulled by scripts/wrds_pull.py: WRDS column names, every date as 'YYYY-MM-DD' text, unadjusted
per-share values (on the share basis of the date they were recorded). The formulas below give each value on the
final share basis (after any split); on the basis of a row whose statement date falls in month m, a value is the
formula times cfac(ticker, m).

World: consensus snapshots on the 15th of each month 2015-01..2018-12; calendar fiscal quarters, each announced on
the 25th of the month after it ends (2014Q1..2018Q4); fiscal year = calendar year, its annual actual announced
together with Q4. FPI at a snapshot: 6..9 = the first four quarters not yet announced, 1..2 = the first two fiscal
years not yet announced. So a quarter's statement date is the 15th of the second month after its announcement.

  AAA  permno 10001, common (shrcd 11, NYSE), no split; also linked to permno 99999 at a worse score (4)
  BBB  permno 10002, common, 2-for-1 split effective 2017-07 (cfacshr = cfacpr = 2 through 2017-06, 1 after)
  CCC  permno 10003, shrcd 12 (not common stock): base rows, never in the panel
  DDD  permno 10004, common, snapshots missing in 2016-05/06 (one snapshot in the Q1-2016 window) and in
       2016-08/09/10 (none in the Q2-2016 window, so no row for Q2 2016)
  F000..  filler tickers like AAA (common, no split, base 1.0 + 0.001 i, permno 20000 + i): a cross-section
          of panel rows in every statement month, for the winsorization evals

Noise the build must filter out: AAA consensus rows with measure 'SAL' (meanest 999) and with usfirm 0
(meanest 555), and a second AAA actual for 2016Q2 announced later (value 777).
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

BASE = {"AAA": 1.00, "BBB": 2.00, "CCC": 0.50, "DDD": 1.50}
PERMNO = {"AAA": 10001, "BBB": 10002, "CCC": 10003, "DDD": 10004}
BAD_LINK_PERMNO = 99999
FILLER_PERMNO = 20000  # filler F<i> gets permno 20000 + i
SNAP_MONTHS = pd.period_range("2015-01", "2018-12", freq="M")
CRSP_MONTHS = pd.period_range("2013-01", "2018-12", freq="M")
QUARTERS = pd.period_range("2014Q1", "2018Q4", freq="Q")  # announced quarters
TARGET_QUARTERS = pd.period_range("2014Q1", "2019Q4", freq="Q")  # quarters the consensus can target
YEARS = range(2014, 2019)  # announced fiscal years
TARGET_YEARS = range(2014, 2021)
DDD_MISSING = {pd.Period(m, "M") for m in ("2016-05", "2016-06", "2016-08", "2016-09", "2016-10")}
SPLIT_LAST_PRE_MONTH = pd.Period("2017-06", "M")
OUTLIER = ("AAA", pd.Period("2016-09", "M"), 100.0)  # (ticker, snapshot month, raw fpi-6 meanest) when outlier=True


def P(s: str) -> pd.Period:
    """'2016Q2' -> quarter period, '2016-09' -> month period."""
    return pd.Period(s, "Q" if "Q" in s else "M")


def mi(m: pd.Period) -> int:
    return (m.year - 2014) * 12 + m.month


def qi(p: pd.Period) -> int:
    return (p.year - 2014) * 4 + p.quarter


# ------------------------------------------------------------- values on the final share basis


def cons_q(tk: str, m: str | pd.Period, p: str | pd.Period) -> float:
    """Quarterly consensus meanest at the month-m snapshot for target quarter p."""
    m, p = _m(m), _q(p)
    return _base(tk) + 0.01 * qi(p) + 0.001 * mi(m)


def cons_a(tk: str, m: str | pd.Period, fy: int) -> float:
    """Annual consensus meanest at the month-m snapshot for fiscal year fy."""
    return 4 * _base(tk) + 0.1 * (fy - 2014) + 0.004 * mi(_m(m))


def stdev(m) -> float:
    return 0.05 + 0.001 * mi(_m(m))


RANGE, MEANMED = 0.07, 0.002  # highest - lowest = 0.03 + 0.04; meanest - medest


def numest(m) -> int:
    return 3 + mi(_m(m)) % 4


def numup(m) -> int:
    return 1 + mi(_m(m)) % 3


def numdown(m) -> int:
    return mi(_m(m)) % 2


def eps_q(tk: str, p) -> float:
    return _base(tk) + 0.1 * ((qi(_q(p)) * 7) % 5) - 0.15


def eps_a(tk: str, fy: int) -> float:
    return sum(eps_q(tk, pd.Period(f"{fy}Q{k}", "Q")) for k in range(1, 5))


def ret(tk: str, m) -> float:
    return 0.01 * ((mi(_m(m)) * 3) % 7) - 0.03 + 0.001 * _base(tk)


def price(tk: str, m) -> float:
    return 20.0 + mi(_m(m)) + _base(tk)


def cfac(tk: str, m) -> float:
    return 2.0 if tk == "BBB" and _m(m) <= SPLIT_LAST_PRE_MONTH else 1.0


# ------------------------------------------------------------- calendar


def ann_date(p) -> date:
    m = _q(p).asfreq("M", how="end") + 1
    return date(m.year, m.month, 25)


def ann_date_fy(fy: int) -> date:
    return date(fy + 1, 1, 25)


def snap_date(m) -> date:
    m = _m(m)
    return date(m.year, m.month, 15)


def quarter_end(p) -> str:
    return _q(p).end_time.strftime("%Y-%m-%d")


def year_end(fy: int) -> str:
    return f"{fy}-12-31"


def fpi_targets(d: date) -> tuple[list[pd.Period], list[int]]:
    """(quarters for fpi 6..9, fiscal years for fpi 1..2) at a snapshot on date d."""
    qs = [p for p in TARGET_QUARTERS if ann_date(p) > d][:4]
    ys = [fy for fy in TARGET_YEARS if ann_date_fy(fy) > d][:2]
    return qs, ys


# ------------------------------------------------------------- tables


def make_raw(fillers: int = 0, outlier: bool = False) -> dict[str, pd.DataFrame]:
    """The five raw tables the panel build reads, keyed by WRDS table name."""
    tickers = list(BASE) + [f"F{i:03d}" for i in range(fillers)]
    permnos = PERMNO | {tk: FILLER_PERMNO + int(tk[1:]) for tk in tickers if tk not in BASE}
    return {
        "ibes.statsumu_epsus": _statsum(tickers, outlier),
        "ibes.actu_epsus": _actuals(tickers),
        "crsp.msf": _msf(permnos),
        "crsp.msenames": _msenames(permnos),
        "wrdsapps_link_crsp_ibes.ibcrsphist": _links(permnos),
    }


def _statsum(tickers: list[str], outlier: bool) -> pd.DataFrame:
    rows = []
    for tk in tickers:
        for m in SNAP_MONTHS:
            if tk == "DDD" and m in DDD_MISSING:
                continue
            d = snap_date(m)
            k = cfac(tk, m) if tk in BASE else 1.0
            qs, ys = fpi_targets(d)
            for fpi, p in zip(("6", "7", "8", "9"), qs):
                mean = cons_q(tk, m, p)
                if outlier and fpi == "6" and (tk, m) == OUTLIER[:2]:
                    rows.append(_cons_row(tk, d, "QTR", fpi, quarter_end(p), m, k, raw_mean=OUTLIER[2]))
                else:
                    rows.append(_cons_row(tk, d, "QTR", fpi, quarter_end(p), m, k, mean=mean))
                if tk == "AAA" and fpi == "6":
                    rows.append(_cons_row(tk, d, "QTR", fpi, quarter_end(p), m, 1.0, raw_mean=999.0, measure="SAL"))
                    rows.append(_cons_row(tk, d, "QTR", fpi, quarter_end(p), m, 1.0, raw_mean=555.0, usfirm=0.0))
            for fpi, fy in zip(("1", "2"), ys):
                rows.append(_cons_row(tk, d, "ANN", fpi, year_end(fy), m, k, mean=cons_a(tk, m, fy)))
    return pd.DataFrame(rows)


def _cons_row(tk, d, fiscalp, fpi, fpedats, m, k, mean=None, raw_mean=None, measure="EPS", usfirm=1.0) -> dict:
    """One statsumu_epsus row; `mean` on the final basis (scaled by k = cfac) or `raw_mean` as stored."""
    raw = raw_mean if raw_mean is not None else mean * k
    return {
        "ticker": tk, "cusip": "00000000", "oftic": tk, "cname": f"{tk} CORP", "statpers": d.isoformat(),
        "measure": measure, "fiscalp": fiscalp, "fpi": fpi, "estflag": "P", "curcode": "USD",
        "numest": float(numest(m)), "numup": float(numup(m)), "numdown": float(numdown(m)),
        "medest": raw - MEANMED * k, "meanest": raw, "stdev": stdev(m) * k,
        "highest": raw + 0.03 * k, "lowest": raw - 0.04 * k, "usfirm": usfirm, "fpedats": fpedats,
        "actual": np.nan, "anndats_act": None, "anntims_act": None, "curr_act": "USD",
    }


def _actuals(tickers: list[str]) -> pd.DataFrame:
    rows = []
    for tk in tickers:
        for p in QUARTERS:
            a = ann_date(p)
            rows.append(_act_row(tk, a, eps_q(tk, p) * cfac(tk, P(a.strftime("%Y-%m"))), quarter_end(p), "QTR"))
        for fy in YEARS:
            a = ann_date_fy(fy)
            rows.append(_act_row(tk, a, eps_a(tk, fy) * cfac(tk, P(a.strftime("%Y-%m"))), year_end(fy), "ANN"))
    rows.append(_act_row("AAA", date(2016, 8, 10), 777.0, quarter_end("2016Q2"), "QTR"))  # later duplicate
    return pd.DataFrame(rows)


def _act_row(tk, a: date, value: float, pends: str, pdicity: str) -> dict:
    return {
        "ticker": tk, "cusip": "00000000", "oftic": tk, "cname": f"{tk} CORP", "actdats": a.isoformat(),
        "acttims": 0.0, "anndats": a.isoformat(), "anntims": 0.0, "value": value, "pends": pends,
        "pdicity": pdicity, "measure": "EPS", "curr_act": "USD", "usfirm": 1.0,
    }


def _msf(permnos: dict[str, int]) -> pd.DataFrame:
    rows = []
    for tk, permno in list(permnos.items()) + [("AAA_BAD", BAD_LINK_PERMNO)]:
        for m in CRSP_MONTHS:
            if tk == "AAA_BAD":
                r, p, k = 0.5, 999.0, 1.0
            else:
                r, p, k = ret(tk, m), price(tk, m), cfac(tk, m)
            sign = -1.0 if mi(m) % 2 == 0 else 1.0  # CRSP marks bid/ask midpoints with a negative price
            rows.append({
                "permno": permno, "date": m.end_time.strftime("%Y-%m-%d"), "ret": r, "prc": sign * p * k,
                "shrout": 1000.0 / k, "cfacpr": k, "cfacshr": k,
            })
    return pd.DataFrame(rows)


def _msenames(permnos: dict[str, int]) -> pd.DataFrame:
    rows = []
    for tk, permno in list(permnos.items()) + [("AAA_BAD", BAD_LINK_PERMNO)]:
        rows.append({"permno": permno, "namedt": "2000-01-01", "nameendt": "2030-12-31",
                     "shrcd": 12.0 if tk == "CCC" else 11.0, "exchcd": 1.0, "ticker": tk[:3]})
    return pd.DataFrame(rows)


def _links(permnos: dict[str, int]) -> pd.DataFrame:
    rows = [{"ticker": tk, "permno": float(permno), "ncusip": "00000000", "sdate": "2000-01-01",
             "edate": "2030-12-31", "score": 1.0} for tk, permno in permnos.items()]
    rows.append({"ticker": "AAA", "permno": float(BAD_LINK_PERMNO), "ncusip": "00000000", "sdate": "2000-01-01",
                 "edate": "2030-12-31", "score": 4.0})
    return pd.DataFrame(rows)


def _base(tk: str) -> float:
    return BASE[tk] if tk in BASE else 1.0 + 0.001 * int(tk[1:])


def _m(m) -> pd.Period:
    return m if isinstance(m, pd.Period) else pd.Period(m, "M")


def _q(p) -> pd.Period:
    return p if isinstance(p, pd.Period) else pd.Period(p, "Q")
