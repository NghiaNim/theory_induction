"""Fundamentals features from the WRDS firm-ratio suite (stage 2 of the real-data pipeline design)."""
import numpy as np
import pandas as pd

from theory_induction.fundamentals import FR_EXCLUDE, build_fundamentals

MONTHS = pd.period_range("2016-01", "2017-12", freq="M")


def mi(m: pd.Period) -> int:
    return (m.year - 2014) * 12 + m.month


def firm_ratio(permnos=(1, 2), extra_permnos: int = 0) -> pd.DataFrame:
    """As pulled: lower-case WRDS names, text dates, identifiers and a forward-PEG column that must be dropped."""
    rows = []
    for p in list(permnos) + list(range(100, 100 + extra_permnos)):
        for m in MONTHS:
            rows.append({
                "gvkey": "001000", "permno": float(p), "adate": "2015-12-31", "qdate": "2016-03-31",
                "public_date": m.end_time.strftime("%Y-%m-%d"), "bm": 0.1 * mi(m) + p,
                "roa": 0.01 * p + 0.001 * mi(m), "peg_1yrforward": 9.0, "peg_ltgforward": 9.0,
                "ticker": "TCK", "cusip": "00000000",
            })
    return pd.DataFrame(rows)


def test_ratios_are_read_at_monthly_lags_before_the_statement():
    rows = pd.DataFrame({"permno": [1, 2, 3], "stmt": pd.to_datetime(["2017-09-15", "2016-06-15", "2017-09-15"])},
                        index=[10, 11, 12])
    out = build_fundamentals(firm_ratio(), rows, winsor=None)
    assert list(out.index) == [10, 11, 12]
    assert np.isclose(out.loc[10, "fr_bm_b1mo"], 0.1 * mi(pd.Period("2017-08", "M")) + 1)
    assert np.isclose(out.loc[10, "fr_bm_b12mo"], 0.1 * mi(pd.Period("2016-09", "M")) + 1)
    assert np.isclose(out.loc[11, "fr_roa_b3mo"], 0.02 + 0.001 * mi(pd.Period("2016-03", "M")))
    assert np.isnan(out.loc[11, "fr_bm_b12mo"])  # 2015-06: before the ratios start
    assert out.loc[12].isna().all()  # no ratios for permno 3


def test_identifiers_and_forward_peg_are_excluded_and_columns_named_by_lag():
    rows = pd.DataFrame({"permno": [1], "stmt": pd.to_datetime(["2017-09-15"])})
    out = build_fundamentals(firm_ratio(), rows, winsor=None)
    assert sorted(out.columns) == sorted(f"fr_{r}_b{n}mo" for r in ("bm", "roa") for n in range(1, 13))  # Table A1: 12 months
    assert {"peg_1yrforward", "peg_ltgforward", "permno", "public_date"} <= set(FR_EXCLUDE)
    assert all(out[c].dtype == np.float32 for c in out.columns)


def test_ratios_are_winsorized_within_month():
    fr = firm_ratio(permnos=(1,), extra_permnos=99)
    fr.loc[(fr["permno"] == 1) & (fr["public_date"] == "2017-08-31"), "roa"] = 50.0
    rows = pd.DataFrame({"permno": [1], "stmt": pd.to_datetime(["2017-09-15"])})
    out = build_fundamentals(fr, rows)
    cap = fr.loc[fr["public_date"] == "2017-08-31", "roa"].quantile(0.99)
    assert np.isclose(out.loc[0, "fr_roa_b1mo"], cap, atol=1e-5)
