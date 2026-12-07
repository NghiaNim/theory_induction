"""Panel build (stage 1 of docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md) on hand-built raw tables.

Expected values come from tests/raw_fixture.py's formulas (final share basis) times cfac(row's statement month).
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from raw_fixture import (
    MEANMED, RANGE, P, cons_a, cons_q, eps_a, eps_q, make_raw, numdown, numest, numup, price, ret, stdev,
)
from theory_induction.panel import (
    RAW_TABLES, PanelConfig, assign_folds_stratified, build_panel, panel_summary, read_raw, winsorize_by,
)
from theory_induction.vocab import quarterly_vocabulary

REPO = Path(__file__).resolve().parents[1]
NO_WINSOR = PanelConfig(winsor=None)


@pytest.fixture(scope="module")
def panel():
    return build_panel(make_raw(), NO_WINSOR)


def row(panel, tk, q):
    """The one base row of ticker `tk` for fiscal quarter `q` ('2017Q2')."""
    hit = panel[(panel["ticker"] == tk) & (panel["pends"] == P(q).end_time.normalize())]
    assert len(hit) == 1, f"{tk} {q}: {len(hit)} rows"
    return hit.iloc[0]


def close(a, b):
    return bool(np.isclose(float(a), float(b), rtol=0, atol=1e-5))


# ------------------------------------------------------------- rows and statement dates (fn 3)


def test_statement_date_is_the_second_snapshot_after_the_announcement(panel):
    assert row(panel, "AAA", "2016Q2")["stmt"] == pd.Timestamp("2016-09-15")
    assert row(panel, "AAA", "2015Q4")["stmt"] == pd.Timestamp("2016-03-15")


def test_statement_date_falls_back_to_the_only_snapshot_and_skips_empty_windows(panel):
    assert row(panel, "DDD", "2016Q1")["stmt"] == pd.Timestamp("2016-07-15")  # only Jul 15 in the window
    assert not ((panel["ticker"] == "DDD") & (panel["pends"] == pd.Timestamp("2016-06-30"))).any()
    assert row(panel, "DDD", "2016Q3")["stmt"] == pd.Timestamp("2016-12-15")
    assert row(panel, "AAA", "2014Q3")["stmt"] == pd.Timestamp("2015-01-15")  # first snapshot of the data
    assert not ((panel["ticker"] == "AAA") & (panel["pends"] == pd.Timestamp("2018-12-31"))).any()


def test_rows_are_ordered_by_statement_date_within_ticker(panel):
    for _, g in panel.groupby("ticker"):
        assert g["stmt"].is_monotonic_increasing


# ------------------------------------------------------------- target


def test_target_revision_and_outcomes(panel):
    r = row(panel, "AAA", "2017Q2")
    assert r["target_pends"] == pd.Timestamp("2017-09-30")
    assert close(r["F_t"], cons_q("AAA", "2017-09", "2017Q3"))
    assert close(r["F_prev"], cons_q("AAA", "2017-06", "2017Q3"))
    assert close(r["dF"], r["F_t"] - r["F_prev"])
    assert close(r["dF"], 0.003)
    assert close(r["Y_next"], eps_q("AAA", "2017Q3"))
    assert close(r["Y_next2"], eps_q("AAA", "2017Q4"))
    assert close(r["Y_next3"], eps_q("AAA", "2018Q1"))
    assert close(r["numest_t"], numest("2017-09"))


def test_prior_consensus_is_matched_on_the_target_period_across_a_gap(panel):
    # DDD has no 2016Q2 row, so the previous statement date is Jul 15 2016, where Q4 2016 is fpi 8, not 7.
    r = row(panel, "DDD", "2016Q3")
    assert close(r["F_prev"], cons_q("DDD", "2016-07", "2016Q4"))
    assert close(r["dF"], cons_q("DDD", "2016-12", "2016Q4") - cons_q("DDD", "2016-07", "2016Q4"))
    assert close(r["Fq2_b1qtr"], cons_q("DDD", "2016-07", "2016Q3"))  # rolling column: fpi 7 at that row


def test_last_rows_lack_unrealized_outcomes(panel):
    r = row(panel, "AAA", "2018Q3")
    assert close(r["Y_next"], eps_q("AAA", "2018Q4"))
    assert np.isnan(r["Y_next2"]) and np.isnan(r["Y_next3"])


# ------------------------------------------------------------- share basis


def test_rows_carry_their_share_factor_and_target_periods(panel):
    """Stage 2 puts lagged values (yhat) on a row's basis with cfacshr and matches targets on target_pends{,2,3}."""
    assert row(panel, "BBB", "2017Q1")["cfacshr"] == 2.0
    assert row(panel, "BBB", "2017Q2")["cfacshr"] == 1.0
    assert (panel.loc[panel["ticker"] == "AAA", "cfacshr"] == 1.0).all()
    r = row(panel, "AAA", "2017Q2")
    assert r["target_pends2"] == pd.Timestamp("2017-12-31")
    assert r["target_pends3"] == pd.Timestamp("2018-03-31")


def test_a_split_puts_every_value_on_the_rows_basis(panel):
    post = row(panel, "BBB", "2017Q2")  # statement Sep 2017 (after the split); previous one Jun 2017 (before)
    assert close(post["F_prev"], cons_q("BBB", "2017-06", "2017Q3"))
    assert close(post["dF"], 0.003)
    assert close(post["EPS_quarter_b1qtr"], eps_q("BBB", "2017Q1"))
    assert close(post["prc_t_b3mo"], price("BBB", "2017-06"))
    assert close(post["fe_q_b1qtr"], eps_q("BBB", "2017Q2") - cons_q("BBB", "2017-06", "2017Q2"))
    assert close(post["F_aq_q2_b0mo"], cons_q("BBB", "2017-06", "2017Q3"))
    assert close(post["range_aq_q1_b0mo"], RANGE)
    pre = row(panel, "BBB", "2017Q1")  # statement Jun 2017: everything on the pre-split basis (x2)
    assert close(pre["F_t"], 2 * cons_q("BBB", "2017-06", "2017Q2"))
    assert close(pre["dF"], 2 * 0.003)
    assert close(pre["Y_next"], 2 * eps_q("BBB", "2017Q2"))  # announced Jul 2017, after the split
    assert close(pre["Y_next2"], 2 * eps_q("BBB", "2017Q3"))
    assert close(pre["ret_t_b1mo"], ret("BBB", "2017-05"))  # returns carry no share basis


@pytest.mark.parametrize("how", ["nan", "absent"])
def test_a_missing_crsp_factor_month_carries_the_permnos_factor(how):
    """A month without a usable CRSP factor (NaN, or no msf row) is not a split: it takes the PERMNO's previous known
    factor (else the next), not 1. Counting it as 1 multiplied values by spurious factors on real data (FIRE sd 89.5
    on rows with a basis change vs 0.23 elsewhere; docs/replication/decisions.md)."""
    raw = make_raw()
    msf = raw["crsp.msf"]
    hole = (msf["permno"] == 10002) & (msf["date"] == "2017-06-30")
    assert hole.sum() == 1
    if how == "nan":
        msf.loc[hole, ["cfacshr", "cfacpr"]] = np.nan
    else:
        msf = msf[~hole].reset_index(drop=True)
    raw["crsp.msf"] = msf
    p = build_panel(raw, NO_WINSOR)
    post = row(p, "BBB", "2017Q2")  # statement Sep 2017; previous statement Jun 2017 (the hole, pre-split)
    assert close(post["F_prev"], cons_q("BBB", "2017-06", "2017Q3"))
    assert close(post["dF"], 0.003)
    pre = row(p, "BBB", "2017Q1")  # statement Jun 2017: the carried pre-split factor 2
    assert pre["cfacshr"] == 2.0
    assert close(pre["F_t"], 2 * cons_q("BBB", "2017-06", "2017Q2"))


def test_an_unlinked_row_has_an_unknown_share_factor():
    """A base row with no PERMNO link at its statement date has an unknown share factor (NaN), not 1, so stage 2
    carries the ticker's nearest known factor across it instead of reading a split (decisions.md, 2026-12-06)."""
    raw = make_raw()
    links = raw["wrdsapps_link_crsp_ibes.ibcrsphist"]
    links.loc[links["ticker"] == "BBB", "edate"] = "2017-08-31"  # BBB's Sep 2017 statement is unlinked
    p = build_panel(raw, NO_WINSOR)
    assert np.isnan(row(p, "BBB", "2017Q2")["cfacshr"])
    assert row(p, "BBB", "2017Q1")["cfacshr"] == 2.0


# ------------------------------------------------------------- rolling quarter clock


def test_rolling_quarter_columns(panel):
    r = row(panel, "AAA", "2017Q2")
    assert close(r["Fq1_b1qtr"], cons_q("AAA", "2017-06", "2017Q2"))
    assert close(r["Fq2_b1qtr"], r["F_prev"])
    assert close(r["Fq3_b2qtr"], cons_q("AAA", "2017-03", "2017Q3"))
    assert close(r["forecast_revision_q_b1qtr"], row(panel, "AAA", "2017Q1")["dF"])
    assert close(r["forecast_revision_q_b3qtr"], row(panel, "AAA", "2016Q3")["dF"])
    assert close(r["EPS_quarter_b0qtr"], eps_q("AAA", "2017Q2"))
    assert close(r["EPS_quarter_b11qtr"], eps_q("AAA", "2014Q3"))  # AAA's first row
    assert np.isnan(r["EPS_quarter_b12qtr"])
    assert close(r["fe_q_b1qtr"], eps_q("AAA", "2017Q2") - cons_q("AAA", "2017-06", "2017Q2"))
    assert close(r["fe_q_b2qtr"], eps_q("AAA", "2017Q1") - cons_q("AAA", "2017-03", "2017Q1"))


def test_year_over_year_quarterly_eps(panel):
    r = row(panel, "AAA", "2017Q2")
    assert close(r["EPS_quarter_b1yr"], eps_q("AAA", "2016Q2"))
    assert close(r["EPS_quarter_b3yr"], eps_q("AAA", "2014Q2"))  # announced, though it has no row
    assert np.isnan(r["EPS_quarter_b4yr"])


def test_earliest_actual_wins_and_other_measures_are_ignored(panel):
    assert close(row(panel, "AAA", "2016Q2")["EPS_quarter_b0qtr"], eps_q("AAA", "2016Q2"))
    assert panel.loc[panel["ticker"] == "AAA", "F_t"].max() < 10  # no 'SAL' (999) or usfirm-0 (555) rows


# ------------------------------------------------------------- annual clock


def test_annual_clock_from_the_latest_fiscal_year_report_rows(panel):
    r = row(panel, "AAA", "2017Q2")  # year slots: the 2016Q4, 2015Q4, 2014Q4 rows
    assert close(r["Fy1_b1yr"], cons_a("AAA", "2017-03", 2017))
    assert close(r["Fy2_b1yr"], cons_a("AAA", "2017-03", 2018))
    assert close(r["Fy1_b2yr"], cons_a("AAA", "2016-03", 2016))
    assert close(r["EPS_annual_b0yr"], eps_a("AAA", 2016))
    assert close(r["EPS_annual_b1yr"], eps_a("AAA", 2015))
    assert close(r["fe_y_b1yr"], eps_a("AAA", 2016) - cons_a("AAA", "2016-03", 2016))
    assert close(r["fe_y_b2yr"], eps_a("AAA", 2015) - cons_a("AAA", "2015-03", 2015))
    assert np.isnan(r["fe_y_b3yr"])
    assert close(r["forecast_revision_y_b1yr"], cons_a("AAA", "2017-03", 2017) - cons_a("AAA", "2016-03", 2017))


def test_a_fiscal_year_report_row_counts_only_earlier_slots(panel):
    r = row(panel, "AAA", "2016Q4")  # itself a report row (FY2016 announced Jan 25 2017)
    assert close(r["Fy1_b1yr"], cons_a("AAA", "2016-03", 2016))
    assert close(r["EPS_annual_b0yr"], eps_a("AAA", 2016))
    assert close(r["fe_y_b1yr"], eps_a("AAA", 2016) - cons_a("AAA", "2016-03", 2016))


# ------------------------------------------------------------- fixed-target monthly (anchor = previous statement)


def test_fixed_target_monthly_columns(panel):
    r = row(panel, "AAA", "2017Q2")  # anchor Jun 15 2017: q1 = 2017Q2, q2 = 2017Q3, q3 = 2017Q4, y1 = 2017
    assert close(r["F_aq_q2_b0mo"], r["F_prev"])
    assert close(r["F_aq_q1_b3mo"], cons_q("AAA", "2017-03", "2017Q2"))
    assert close(r["F_aq_y1_b2mo"], cons_a("AAA", "2017-04", 2017))
    assert close(r["drev_aq_q2_b0mo"], 0.001)
    assert close(r["drev_aq_y1_b4mo"], 0.004)
    assert np.isnan(r["F_aq_q3_b12mo"])  # Q4 2017 was not yet among fpi 6-9 in Jun 2016
    assert close(r["stdev_aq_q1_b0mo"], stdev("2017-06"))
    assert close(r["range_aq_q1_b0mo"], RANGE)
    assert close(r["meanmed_aq_q2_b5mo"], MEANMED)
    assert close(r["numest_aq_y2_b1mo"], numest("2017-05"))
    assert close(r["numup_aq_q3_b2mo"], numup("2017-04"))
    assert close(r["numdown_aq_q1_b1mo"], numdown("2017-05"))


# ------------------------------------------------------------- market


def test_market_columns_stop_the_month_before_the_statement(panel):
    r = row(panel, "AAA", "2017Q2")  # statement Sep 2017
    assert close(r["ret_t_b1mo"], ret("AAA", "2017-08"))
    assert close(r["ret_t_b12mo"], ret("AAA", "2016-09"))
    assert close(r["prc_t_b1mo"], price("AAA", "2017-08"))  # stored negative (bid/ask midpoint)
    assert close(r["prc_t_b2mo"], price("AAA", "2017-07"))


# ------------------------------------------------------------- coverage (Table A1, 5 lagless columns)


def test_coverage_runs_gaps_and_breaks(panel):
    # DDD has no 2016Q2 row (no snapshot in its window): rows 2014Q3..2016Q1 form run 1, 2016Q3..2018Q3 run 2.
    r = row(panel, "DDD", "2016Q1")
    assert (r["cov_run_length"], r["cov_gap_before"], r["cov_prior_runs"]) == (7, 0, 0)
    assert r["cov_history_length"] == 7
    r = row(panel, "DDD", "2016Q3")
    assert (r["cov_run_length"], r["cov_gap_before"], r["cov_prior_runs"]) == (1, 1, 1)
    assert r["cov_breaks_past_year"] == 1 and r["cov_history_length"] == 8
    r = row(panel, "DDD", "2017Q2")  # pends 2017Q2: past four quarters 2016Q3..2017Q2 hold the 2016Q3 break
    assert (r["cov_run_length"], r["cov_breaks_past_year"]) == (4, 1)
    r = row(panel, "DDD", "2017Q3")
    assert r["cov_breaks_past_year"] == 0
    a = row(panel, "AAA", "2017Q2")
    assert (a["cov_run_length"], a["cov_gap_before"], a["cov_prior_runs"], a["cov_breaks_past_year"]) == (12, 0, 0, 0)
    assert a["cov_history_length"] == 12
    for c in ("cov_run_length", "cov_gap_before", "cov_prior_runs", "cov_breaks_past_year", "cov_history_length"):
        assert panel[c].dtype == np.float32


# ------------------------------------------------------------- sample, link, columns


def test_sample_membership(panel):
    in_panel = panel[panel["in_panel"]]
    assert set(in_panel["ticker"]) == {"AAA", "BBB", "DDD"}  # CCC is shrcd 12
    assert (panel["ticker"] == "CCC").sum() == 17  # but keeps its base rows
    assert in_panel.groupby("ticker").size().to_dict() == {"AAA": 17, "BBB": 17, "DDD": 16}
    assert in_panel["F_t"].notna().all() and in_panel["Y_next"].notna().all()


def test_lowest_score_link_wins(panel):
    assert (panel.loc[panel["ticker"] == "AAA", "permno"] == 10001).all()


def test_sample_window_keeps_lags_from_before_its_start():
    p = build_panel(make_raw(), PanelConfig(start="2016-01-01", end="2017-12-31", winsor=None))
    aaa = p[(p["ticker"] == "AAA") & p["in_panel"]]
    assert aaa["stmt"].min() == pd.Timestamp("2016-03-15") and aaa["stmt"].max() == pd.Timestamp("2017-12-15")
    r = row(p, "AAA", "2016Q1")
    assert close(r["Fq1_b4qtr"], cons_q("AAA", "2015-06", "2015Q2"))


def test_every_non_machine_vocabulary_column_is_built(panel):
    v = quarterly_vocabulary()
    wanted = [c for c in v.columns if not c.startswith(("yhat_", "theory_"))]
    assert len(wanted) == 661
    missing = [c for c in wanted if c not in panel.columns]
    assert not missing, missing[:10]
    assert all(panel[c].dtype == np.float32 for c in wanted)
    for c in ("ticker", "permno", "pends", "anndats", "stmt", "target_pends", "in_panel", "fold", "F_t", "F_prev",
              "dF", "Y_next", "Y_next2", "Y_next3", "numest_t", "mcap"):
        assert c in panel.columns, c


# ------------------------------------------------------------- winsorization (Table A2 notes)


def test_winsorize_by_clips_within_each_group():
    values = pd.Series([0.0, 1, 2, 3, 100, 10, 11, 12, 13, 14])
    groups = pd.Series(["a"] * 5 + ["b"] * 5)
    out = winsorize_by(values, groups, 0.1, 0.9)
    a, b = values[:5], values[5:]
    assert np.allclose(out[:5], a.clip(a.quantile(0.1), a.quantile(0.9)))
    assert np.allclose(out[5:], b.clip(b.quantile(0.1), b.quantile(0.9)))


@pytest.fixture(scope="module")
def crowd():
    """100 filler firms give every statement month a cross-section; AAA's fpi-6 meanest is 100 in Sep 2016."""
    raw = make_raw(fillers=100, outlier=True)
    return build_panel(raw, NO_WINSOR), build_panel(raw, PanelConfig())


def month_bounds(raw_panel, col, month="2016-09"):
    """1%/99% bounds of a column over the in-panel rows whose statement falls in `month` (pandas' linear quantiles)."""
    rows = raw_panel[raw_panel["in_panel"] & (raw_panel["stmt"].dt.to_period("M") == pd.Period(month, "M"))]
    return rows[col].quantile(0.01), rows[col].quantile(0.99)


def test_columns_are_winsorized_within_the_statement_month_after_conversion(crowd):
    raw_panel, p = crowd
    lo, hi = month_bounds(raw_panel, "F_t")
    r_raw, r = row(raw_panel, "AAA", "2016Q2"), row(p, "AAA", "2016Q2")  # statement Sep 15 2016
    assert r_raw["F_t"] == pytest.approx(100.0) and close(r["F_t"], hi)
    plo, phi = month_bounds(raw_panel, "F_prev")
    assert close(r["F_prev"], min(max(r_raw["F_prev"], plo), phi))
    for col in ("EPS_quarter_b0qtr", "Fq1_b1qtr", "F_aq_q2_b0mo", "stdev_aq_q1_b0mo", "prc_t_b1mo", "fe_q_b1qtr",
                "forecast_revision_q_b1qtr", "Y_next"):
        clo, chi = month_bounds(raw_panel, col)
        sep = p["stmt"].dt.to_period("M") == pd.Period("2016-09", "M")
        got = p.loc[sep & p["in_panel"], col].dropna()
        assert (got >= clo - 1e-5).all() and (got <= chi + 1e-5).all(), col


def test_the_revision_is_built_from_winsorized_levels_and_not_winsorized_again(crowd):
    raw_panel, p = crowd
    both = p["F_t"].notna() & p["F_prev"].notna()
    assert np.allclose(p.loc[both, "dF"], p.loc[both, "F_t"] - p.loc[both, "F_prev"], atol=1e-6)
    r = row(p, "AAA", "2016Q2")
    assert close(r["dF"], r["F_t"] - r["F_prev"])


def test_counts_and_keys_are_not_winsorized(crowd):
    raw_panel, p = crowd
    for col in ("numest_aq_q1_b0mo", "numup_aq_q2_b3mo", "numest_t", "cfacshr"):
        a, b = raw_panel[col].to_numpy(dtype=float), p[col].to_numpy(dtype=float)
        assert np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a[~np.isnan(a)], b[~np.isnan(b)]), col


# ------------------------------------------------------------- folds (section A.2)


def test_folds_are_a_seeded_stratified_firm_split():
    rng = np.random.default_rng(1)
    coverage, size = rng.integers(1, 80, 1000), np.exp(rng.normal(6, 2, 1000))
    folds = assign_folds_stratified(coverage, size, seed=0)
    assert (folds == 0).sum() == 300
    counts = np.bincount(folds, minlength=6)[1:]
    assert counts.max() - counts.min() <= 1
    rest = folds > 0
    cq = pd.qcut(pd.Series(coverage[rest]).rank(method="first"), 5, labels=False).to_numpy()
    sq = pd.qcut(pd.Series(size[rest]).rank(method="first"), 5, labels=False).to_numpy()
    for c in range(5):
        for s in range(5):
            cell = folds[rest][(cq == c) & (sq == s)]
            n = np.bincount(cell, minlength=6)[1:]
            assert n.max() - n.min() <= 1, (c, s, n)
    assert np.array_equal(folds, assign_folds_stratified(coverage, size, seed=0))
    assert not np.array_equal(folds, assign_folds_stratified(coverage, size, seed=1))


def test_panel_folds_are_per_firm(panel):
    per_firm = panel.groupby("ticker")["fold"].nunique()
    assert (per_firm == 1).all()
    assert (panel.loc[panel["ticker"] == "CCC", "fold"] == -1).all()
    assert panel.loc[panel["in_panel"], "fold"].between(0, 5).all()


# ------------------------------------------------------------- summary, reading, script


def test_panel_summary_on_panel_rows(panel):
    s = panel_summary(panel)
    p = panel[panel["in_panel"]]
    assert s["D1_firm_quarters"] == 50 and s["D1_firms"] == 3
    assert s["D1_median_quarters_per_firm"] == 17
    assert s["D2_revision_n"] == p["dF"].notna().sum()
    assert close(s["D2_revision_mean"], p["dF"].mean())
    assert close(s["D3_forecast_mean"], p["F_t"].mean())
    assert close(s["D3_analysts_mean"], p["numest_t"].mean())
    both = p[["F_t", "F_prev"]].dropna()
    assert close(s["D4_lagged_consensus_r2"], np.corrcoef(both["F_t"], both["F_prev"])[0, 1] ** 2)
    for key in ("D2_revision_sd", "D2_revision_p10", "D2_revision_p50", "D2_revision_p90", "D3_forecast_sd"):
        assert key in s


def write_raw(raw: dict, root: Path) -> None:
    """As the pull lays it out: <root>/<table>/<chunk>.parquet, split into two chunks."""
    for table, df in raw.items():
        (root / table).mkdir(parents=True)
        half = len(df) // 2
        df.iloc[:half].to_parquet(root / table / "2015.parquet", index=False)
        df.iloc[half:].to_parquet(root / table / "2016.parquet", index=False)


def test_read_raw_concatenates_the_chunks(tmp_path):
    raw = make_raw()
    write_raw(raw, tmp_path)
    back = read_raw(tmp_path)
    assert set(back) == set(RAW_TABLES)
    for table, df in raw.items():
        assert len(back[table]) == len(df)
        assert sorted(back[table].columns) == sorted(df.columns)


def test_build_script_writes_the_panel_and_its_summary(tmp_path):
    write_raw(make_raw(), tmp_path / "raw")
    out = tmp_path / "panel.parquet"
    res = subprocess.run([sys.executable, str(REPO / "scripts" / "build_panel.py"), "--raw", str(tmp_path / "raw"),
                          "--out", str(out)], capture_output=True, text=True, cwd=REPO)
    assert res.returncode == 0, res.stderr
    built = pd.read_parquet(out)
    assert len(built) == len(build_panel(make_raw(), PanelConfig()))
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["D1_firm_quarters"] == 50
