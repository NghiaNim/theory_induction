"""Ê (forecast-blind, out of fold) and the known theories' revision columns (stage 2 of the pipeline design)."""
import numpy as np
import pandas as pd
import pytest

from theory_induction.vocab import quarterly_vocabulary
from theory_induction.yhat import (
    constant_gain_revision, default_model, ehat_feature_columns, fit_oof, theory_columns, yhat_columns,
)

THEORIES = ("fire", "sticky", "adaptive", "diagnostic", "constant_gain")


def quarters(start: str, n: int, skip: tuple[str, ...] = ()) -> list[pd.Period]:
    qs = [q for q in pd.period_range(start, periods=n + len(skip), freq="Q") if str(q) not in skip]
    return qs[:n]


def ticker_rows(tk: str, qs: list[pd.Period], cfac: list[float], fold: int, rng) -> pd.DataFrame:
    """Base rows of one ticker: statement dates, the three target periods (the next three fiscal quarters)."""
    n = len(qs)
    return pd.DataFrame({
        "ticker": tk,
        "pends": [q.end_time.normalize() for q in qs],
        "stmt": [(q + 1).start_time.normalize() + pd.Timedelta(days=75) for q in qs],
        "target_pends": [(q + 1).end_time.normalize() for q in qs],
        "target_pends2": [(q + 2).end_time.normalize() for q in qs],
        "target_pends3": [(q + 3).end_time.normalize() for q in qs],
        "cfacshr": cfac,
        "fold": fold,
        "F_prev": rng.normal(1.0, 0.2, n),
        "fe_q_b1qtr": rng.normal(0.0, 0.1, n),
        "EPS_quarter_b0qtr": rng.normal(1.0, 0.3, n),
    })


@pytest.fixture(scope="module")
def hand():
    """X: 7 consecutive quarters, no split. Y: a 2-for-1 split between its 2nd and 3rd rows. Z: no 2015Q3 row."""
    rng = np.random.default_rng(0)
    panel = pd.concat([
        ticker_rows("X", quarters("2015Q1", 7), [1.0] * 7, 1, rng),
        ticker_rows("Y", quarters("2015Q1", 4), [2.0, 2.0, 1.0, 1.0], 2, rng),
        ticker_rows("Z", quarters("2015Q1", 4, skip=("2015Q3",)), [1.0] * 4, 3, rng),
    ], ignore_index=True)
    yhat = pd.DataFrame({f"yhat_h{j}": rng.normal(j, 0.5, len(panel)) for j in (1, 2, 3)}, index=panel.index)
    return panel, yhat


def at(panel, tk, i):
    """Index label of ticker tk's i-th row (in statement order)."""
    return panel.index[panel["ticker"] == tk][i]


# ------------------------------------------------------------- yhat lag columns


def test_yhat_lag_columns_walk_rows_and_convert_the_basis(hand):
    panel, yhat = hand
    out = yhat_columns(panel, yhat, winsor=None)
    assert sorted(out.columns) == sorted(f"yhat_q_h{j}_b{n}qtr" for j in (1, 2, 3) for n in range(13))
    x3, x1 = at(panel, "X", 3), at(panel, "X", 1)
    assert np.isclose(out.loc[x3, "yhat_q_h1_b0qtr"], yhat.loc[x3, "yhat_h1"])
    assert np.isclose(out.loc[x3, "yhat_q_h2_b2qtr"], yhat.loc[x1, "yhat_h2"])
    assert np.isnan(out.loc[x3, "yhat_q_h1_b4qtr"])
    y2, y1 = at(panel, "Y", 2), at(panel, "Y", 1)
    assert np.isclose(out.loc[y2, "yhat_q_h1_b1qtr"], 0.5 * yhat.loc[y1, "yhat_h1"])  # pre-split -> post basis


# ------------------------------------------------------------- theory columns (Table A3, estimated)


def test_theory_columns_on_consecutive_quarters(hand):
    panel, yhat = hand
    out = theory_columns(panel, yhat, cg_winsor=None, winsor=None)
    assert sorted(out.columns) == sorted(f"theory_{t}_q_b{n}qtr" for t in THEORIES for n in range(13))
    E = {j: yhat[f"yhat_h{j}"] for j in (1, 2, 3)}
    r, r1, r2 = at(panel, "X", 3), at(panel, "X", 2), at(panel, "X", 1)
    fire = E[1][r] - E[2][r1]
    assert np.isclose(out.loc[r, "theory_fire_q_b0qtr"], fire)
    assert np.isclose(out.loc[r, "theory_sticky_q_b0qtr"], E[1][r] - panel.loc[r, "F_prev"])
    assert np.isclose(out.loc[r, "theory_adaptive_q_b0qtr"], panel.loc[r, "fe_q_b1qtr"])
    assert np.isclose(out.loc[r, "theory_diagnostic_q_b0qtr"], fire - (E[2][r1] - E[3][r2]))
    assert np.isclose(out.loc[r, "theory_fire_q_b1qtr"], E[1][r1] - E[2][r2])
    assert np.isclose(out.loc[r, "theory_sticky_q_b2qtr"], E[1][r2] - panel.loc[r2, "F_prev"])
    first = at(panel, "X", 0)
    assert np.isnan(out.loc[first, "theory_fire_q_b0qtr"])  # no previous Ê


def test_theory_terms_match_targets_across_a_gap(hand):
    panel, yhat = hand
    out = theory_columns(panel, yhat, cg_winsor=None, winsor=None)
    r, prev = at(panel, "Z", 2), at(panel, "Z", 1)  # 2015Q4 row; the previous row is 2015Q2
    # 2015Q4's next quarter (2016Q1) is the 2015Q2 row's third target, so FIRE uses its h3 Ê.
    assert np.isclose(out.loc[r, "theory_fire_q_b0qtr"], yhat.loc[r, "yhat_h1"] - yhat.loc[prev, "yhat_h3"])
    assert np.isnan(out.loc[r, "theory_diagnostic_q_b0qtr"])  # the 2015Q1 row never targeted 2016Q1


def test_theory_terms_convert_the_share_basis(hand):
    panel, yhat = hand
    out = theory_columns(panel, yhat, cg_winsor=None, winsor=None)
    r, prev, r3 = at(panel, "Y", 2), at(panel, "Y", 1), at(panel, "Y", 3)
    fire = yhat.loc[r, "yhat_h1"] - 0.5 * yhat.loc[prev, "yhat_h2"]
    assert np.isclose(out.loc[r, "theory_fire_q_b0qtr"], fire)
    assert np.isclose(out.loc[r3, "theory_fire_q_b1qtr"], fire)
    assert np.isclose(out.loc[r, "theory_sticky_q_b1qtr"],
                      0.5 * (yhat.loc[prev, "yhat_h1"] - panel.loc[prev, "F_prev"]))


@pytest.mark.parametrize("cfac", [[0.01, np.nan, 0.01, 0.01], [np.nan, 0.01, 0.01, 0.01], [0.01, 0.01, 0.01, -1.0]])
def test_a_missing_share_factor_carries_the_tickers_nearest_factor(cfac):
    """A missing or non-positive cfacshr is not a split: it takes the ticker's previous known factor (else the next),
    so lagged Ê and the theory terms are not multiplied by a spurious factor (real run: FIRE sd 89.5 on such rows)."""
    rng = np.random.default_rng(1)
    panel = ticker_rows("W", quarters("2015Q1", 4), cfac, 1, rng)
    yhat = pd.DataFrame({f"yhat_h{j}": rng.normal(j, 0.5, len(panel)) for j in (1, 2, 3)}, index=panel.index)
    out = theory_columns(panel, yhat, cg_winsor=None, winsor=None)
    lags = yhat_columns(panel, yhat, winsor=None)
    for i in (1, 2, 3):
        r, prev = panel.index[i], panel.index[i - 1]
        assert np.isclose(out.loc[r, "theory_fire_q_b0qtr"], yhat.loc[r, "yhat_h1"] - yhat.loc[prev, "yhat_h2"])
        assert np.isclose(lags.loc[r, "yhat_q_h1_b1qtr"], yhat.loc[prev, "yhat_h1"])


def test_theory_columns_do_not_depend_on_row_order(hand):
    panel, yhat = hand
    order = np.random.default_rng(3).permutation(len(panel))
    shuffled = theory_columns(panel.iloc[order], yhat.iloc[order], cg_winsor=None, winsor=None)
    pd.testing.assert_frame_equal(shuffled.loc[panel.index], theory_columns(panel, yhat, cg_winsor=None, winsor=None))


@pytest.fixture(scope="module")
def split_month():
    """120 tickers on the same quarters (cfacshr 1; enough rows that a month's 1%/99% bounds sit between ordinary
    values) and R, with a 1-for-500 reverse split between its 2nd and 3rd rows,
    so R's lagged Ê on the new basis is ~500x the month's other values (real run: -434 against a month bound of about
    -1.3). Ticker O is outside the panel with Ê 1e3: it takes the in-panel bounds of its month."""
    rng = np.random.default_rng(5)
    qs = quarters("2015Q1", 4)
    parts = [ticker_rows(f"T{i:03d}", qs, [1.0] * 4, 1 + i % 5, rng) for i in range(120)]
    parts += [ticker_rows("R", qs, [0.002, 0.002, 1.0, 1.0], 1, rng), ticker_rows("O", qs, [1.0] * 4, 0, rng)]
    panel = pd.concat(parts, ignore_index=True)
    panel["in_panel"] = panel["ticker"] != "O"
    yhat = pd.DataFrame({f"yhat_h{j}": rng.normal(j, 0.5, len(panel)) for j in (1, 2, 3)}, index=panel.index)
    yhat.loc[panel["ticker"] == "O"] = 1e3
    return panel, yhat


def clipped_within_month(raw: pd.DataFrame, panel: pd.DataFrame, lower=0.01, upper=0.99) -> pd.DataFrame:
    """Each column clipped to the linear [lower, upper] quantiles of its in-panel values in the row's statement month."""
    month = pd.to_datetime(panel["stmt"]).dt.to_period("M").to_numpy()
    inp = panel["in_panel"].to_numpy(bool)
    g = raw.astype(float)[inp].groupby(month[inp])
    lo, hi = (g.quantile(q).reindex(month).set_axis(raw.index) for q in (lower, upper))
    return raw.astype(float).clip(lower=lo, upper=hi)


@pytest.mark.parametrize("build", ["theory", "yhat"])
def test_yhat_and_theory_columns_are_winsorized_within_the_statement_month(split_month, build):
    """The panel's value-column rule (Table A2 notes; docs/replication/decisions.md, 2026-12-06) applies after the
    basis conversion: every yhat and theory column is clipped to the 1%/99% linear quantiles of the in-panel rows of
    the row's statement month, and those bounds apply to every row of that month; NaN stays NaN."""
    panel, yhat = split_month
    r = at(panel, "R", 2)
    if build == "theory":
        out, raw = (theory_columns(panel, yhat, cg_winsor=None, **kw) for kw in ({}, {"winsor": None}))
        col = "theory_fire_q_b0qtr"
    else:
        out, raw = (yhat_columns(panel, yhat, **kw) for kw in ({}, {"winsor": None}))
        col = "yhat_q_h2_b1qtr"
        assert (out.loc[panel["ticker"] == "O", "yhat_q_h1_b0qtr"] < 10).all()  # outside the panel: in-panel bounds
    assert abs(raw.loc[r, col]) > 100 and abs(out.loc[r, col]) < 10  # the reverse split, before and after
    assert (out.dtypes == np.float32).all()
    pd.testing.assert_frame_equal(out.astype(float), clipped_within_month(raw, panel), rtol=1e-5, atol=1e-6)


# ------------------------------------------------------------- constant-gain learning (gamma = 1)


def cg_expected(ya: np.ndarray, cfac: np.ndarray) -> np.ndarray:
    """Expanding OLS of Ya(s) on Ya(s-1) over consecutive rows, F_CG(r) - F_CG_prev(r), on each row's basis."""
    n = len(ya)
    a, b = np.full(n, np.nan), np.full(n, np.nan)
    for r in range(n):
        x, y = ya[:r], ya[1:r + 1]
        if len(x) >= 2 and np.var(x) > 0:
            b[r], a[r] = np.polyfit(x, y, 1)
    out = np.full(n, np.nan)
    for r in range(1, n):
        out[r] = ((a[r] + b[r] * ya[r]) - (a[r - 1] * (1 + b[r - 1]) + b[r - 1] ** 2 * ya[r - 1])) * cfac[r]
    return out


def test_constant_gain_revision_is_expanding_least_squares():
    eps = np.array([1.0, 1.2, 0.9, 1.4, 1.1, 1.5, 1.3, 1.6])
    cfac = np.array([2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    rng = np.random.default_rng(0)
    panel = ticker_rows("C", quarters("2015Q1", 8), list(cfac), 1, rng)
    panel["EPS_quarter_b0qtr"] = eps * cfac  # on each row's own basis
    got = constant_gain_revision(panel, winsor=None).to_numpy()
    want = cg_expected(eps, cfac)
    assert np.isnan(got[:3]).all() and np.isnan(want[:3]).all()
    assert np.allclose(got[3:], want[3:])


def test_constant_gain_pairs_only_consecutive_quarters():
    rng = np.random.default_rng(0)
    panel = ticker_rows("G", quarters("2015Q1", 6, skip=("2015Q4",)), [1.0] * 6, 1, rng)
    panel["EPS_quarter_b0qtr"] = [1.0, 1.2, 0.9, 1.4, 1.1, 1.5]
    got = constant_gain_revision(panel, winsor=None)
    # Rows: 15Q1 15Q2 15Q3 16Q1 16Q2 16Q3 -> pairs (Q1,Q2) (Q2,Q3) (16Q1,16Q2) (16Q2,16Q3); 15Q3->16Q1 is not one.
    ya = np.array([1.0, 1.2, 0.9, 1.4, 1.1, 1.5])
    x, y = np.array([1.0, 1.2, 1.4, 1.1]), np.array([1.2, 0.9, 1.1, 1.5])
    b5, a5 = np.polyfit(x, y, 1)
    b4, a4 = np.polyfit(x[:3], y[:3], 1)
    assert np.isclose(got.iloc[5], (a5 + b5 * ya[5]) - (a4 * (1 + b4) + b4 ** 2 * ya[4]))


def test_constant_gain_revision_is_winsorized_on_training_folds():
    rng = np.random.default_rng(1)
    parts = []
    for i in range(60):
        p = ticker_rows(f"T{i}", quarters("2010Q1", 20), [1.0] * 20, 1 + i % 5, rng)
        p["EPS_quarter_b0qtr"] = rng.normal(1.0, 0.3, 20)
        parts.append(p)
    panel = pd.concat(parts, ignore_index=True)
    raw = constant_gain_revision(panel, winsor=None)
    lo, hi = raw.quantile(0.01), raw.quantile(0.99)
    assert np.allclose(constant_gain_revision(panel).dropna(), raw.dropna().clip(lo, hi))


# ------------------------------------------------------------- forecast-blind features


def test_ehat_features_are_forecast_blind():
    v = quarterly_vocabulary()
    columns = list(v.columns) + ["F_t", "F_prev", "dF", "Y_next", "Y_next2", "Y_next3", "numest_t", "mcap", "fqtr",
                                 "fold", "in_panel", "fr_bm_b1mo", "fr_roa_b12mo", "cfacshr", "permno", "win_epsq_trend4",
                                 "win_fr_bm_vol7", "cov_run_length"]  # coverage is analyst info: not in Ê
    feats = set(ehat_feature_columns(columns))
    allowed_roles = {"eps_level", "price", "return"}
    want = {c for c, col in v.columns.items() if col.role in allowed_roles} | {"mcap", "fqtr", "fr_bm_b1mo",
                                                                            "fr_roa_b12mo", "win_epsq_trend4",
                                                                            "win_fr_bm_vol7"}
    assert feats == want


# ------------------------------------------------------------- out-of-fold fitting (fn 40)


class MeanModel:
    """Predicts the mean training target and records the training rows (via the `row_id` feature)."""
    calls: list = []

    def fit(self, X, y):
        MeanModel.calls.append(set(X["row_id"].astype(int)))
        self.mean = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean)


def test_fit_oof_trains_each_fold_on_the_other_training_folds_only():
    rng = np.random.default_rng(0)
    n = 300
    folds = rng.choice([-1, 0, 1, 2, 3, 4, 5], n)
    y = rng.normal(size=n)
    y[rng.random(n) < 0.1] = np.nan
    X = pd.DataFrame({"row_id": np.arange(n), "x": rng.normal(size=n)})
    MeanModel.calls = []
    pred = fit_oof(X, y, folds, make_model=MeanModel)
    assert len(MeanModel.calls) == 5
    for i in range(1, 6):
        train = (folds >= 1) & (folds != i) & np.isfinite(y)
        assert set(np.flatnonzero(train)) in MeanModel.calls
        assert np.allclose(pred[folds == i], y[train].mean())
    assert np.isnan(pred[folds <= 0]).all()


def test_default_model_recovers_a_planted_relation_out_of_fold():
    rng = np.random.default_rng(0)
    n = 5000
    X = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "junk": rng.normal(size=n)})
    X.loc[rng.random(n) < 0.05, "x2"] = np.nan  # boosting handles missing inputs
    y = 3 * X["x1"].to_numpy() - np.nan_to_num(X["x2"].to_numpy()) + rng.normal(0, 0.1, n)
    folds = rng.integers(1, 6, n)
    pred = fit_oof(X, y, folds, make_model=lambda: default_model(seed=0))
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    assert r2 > 0.95
