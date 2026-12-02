import numpy as np
import pandas as pd
import pytest

from theory_induction import ops
from theory_induction.expr import parse
from theory_induction.fit import fit_inner
from theory_induction.frame import Frame
from theory_induction.paper_theories import PUBLISHED
from theory_induction.synth import PlantedSpec, assign_folds, make_synthetic_panel


@pytest.fixture(scope="module")
def panel():
    return make_synthetic_panel(n_firms=300, n_quarters=30, spec=PlantedSpec(ret_beta=0.52), seed=0)


def lagged(panel: pd.DataFrame, col: str, k: int = 1) -> pd.Series:
    return panel.groupby("firm")[col].shift(k)


def test_has_full_vocabulary(panel, vocab):
    assert set(vocab.columns) <= set(panel.columns)
    assert {"firm", "t", "fold", "dF", "mhat", "signal"} <= set(panel.columns)
    assert len(panel) == 300 * 30


def close(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    assert ok.sum() > 0
    np.testing.assert_allclose(a[ok], b[ok], atol=1e-5)


def test_lag_identities(panel):
    close(panel["theory_sticky_q_b1qtr"], lagged(panel, "theory_sticky_q_b0qtr"))
    close(panel["Fq2_b3qtr"], lagged(panel, "Fq2_b1qtr", 2))
    close(panel["EPS_quarter_b4qtr"], lagged(panel, "EPS_quarter_b0qtr", 4))
    close(panel["yhat_q_h1_b2qtr"], lagged(panel, "yhat_q_h1_b0qtr", 2))
    close(panel["forecast_revision_q_b1qtr"], lagged(panel, "dF"))


def test_definitional_identities(panel):
    close(panel["theory_sticky_q_b0qtr"], panel["yhat_q_h1_b0qtr"] - panel["Fq2_b1qtr"])
    close(panel["fe_q_b1qtr"], panel["EPS_quarter_b0qtr"] - panel["Fq1_b1qtr"])
    close(panel["theory_adaptive_q_b0qtr"], panel["fe_q_b1qtr"])
    close(panel["drev_aq_q2_b0mo"], panel["F_aq_q2_b0mo"] - panel["F_aq_q2_b1mo"])
    close(panel["F_aq_q2_b0mo"], panel["Fq2_b1qtr"])
    close(panel["F_aq_q1_b3mo"], panel["Fq2_b2qtr"])  # 3 months before the anchor = one snapshot earlier


def test_planted_signal(panel):
    spec = PlantedSpec(ret_beta=0.52)
    g = ops.agg_decay(panel[[f"theory_sticky_q_b{n}qtr" for n in range(13)]].to_numpy(), spec.gamma)
    bad = (panel["fe_q_b1qtr"].to_numpy() <= -spec.kappa)
    rmin = panel[["ret_t_b1mo", "ret_t_b2mo", "ret_t_b3mo"]].min(axis=1).to_numpy()
    expected = (spec.beta * (1 + spec.delta * bad) * g
                + spec.ret_beta * rmin * np.abs(panel["Fq2_b1qtr"].to_numpy()))
    close(panel["signal"], expected)
    resid = panel["dF"] - panel["signal"]
    r2 = 1 - resid.var() / panel["dF"].var()
    assert 0.2 < r2 < 0.45  # default noise_sd = 1.5 x sd(signal)
    assert np.corrcoef(panel["mhat"], panel["signal"])[0, 1] > 0.99


def test_value_domains(panel):
    counts = panel[[c for c in panel.columns if c.startswith(("numest", "numup", "numdown"))]].to_numpy()
    assert (counts >= 0).all() and np.allclose(counts, np.round(counts))
    assert (panel[[f"prc_t_b{n}mo" for n in range(1, 13)]].to_numpy() > 0).all()
    share_bad = (panel["fe_q_b1qtr"] <= -0.05).mean()
    assert 0.15 <= share_bad <= 0.30  # paper: 21.4%


def test_folds_by_firm(panel):
    per_firm = panel.groupby("firm")["fold"].nunique()
    assert (per_firm == 1).all()
    folds = panel.groupby("firm")["fold"].first()
    assert abs((folds == 0).mean() - 0.3) < 0.05
    counts = folds[folds > 0].value_counts()
    assert set(counts.index) == {1, 2, 3, 4, 5} and counts.max() - counts.min() <= 1


def test_assign_folds_deterministic():
    firms = np.arange(1000)
    np.testing.assert_array_equal(assign_folds(firms, seed=4), assign_folds(firms, seed=4))


def test_deterministic():
    a = make_synthetic_panel(n_firms=20, n_quarters=10, spec=PlantedSpec(), seed=7)
    b = make_synthetic_panel(n_firms=20, n_quarters=10, spec=PlantedSpec(), seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_short_histories_leave_missing_lags(vocab):
    p = make_synthetic_panel(200, 12, PlantedSpec(), seed=1, burn_in=2)
    first = p[p["t"] == 0]
    assert first["Fq2_b12qtr"].isna().all() and first["theory_sticky_q_b12qtr"].isna().all()
    assert p["Fq2_b1qtr"].notna().all()
    close(p["theory_sticky_q_b1qtr"], lagged(p, "theory_sticky_q_b0qtr"))
    e = parse(PUBLISHED["sticky_unless_bad_news"], vocab)
    rows = np.flatnonzero(np.isin(p["fold"], [1, 2, 3, 4]))
    for fill in (None, 0.0):
        res = fit_inner([e], Frame(p, vocab, fill_missing=fill), p["mhat"].to_numpy(), rows, mode="search")
        assert np.isfinite(res.r2) and res.r2 > 0.5
