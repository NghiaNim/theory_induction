import warnings

import numpy as np
import pytest

from theory_induction.expr import parse
from theory_induction.fit import (cv_r2, eval_r2, firm_bootstrap, fit_inner, r2, residualize,
                                  threshold_grid)
from theory_induction.frame import Frame
from theory_induction.synth import PlantedSpec, make_synthetic_panel

BAD_NEWS = "agg_decay(WALK__theory_sticky_q, c=c1) * (1 + c2 * gate(-fe_q_b1qtr, c3))"


@pytest.fixture(scope="module")
def setup(vocab):
    df = make_synthetic_panel(1500, 30, PlantedSpec(mhat_noise_sd=0.1), seed=11)
    frame = Frame(df, vocab)
    folds = df["fold"].to_numpy()
    rows = np.flatnonzero(np.isin(folds, [1, 2, 3, 4]))
    return df, frame, folds, rows


def test_r2_basics():
    y = np.array([1.0, 2.0, 3.0, np.nan])
    assert r2(y, np.array([1.0, 2.0, 3.0, 99.0])) == 1.0
    assert r2(y, np.full(4, 2.0)) == 0.0
    assert r2(y, np.array([np.nan, 2.0, 3.0, 0.0])) == 0.5  # non-finite prediction counts as 0


def test_recovers_planted_constants(setup, vocab):
    df, frame, folds, rows = setup
    e = parse(BAD_NEWS, vocab)
    res = fit_inner([e], frame, df["mhat"].to_numpy(), rows, mode="final", seed=0)
    assert res.params["c1"] == pytest.approx(0.2453, abs=0.05)
    assert res.params["c2"] == pytest.approx(0.541, abs=0.15)
    assert res.params["c3"] == pytest.approx(0.05, abs=0.02)
    assert res.coefs[0] == pytest.approx(0.3141, abs=0.03)
    assert res.r2 > 0.95


def test_cv_r2_not_above_in_sample(setup, vocab):
    df, frame, folds, rows = setup
    e = parse(BAD_NEWS, vocab)
    y = df["dF"].to_numpy()
    res = fit_inner([e], frame, y, rows, mode="search", seed=0)
    assert cv_r2([e], frame, y, folds, res.params) <= res.r2 + 1e-9


def test_eval_r2_on_fold5_close_to_signal(setup, vocab):
    df, frame, folds, rows = setup
    y = df["dF"].to_numpy()
    res = eval_r2([parse(BAD_NEWS, vocab)], frame, y, folds)
    test = folds == 5
    assert res.r2 >= 0.95 * r2(y[test], df["signal"].to_numpy()[test])


def test_degenerate_expression_scores_zero(setup, vocab):
    df, frame, folds, rows = setup
    e = parse("gate(Fq2_b1qtr, 1000000000)", vocab)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = fit_inner([e], frame, df["dF"].to_numpy(), rows, mode="search", seed=0)
    assert res.r2 == 0.0


def test_huge_intermediate_values_do_not_warn(setup, vocab):
    df, frame, folds, rows = setup
    e = parse("Fq2_b1qtr * sgate(exp(Fq2_b1qtr * 700), c1, c2)", vocab)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = fit_inner([e], frame, df["dF"].to_numpy(), rows, mode="search", seed=0)
    assert np.isfinite(res.r2)


def test_nan_target_rows_excluded(setup, vocab):
    df, frame, folds, rows = setup
    y = df["mhat"].to_numpy().copy()
    y[rows[:500]] = np.nan
    res = fit_inner([parse(BAD_NEWS, vocab)], frame, y, rows, mode="search", seed=0)
    assert np.isfinite(res.r2) and res.r2 > 0.9


def test_threshold_grid_unique_on_cents():
    x = np.round(np.random.default_rng(0).normal(0, 0.1, 5000), 2)
    grid = threshold_grid(x)
    assert len(grid) == len(np.unique(grid))
    assert len(grid) >= 5


def test_bootstrap_ci(setup):
    df, frame, folds, rows = setup
    y, s = df["dF"].to_numpy(), df["signal"].to_numpy()
    stat = lambda idx: r2(y[idx], s[idx])  # noqa: E731
    lo, hi = firm_bootstrap(stat, df["firm"].to_numpy(), n_draws=50, seed=0)
    assert lo <= stat(np.arange(len(y))) <= hi
    assert (lo, hi) == firm_bootstrap(stat, df["firm"].to_numpy(), n_draws=50, seed=0)


def test_residualize_orthogonal(setup):
    df, frame, folds, rows = setup
    y = df["mhat"].to_numpy()
    p = df["theory_sticky_q_b0qtr"].to_numpy(dtype=float)
    res = residualize(y, [p], rows)
    assert abs(np.corrcoef(res[rows], p[rows])[0, 1]) < 1e-8


def test_controls_rank_by_marginal_r2(vocab):
    """A candidate collinear with an earlier theory but carrying new signal must beat a weak orthogonal one."""
    from conftest import random_frame_df
    df = random_frame_df(6000, seed=9)
    rng = np.random.default_rng(9)
    z, s, w = (df[c].to_numpy() for c in ("Fq1_b1qtr", "Fq2_b1qtr", "Fq3_b1qtr"))
    y = z + 0.5 * s + 0.2 * w + 0.3 * rng.normal(size=len(df))
    folds = rng.integers(1, 5, len(df))
    frame = Frame(df, vocab)
    controls = z[:, None]
    A, B = parse("Fq1_b1qtr * 3 + Fq2_b1qtr", vocab), parse("Fq3_b1qtr", vocab)
    base = cv_r2([], frame, y, folds, {}, controls=controls)
    marg_a = cv_r2([A], frame, y, folds, {}, controls=controls) - base
    marg_b = cv_r2([B], frame, y, folds, {}, controls=controls) - base
    assert marg_a > 3 * marg_b > 0
    # the residual-target shortcut the first version used gets this ranking wrong:
    res = residualize(y, [z], np.arange(len(y)))
    assert cv_r2([A], frame, res, folds, {}) < cv_r2([B], frame, res, folds, {})
    # fit_inner with controls reports the joint in-sample R^2
    fit = fit_inner([A], frame, y, np.arange(len(y)), mode="search", controls=controls)
    assert fit.r2 > base + marg_a - 0.01
