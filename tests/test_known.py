"""Known-theory benchmarks: Fig 1's pooled 5-fold R^2 and Fig 11's fold-5 R^2 (stage 2 of the pipeline design)."""
import numpy as np
import pandas as pd
import pytest

from theory_induction.known import fold5_r2, known_theory_report, pooled_cv_r2
from theory_induction.paper_theories import ALL_FIVE, KNOWN


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame({c: rng.normal(size=n) for c in ALL_FIVE})
    df.loc[rng.random(n) < 0.1, "theory_constant_gain_q_b0qtr"] = np.nan  # zero-filled (Table A4)
    y = 0.5 * df["theory_sticky_q_b0qtr"] + 0.2 * df["theory_adaptive_q_b0qtr"] + rng.normal(0, 1, n)
    y = y.to_numpy().copy()  # to_numpy() can be a read-only view under copy-on-write
    y[rng.random(n) < 0.05] = np.nan
    folds = rng.integers(0, 6, n)
    return df, y, folds


def ols_predict(X_train, y_train, X_test):
    A = np.column_stack([np.ones(len(X_train)), X_train])
    beta = np.linalg.lstsq(A, y_train, rcond=None)[0]
    return np.column_stack([np.ones(len(X_test)), X_test]) @ beta


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def test_pooled_cv_r2_is_rotating_ols_over_folds_1_to_5(data):
    df, y, folds = data
    cols = ["theory_sticky_q_b0qtr", "theory_constant_gain_q_b0qtr"]
    X = df[cols].fillna(0.0).to_numpy()
    ok = np.isfinite(y) & (folds >= 1)
    pred = np.full(len(y), np.nan)
    for i in range(1, 6):
        train, test = ok & (folds != i), ok & (folds == i)
        pred[test] = ols_predict(X[train], y[train], X[test])
    assert np.isclose(pooled_cv_r2(df, cols, y, folds), r2(y[ok], pred[ok]))


def test_fold5_r2_fits_on_folds_1_to_4(data):
    df, y, folds = data
    cols = ALL_FIVE
    X = df[cols].fillna(0.0).to_numpy()
    ok = np.isfinite(y)
    train, test = ok & np.isin(folds, [1, 2, 3, 4]), ok & (folds == 5)
    assert np.isclose(fold5_r2(df, cols, y, folds), r2(y[test], ols_predict(X[train], y[train], X[test])))


def test_known_report_covers_each_theory_and_all_five(data):
    df, y, folds = data
    rep = known_theory_report(df, y, folds)
    assert set(rep) == set(KNOWN) | {"all_five"}
    for name, srcs in KNOWN.items():
        assert np.isclose(rep[name]["pooled_cv"], pooled_cv_r2(df, srcs, y, folds))
        assert np.isclose(rep[name]["fold5"], fold5_r2(df, srcs, y, folds))
    assert np.isclose(rep["all_five"]["pooled_cv"], pooled_cv_r2(df, ALL_FIVE, y, folds))
    assert rep["sticky"]["pooled_cv"] > rep["fire"]["pooled_cv"]  # the planted signal
