"""The black box m-hat: features, out-of-fold rows, NNLS stack, report (stage 4 of the pipeline design)."""
import numpy as np
import pandas as pd
import pytest

from theory_induction.mhat import MHAT_MODELS, fit_mhat, mhat_feature_columns, mhat_report, nnls_stack
from theory_induction.paper_theories import ALL_FIVE
from theory_induction.vocab import quarterly_vocabulary


def test_mhat_features_exclude_targets_time_t_and_machine_columns():
    v = quarterly_vocabulary()
    extra = ["F_t", "F_prev", "dF", "Y_next", "Y_next2", "Y_next3", "numest_t", "mcap", "fqtr", "fold", "in_panel",
             "cfacshr", "permno", "ticker", "stmt", "pends", "target_pends", "fr_bm_b1mo", "fr_roa_b12mo", "mhat",
             "win_epsq_vol3", "win_fr_roa_trend12", "cov_run_length", "cov_breaks_past_year"]
    feats = set(mhat_feature_columns(list(v.columns) + extra))
    machine = {c for c in v.columns if c.startswith(("yhat_", "theory_"))}
    assert feats == (set(v.columns) - machine) | {"mcap", "fqtr", "fr_bm_b1mo", "fr_roa_b12mo", "win_epsq_vol3",
                                                  "win_fr_roa_trend12", "cov_run_length", "cov_breaks_past_year"}


class ConstModel:
    def __init__(self, value):
        self.value = value

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.full(len(X), self.value)


def small_panel(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["dF"] = 0.5 * df["x1"] + rng.normal(0, 0.1, n)
    df["fold"] = rng.integers(-1, 6, n)
    df["in_panel"] = rng.random(n) > 0.1
    df.loc[rng.random(n) < 0.1, "dF"] = np.nan
    return df


def test_fit_mhat_is_defined_only_on_scored_rows_and_stacks_base_models():
    df = small_panel()
    models = {"a": lambda: ConstModel(1.0), "b": lambda: ConstModel(3.0)}
    mhat, base = fit_mhat(df, ["x1", "x2"], models=models)
    scored = df["in_panel"] & df["fold"].between(1, 5) & df["dF"].notna()
    assert mhat[~scored.to_numpy()].isna().all() and mhat[scored.to_numpy()].notna().all()
    assert list(base.columns) == ["a", "b"] and base[~scored.to_numpy()].isna().all().all()
    w = nnls_stack(base[scored.to_numpy()].to_numpy(), df.loc[scored, "dF"].to_numpy())
    assert np.allclose(mhat[scored.to_numpy()], base[scored.to_numpy()].to_numpy() @ w)


def test_nnls_stack_recovers_nonnegative_weights():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(2000, 3))
    y = 0.7 * P[:, 0] + 0.3 * P[:, 1] - 0.5 * P[:, 2] + rng.normal(0, 0.01, 2000)
    w = nnls_stack(P, y)
    assert (w >= 0).all()
    assert np.allclose(w, [0.7, 0.3, 0.0], atol=0.02)


def test_default_models_recover_a_planted_signal():
    df = small_panel(n=3000, seed=1)
    mhat, base = fit_mhat(df, ["x1", "x2"])
    assert set(base.columns) == set(MHAT_MODELS)
    s = mhat.notna().to_numpy()
    y = df["dF"].to_numpy()[s]
    assert 1 - np.sum((y - mhat.to_numpy()[s]) ** 2) / np.sum((y - y.mean()) ** 2) > 0.9


def test_report_has_the_paper_quantities():
    df = small_panel(n=2000, seed=2)
    rng = np.random.default_rng(3)
    for c in ALL_FIVE:
        df[c] = rng.normal(size=len(df))
    df["theory_sticky_q_b0qtr"] = df["x1"] + rng.normal(0, 0.5, len(df))
    mhat, base = fit_mhat(df, ["x1", "x2"], models={"a": lambda: ConstModel(0.0)})
    mhat[mhat.notna()] = 0.5 * df.loc[mhat.notna(), "x1"]  # a perfect black box
    rep = mhat_report(df, mhat, base)
    assert {"K3_mhat", "K4_all_five_on_mhat", "S1_sticky_on_mhat", "base_models", "checks"} <= set(rep)
    assert rep["K3_mhat"] > 0.9 and rep["S1_sticky_on_mhat"] > 0.5
    assert set(rep["base_models"]) == {"a"}
    assert set(rep["checks"]) == {"K3_mhat", "K4_all_five_on_mhat", "S1_sticky_on_mhat"}
