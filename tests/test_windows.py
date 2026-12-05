"""Table A1 lag-window features: a trend and a volatility over every lag window (stage 2b of the pipeline design)."""
import numpy as np
import pandas as pd

from theory_induction import ops
from theory_induction.windows import eps_windows, fundamental_windows, window_features


def test_window_features_are_the_paper_aggregates_over_every_window():
    rng = np.random.default_rng(0)
    M = rng.normal(size=(50, 6))
    M[rng.random(M.shape) < 0.2] = np.nan
    out = window_features(M, "x")
    assert sorted(out) == sorted([f"x_trend{k}" for k in range(2, 7)] + [f"x_vol{k}" for k in range(2, 7)])
    for k in range(2, 7):
        np.testing.assert_allclose(out[f"x_trend{k}"], ops.agg_trend(M, k), rtol=1e-6, equal_nan=True)
        np.testing.assert_allclose(out[f"x_vol{k}"], ops.agg_std(M, k), rtol=1e-6, equal_nan=True)
        assert out[f"x_trend{k}"].dtype == np.float32


def test_eps_windows_cover_the_three_eps_ladders():
    rng = np.random.default_rng(1)
    cols = ([f"EPS_quarter_b{n}qtr" for n in range(13)] + [f"EPS_quarter_b{n}yr" for n in range(1, 9)]
            + [f"EPS_annual_b{n}yr" for n in range(9)])
    panel = pd.DataFrame(rng.normal(size=(30, len(cols))), columns=cols, index=np.arange(100, 130))
    out = eps_windows(panel)
    assert out.shape == (30, 24 + 14 + 16) and list(out.index) == list(panel.index)
    Q = panel[[f"EPS_quarter_b{n}qtr" for n in range(13)]].to_numpy()
    np.testing.assert_allclose(out["win_epsq_trend13"], ops.agg_trend(Q, 13), rtol=1e-5)
    A = panel[[f"EPS_annual_b{n}yr" for n in range(9)]].to_numpy()
    np.testing.assert_allclose(out["win_epsa_vol4"], ops.agg_std(A, 4), rtol=1e-5)
    assert "win_epsy_trend8" in out and "win_epsy_trend9" not in out


def test_fundamental_windows_cover_each_ratio_over_twelve_months():
    rng = np.random.default_rng(2)
    fund = pd.DataFrame({f"fr_{r}_b{n}mo": rng.normal(size=20) for r in ("bm", "roa") for n in range(1, 13)})
    out = fundamental_windows(fund)
    assert out.shape == (20, 2 * 22)
    M = fund[[f"fr_bm_b{n}mo" for n in range(1, 13)]].to_numpy()
    np.testing.assert_allclose(out["win_fr_bm_trend12"], ops.agg_trend(M, 12), rtol=1e-5)
    np.testing.assert_allclose(out["win_fr_roa_vol2"],
                               ops.agg_std(fund[[f"fr_roa_b{n}mo" for n in range(1, 13)]].to_numpy(), 2), rtol=1e-5)
