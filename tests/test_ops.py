import numpy as np
import pytest

from theory_induction import ops

nan = np.nan


def a(*x):
    return np.array(x, dtype=float)


def test_pdiv_protected():
    assert ops.pdiv(a(1.0), a(1e-7))[0] == 1.0
    assert ops.pdiv(a(1.0), a(2.0))[0] == 0.5
    assert ops.pdiv(a(3.0), a(-1e-6))[0] == -3e6  # |b| >= 1e-6 divides


def test_log_protected():
    assert ops.log_(a(0.0))[0] == pytest.approx(-10.0)
    assert ops.log_(a(-3.0))[0] == pytest.approx(-10.0)
    assert ops.log_(a(np.e))[0] == pytest.approx(1.0)


def test_gate_and_sgate():
    assert ops.gate(a(2.0), a(2.0))[0] == 1.0
    assert ops.gate(a(1.0), a(2.0))[0] == 0.0
    x = a(-1.0, -0.01, 0.01, 1.0)
    assert np.array_equal(ops.sgate(x, 0.0, 1e-9), ops.gate(x, np.zeros(4)))
    assert ops.sgate(a(0.0), 0.0, 1.0)[0] == pytest.approx(0.5)
    assert ops.sgate(a(0.0), 0.0, -1.0)[0] == pytest.approx(0.5)  # |s|


def test_dead_zone():
    assert ops.dead(a(0.003), 0.005)[0] == 0.0
    assert ops.dead(a(-0.01), 0.005)[0] == pytest.approx(-0.005)
    assert ops.dead(a(0.02), -0.005)[0] == pytest.approx(0.015)  # |c|


def test_sign_square_abs():
    assert np.array_equal(ops.sign(a(-2.0, 0.0, 3.0)), a(-1.0, 0.0, 1.0))
    assert ops.square(a(-3.0))[0] == 9.0
    assert ops.abs_(a(-3.0))[0] == 3.0


def test_no_infinities():
    assert np.isnan(ops.exp_(a(1000.0))[0])
    assert np.isnan(ops.mul(a(1e300), a(1e300))[0])
    assert np.isnan(ops.pdiv(a(1e308), a(1e-5))[0])  # overflow -> NaN, never inf
    assert np.isnan(ops.square(a(1e200))[0])


@pytest.mark.parametrize("fn", [ops.sign, ops.abs_, ops.square, ops.exp_, ops.log_])
def test_unary_nan_propagates(fn):
    assert np.isnan(fn(a(nan))[0])


@pytest.mark.parametrize("fn", [ops.add, ops.sub, ops.mul, ops.pdiv, ops.gate])
def test_binary_nan_propagates(fn):
    assert np.isnan(fn(a(nan), a(1.0))[0])
    assert np.isnan(fn(a(1.0), a(nan))[0])


def test_sgate_dead_nan_propagate():
    assert np.isnan(ops.sgate(a(nan), 0.0, 1.0)[0])
    assert np.isnan(ops.dead(a(nan), 0.1)[0])


F = np.array([[3.0, 2.0, 1.0, 10.0]])  # newest first


def test_window_aggregates():
    assert ops.agg_mean(F, 3)[0] == pytest.approx(2.0)
    assert ops.agg_max(F, 3)[0] == 3.0
    assert ops.agg_min(F, 3)[0] == 1.0
    assert ops.agg_range(F, 3)[0] == 2.0
    assert ops.agg_std(np.array([[1.0, 3.0]]), 2)[0] == pytest.approx(1.0)  # population sd


def test_trend_is_slope_oldest_to_newest():
    assert ops.agg_trend(F, 3)[0] == pytest.approx(1.0)
    assert ops.agg_trend(np.array([[1.0, 2.0, 3.0]]), 3)[0] == pytest.approx(-1.0)


def test_k_clipped_to_family_size():
    assert ops.agg_mean(F, 1)[0] == pytest.approx(2.5)  # k -> 2
    assert ops.agg_mean(F, 99)[0] == pytest.approx(4.0)  # k -> 4


def test_decay_weights():
    x = np.array([[1.0, 2.0, 4.0]])
    assert ops.agg_decay(x, 0.5)[0] == pytest.approx(3.0 / 1.75)
    assert ops.agg_decay(x, -0.5)[0] == pytest.approx(-1.0 / 1.75)
    assert ops.agg_decay(x, 0.0)[0] == pytest.approx(1.0)  # newest member
    assert ops.agg_decay(x, 1.0)[0] == pytest.approx(7.0 / 3.0)  # plain mean


def test_decay_clips_c():
    x = np.array([[1.0, 2.0, 4.0]])
    assert ops.agg_decay(x, 1e6)[0] == pytest.approx(ops.agg_decay(x, 50.0)[0])


def test_missing_members_dropped_and_renormalized():
    assert ops.agg_mean(np.array([[1.0, nan, 3.0]]), 3)[0] == pytest.approx(2.0)
    assert ops.agg_decay(np.array([[1.0, nan, 4.0]]), 0.5)[0] == pytest.approx((1 + 1) / 1.25)


def test_two_point_aggregates_need_two_finite_members():
    one = np.array([[5.0, nan, nan]])
    for fn in (ops.agg_trend, ops.agg_std, ops.agg_range):
        assert np.isnan(fn(one, 3)[0])
    for fn in (ops.agg_mean, ops.agg_max, ops.agg_min):
        assert fn(one, 3)[0] == 5.0
    assert ops.agg_decay(one, 0.3)[0] == 5.0
    assert np.isnan(ops.agg_mean(np.array([[nan, nan]]), 2)[0])


def test_aggregates_treat_inf_as_missing():
    row = np.array([[np.inf, 1.0, 2.0]])
    assert ops.agg_mean(row, 3)[0] == pytest.approx(1.5)
    assert ops.agg_std(row, 3)[0] == pytest.approx(0.5)
    assert ops.agg_decay(row, 1.0)[0] == pytest.approx(1.5)


def test_decay_parts_match_direct():
    F = np.array([[1.0, np.nan, 4.0], [np.nan, np.nan, np.nan]])
    ok = np.isfinite(F)
    direct = ops.agg_decay(F, -0.4)
    parts = ops.agg_decay_parts(np.where(ok, F, 0.0), ok.astype(float), ok.any(axis=1), -0.4)
    np.testing.assert_array_equal(np.isnan(direct), np.isnan(parts))
    np.testing.assert_allclose(direct[0], parts[0])
