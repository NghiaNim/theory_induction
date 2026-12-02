"""The paper's five known theories (Table A3) and ten induced theories (Table A14) as vocabulary expressions.

Each known theory is a list of regressors entering one linear regression (diagnostic = FIRE term + its own term).
Published theories carry the fold-5 constants of Table A16 (outer beta and intercept for reference).

Bindings used (quarter t row):
  g_{t-j}                  = theory_sticky_q_b{j}qtr  (Ê_{t-j}[Y_{t-j+1}] - F_{t-j-1}[Y_{t-j+1}])
  Ê_{t-j} - Ê_{t-j-1}      = theory_fire_q_b{j}qtr
  e_t = Y_t - F_{t-1}[Y_t] = fe_q_b1qtr
  F_{t-1}[Y_{t+1}]         = Fq2_b1qtr (the default unit scaler)
  F_{t-1,-m}[Y_t]          = F_aq_q1_b{m}mo;  monthly revisions of F[Y_{t+1}] = WALK__drev_aq_q2
  ΔF_{t-1}, ΔF_{t-2}, ...  = WALK__forecast_revision_q
"""
from __future__ import annotations

KNOWN: dict[str, list[str]] = {
    "fire": ["theory_fire_q_b0qtr"],
    "adaptive": ["theory_adaptive_q_b0qtr"],
    "sticky": ["theory_sticky_q_b0qtr"],
    "diagnostic": ["theory_fire_q_b0qtr", "theory_diagnostic_q_b0qtr"],
    "constant_gain": ["theory_constant_gain_q_b0qtr"],
}
# The paper's combined regression: beta1 FIRE + beta2 adaptive + beta3 sticky + beta4 diagnostic-only + beta5 CG.
ALL_FIVE: list[str] = ["theory_fire_q_b0qtr", "theory_adaptive_q_b0qtr", "theory_sticky_q_b0qtr",
                       "theory_diagnostic_q_b0qtr", "theory_constant_gain_q_b0qtr"]

PUBLISHED: dict[str, str] = {
    "hd_sticky": "agg_decay(WALK__theory_sticky_q, c=c1)",
    "hd_rational": "agg_decay(WALK__theory_fire_q, c=c1)",
    "rational_update_volatility": "agg_std(WALK__theory_fire_q, k=k1)",
    "worst_recent_return": "agg_min(WALK__ret_t, k=k1) * abs(Fq2_b1qtr)",
    "stale_forecast_level": "F_aq_q1_b3mo",
    "saturating_error_correction": "abs(Fq2_b1qtr) * sgate(fe_q_b1qtr / abs(Fq2_b1qtr), c1, c2)",
    "fixed_target_revision_momentum": "agg_mean(WALK__drev_aq_q2, k=k1)",
    "price_trend": "agg_trend(WALK__prc_t, k=k1) / prc_t_b1mo * abs(Fq2_b1qtr)",
    "rolling_target_revision_momentum": "agg_decay(WALK__forecast_revision_q, c=c1)",
    "sticky_unless_bad_news": "agg_decay(WALK__theory_sticky_q, c=c1) * (1 + c2 * gate(-fe_q_b1qtr, c3))",
}

# Table A16 (each theory alone vs ΔF, fold 5). beta = outer coefficient, intercept = fit intercept.
PUBLISHED_FOLD5: dict[str, dict] = {
    "hd_sticky": {"params": {"c1": 0.2392}, "beta": 0.3914, "intercept": -0.01633},
    "hd_rational": {"params": {"c1": 0.2958}, "beta": 0.5273, "intercept": -0.03068},
    "rational_update_volatility": {"params": {"k1": 4}, "beta": -0.2183, "intercept": -0.01616},
    "worst_recent_return": {"params": {"k1": 3}, "beta": 0.5215, "intercept": -0.01104},
    "stale_forecast_level": {"params": {}, "beta": -0.03494, "intercept": -0.01798},
    "saturating_error_correction": {"params": {"c1": 0.869, "c2": 0.25}, "beta": 0.4808, "intercept": -0.04246},
    "fixed_target_revision_momentum": {"params": {"k1": 2}, "beta": 0.4209, "intercept": -0.0272},
    "price_trend": {"params": {"k1": 4}, "beta": 0.532, "intercept": -0.02836},
    "rolling_target_revision_momentum": {"params": {"c1": 0.3045}, "beta": 0.3926, "intercept": -0.02034},
    "sticky_unless_bad_news": {"params": {"c1": 0.2453, "c2": 0.541, "c3": 0.05}, "beta": 0.3141,
                               "intercept": -0.01346},
}
