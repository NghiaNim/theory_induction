"""Multi-round induction on a planted synthetic panel (the end-to-end experiment of workstream 1).

Round 1 searches against the black box; round r maximizes marginal R^2 over the theories found so far, which
enter the regression as fixed controls (paper section 4.7). The best search candidate stands in for the LLM projection and
researcher selection, which arrive with the LLM workstream. Everything found is then scored on fold 5 against
the forecast revision, alongside the five known theories, the paper's published forms of the planted terms,
and the true planted signal.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .expr import parse
from .fit import design, eval_r2, r2
from .frame import Frame
from .gate import UnitsGate
from .paper_theories import ALL_FIVE, KNOWN, PUBLISHED
from .search import GAConfig, run_search_restarts
from .spines import AggFill
from .synth import PlantedSpec, make_synthetic_panel
from .vocab import quarterly_vocabulary

RESTRICTED_COLUMNS = [
    "theory_sticky_q_b0qtr", "theory_sticky_q_b1qtr", "theory_fire_q_b0qtr", "theory_adaptive_q_b0qtr",
    "theory_diagnostic_q_b0qtr", "theory_constant_gain_q_b0qtr", "fe_q_b1qtr", "fe_q_b2qtr", "fe_q_b3qtr",
    "Fq1_b1qtr", "Fq2_b1qtr", "Fq3_b1qtr", "Fq2_b2qtr", "yhat_q_h1_b0qtr", "yhat_q_h2_b0qtr",
    "yhat_q_h1_b1qtr", "EPS_quarter_b0qtr", "EPS_quarter_b1qtr", "EPS_quarter_b4qtr", "F_aq_q1_b3mo",
    "F_aq_q2_b0mo", "drev_aq_q2_b0mo", "drev_aq_q2_b1mo", "forecast_revision_q_b1qtr",
    "forecast_revision_q_b2qtr", "ret_t_b1mo", "ret_t_b2mo", "ret_t_b3mo", "prc_t_b1mo", "prc_t_b4mo",
    "numest_aq_q1_b0mo", "numup_aq_q1_b0mo", "numdown_aq_q1_b0mo", "stdev_aq_q1_b0mo", "range_aq_q1_b0mo",
    "meanmed_aq_q1_b0mo", "stdev_aq_q2_b0mo", "numest_aq_q2_b0mo", "EPS_annual_b0yr", "fe_y_b1yr",
]
RESTRICTED_FAMILIES = [
    "WALK__theory_sticky_q", "WALK__theory_fire_q", "WALK__fe_q", "WALK__ret_t", "WALK__prc_t",
    "WALK__forecast_revision_q", "WALK__drev_aq_q2", "WALK__EPS_quarter", "WALK__stdev_aq_q1",
    "WALK__numest_aq_q1",
]


@dataclass(frozen=True)
class ExperimentConfig:
    n_firms: int = 2000
    n_quarters: int = 40
    ret_beta: float = 0.52
    rounds: int = 2
    seed: int = 0
    vocab: str = "restricted"  # "restricted" (40 columns, 10 families) or "full" (765, 89)
    restarts: int = 1  # seeds per round, combined as in the paper's reruns (fn 26)
    ga: GAConfig = field(default_factory=lambda: GAConfig(pop_size=60, n_generations=30, elite=20,
                                                          n_immigrants=8, row_subsample=8000))


def _floatify(x):
    if isinstance(x, dict):
        return {k: _floatify(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_floatify(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def run_experiment(cfg: ExperimentConfig, out_dir: str | Path) -> dict:
    v = quarterly_vocabulary()
    df = make_synthetic_panel(cfg.n_firms, cfg.n_quarters, PlantedSpec(ret_beta=cfg.ret_beta), cfg.seed)
    frame = Frame(df, v)
    folds = df["fold"].to_numpy()
    mhat, dF, signal = (df[c].to_numpy() for c in ("mhat", "dF", "signal"))
    columns, families = (RESTRICTED_COLUMNS, RESTRICTED_FAMILIES) if cfg.vocab == "restricted" else (None, None)

    found, rounds = [], []
    for r in range(cfg.rounds):
        # Marginal R^2 over the theories already found: earlier theories enter as fixed controls.
        controls = np.column_stack([design([e], frame, p)[:, 0] for e, p in found]) if found else None
        seeds = [cfg.seed + 100 * r + k for k in range(cfg.restarts)]
        res = run_search_restarts(frame, mhat, folds, v, UnitsGate(), cfg.ga, seeds,
                                  columns=columns, families=families, controls=controls)
        best = res.best
        found.append((parse(best.expr, v), best.params))
        rounds.append({
            "round": r + 1, "expr": best.expr, "spine": best.genome.spine, "r2_cv_marginal": best.r2_cv,
            "families": sorted({f.family for f in best.genome.fills if isinstance(f, AggFill)}),
            "columns": sorted({f for f in best.genome.fills if isinstance(f, str)}),
            "params": best.params, "history": res.history, "n_evaluated": res.n_evaluated,
        })

    test = folds == 5
    exprs = [e for e, _ in found]
    init = {f"e{i}:{k}": val for i, (_, p) in enumerate(found) for k, val in p.items()} if len(found) > 1 \
        else dict(found[0][1])
    fold5 = {"true_signal": r2(dF[test], signal[test]), "mhat": r2(dF[test], mhat[test])}
    for i, (e, p) in enumerate(found):
        fold5[f"induced_{i + 1}_alone"] = eval_r2([e], frame, dF, folds, init=p).r2
    fold5["induced_joint"] = eval_r2(exprs, frame, dF, folds, init=init).r2
    for name, srcs in KNOWN.items():
        fold5[f"known_{name}"] = eval_r2([parse(s, v) for s in srcs], frame, dF, folds).r2
    fold5["known_all_five"] = eval_r2([parse(s, v) for s in ALL_FIVE], frame, dF, folds).r2
    pub = [parse(PUBLISHED[k], v) for k in ("sticky_unless_bad_news", "worst_recent_return")]
    fold5["published_bad_news_sticky"] = eval_r2(pub[:1], frame, dF, folds).r2
    fold5["published_worst_recent_return"] = eval_r2(pub[1:], frame, dF, folds).r2
    fold5["published_both"] = eval_r2(pub, frame, dF, folds).r2
    denom = fold5["mhat"] - fold5["known_all_five"]
    fold5["gap_closed"] = (fold5["induced_joint"] - fold5["known_all_five"]) / denom if denom > 0 else float("nan")

    report = _floatify({"config": asdict(cfg), "rounds": rounds, "fold5": fold5})
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report
