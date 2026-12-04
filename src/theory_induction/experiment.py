"""Multi-round induction on a planted synthetic panel (the end-to-end experiment of workstream 1).

Round 1 searches against the black box; round r maximizes marginal R^2 over the theories found so far, which
enter the regression as fixed controls (paper section 4.7). The best search candidate stands in for the LLM projection and
researcher selection, which arrive with the LLM workstream. Everything found is then scored on fold 5 against
the forecast revision, alongside the five known theories, the paper's published forms of the planted terms,
and the true planted signal. Those final fits are independent of each other, so with `GAConfig.n_jobs > 1` they run in
worker processes too; the report is the same.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .expr import Expr, parse
from .fit import SCORE_FOLD, design, eval_r2, joint_params, r2
from .frame import Frame
from .gate import UnitsGate
from .paper_theories import ALL_FIVE, KNOWN, PUBLISHED, PUBLISHED_FOLD5
from .search import GAConfig, compact_frame, frame_from_compact, run_search_restarts, worker_pool
from .synth import PlantedSpec, make_synthetic_panel
from .vocab import Vocabulary, quarterly_vocabulary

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
    ret_beta: float = PUBLISHED_FOLD5["worst_recent_return"]["beta"]
    rounds: int = 2
    seed: int = 0
    vocab: str = "restricted"  # "restricted" (40 columns, 10 families) or "full" (765, 89)
    restarts: int = 1  # seeds per round, combined as in the paper's reruns (fn 26)
    ga: GAConfig = field(default_factory=lambda: GAConfig(pop_size=60, n_generations=30, elite=20,
                                                          n_immigrants=8, row_subsample=8000))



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
        expr = parse(best.expr, v)
        found.append((expr, best.params))
        rounds.append({
            "round": r + 1, "expr": best.expr, "spine": best.genome.spine, "r2_cv_marginal": best.r2_cv,
            "families": sorted(expr.families), "columns": sorted(expr.columns),
            "params": best.params, "history": res.history, "n_evaluated": res.n_evaluated,
        })

    test = folds == SCORE_FOLD
    fold5 = {"true_signal": r2(dF[test], signal[test]), "mhat": r2(dF[test], mhat[test])}
    fold5.update(_score(_final_fits(found, v), frame, v, dF, folds, cfg.ga.n_jobs))
    denom = fold5["mhat"] - fold5["known_all_five"]
    fold5["gap_closed"] = (fold5["induced_joint"] - fold5["known_all_five"]) / denom if denom > 0 else float("nan")

    report = {"config": asdict(cfg), "rounds": rounds, "fold5": fold5}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, default=lambda o: o.item())  # numpy scalars -> Python numbers
    (out / "report.json").write_text(text)
    return json.loads(text)


# ------------------------------------------------------------- final fold-5 scoring


@dataclass(frozen=True)
class _FinalFit:
    """One fold-5 score: `eval_r2(exprs, frame, dF, folds, init=init, params=params).r2`, reported as `key`."""
    key: str
    exprs: list[Expr]
    init: dict[str, float] | None = None
    params: dict[str, float] | None = None


def _final_fits(found: list[tuple[Expr, dict]], v: Vocabulary) -> list[_FinalFit]:
    """The report's fold-5 fits, in its key order: each induced theory alone (from its round's constants), all of
    them jointly, the five known theories one by one and together, and the published planted forms."""
    fits = [_FinalFit(f"induced_{i + 1}_alone", [e], init=p) for i, (e, p) in enumerate(found)]
    fits.append(_FinalFit("induced_joint", [e for e, _ in found], init=joint_params([p for _, p in found])))
    fits += [_FinalFit(f"known_{name}", [parse(s, v) for s in srcs]) for name, srcs in KNOWN.items()]
    fits.append(_FinalFit("known_all_five", [parse(s, v) for s in ALL_FIVE]))
    pub = [parse(PUBLISHED[k], v) for k in ("sticky_unless_bad_news", "worst_recent_return")]
    fits += [_FinalFit("published_bad_news_sticky", pub[:1]), _FinalFit("published_worst_recent_return", pub[1:]),
             _FinalFit("published_both", pub)]
    return fits


def _score(fits: list[_FinalFit], frame: Frame, v: Vocabulary, y: np.ndarray, folds: np.ndarray,
           n_jobs: int) -> dict[str, float]:
    """Fold-5 R^2 of each fit, in order. With n_jobs > 1 the fits (independent of each other) run in
    min(n_jobs, len(fits)) worker processes; each gets the columns they use on all rows, once."""
    if n_jobs == 1:
        return {f.key: eval_r2(f.exprs, frame, y, folds, init=f.init, params=f.params).r2 for f in fits}
    exprs = [e for f in fits for e in f.exprs]
    columns, families = (sorted(set().union(*(getattr(e, a) for e in exprs))) for a in ("columns", "families"))
    data = dict(compact_frame(frame, v, columns, families), y=y, folds=folds)
    with worker_pool(min(n_jobs, len(fits)), _init_scoring_worker, (data,)) as pool:
        return {f.key: score for f, score in zip(fits, pool.map(_score_in_worker, fits))}


_SCORING_DATA: tuple[Frame, np.ndarray, np.ndarray] | None = None  # set in each worker by _init_scoring_worker


def _init_scoring_worker(data: dict) -> None:
    global _SCORING_DATA
    threadpool_limits(1)  # one BLAS thread per worker, as in the search's workers
    _SCORING_DATA = (frame_from_compact(data), data["y"], data["folds"])


def _score_in_worker(f: _FinalFit) -> float:
    frame, y, folds = _SCORING_DATA
    return eval_r2(f.exprs, frame, y, folds, init=f.init, params=f.params).r2
