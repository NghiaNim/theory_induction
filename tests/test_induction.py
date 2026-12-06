"""Induction rounds: search under a gate, LLM projection, selection, marginal R^2 (stage 6 of the pipeline design).

A planted synthetic panel, a tiny search, and an echo LLM whose binder returns the candidate it was shown.
"""
import json

import numpy as np
import pytest

from theory_induction import induction
from theory_induction.binding import Prompts, same_class
from theory_induction.experiment import RESTRICTED_COLUMNS, RESTRICTED_FAMILIES
from theory_induction.expr import parse
from theory_induction.fit import cv_r2, design
from theory_induction.frame import Frame
from theory_induction.gate import UnitsGate
from theory_induction.induction import (
    InductionConfig, ProjectedPair, marginal_r2, project, residual_coefficient, run_induction, select,
)
from theory_induction.search import GAConfig, run_search
from theory_induction.synth import PlantedSpec, make_synthetic_panel

PROMPTS = Prompts(binder="BINDER\n\nCTX", proposer="PROPOSER\n\nCTX")
TINY = GAConfig(pop_size=16, n_generations=3, elite=6, n_immigrants=3, row_subsample=3000, local_search_top=1,
                local_search_max=8)


class EchoLLM:
    """Proposer: one mechanism describing the expression; binder: returns that expression (same class)."""

    def __init__(self, empty=False):
        self.empty, self.seen = empty, []

    def complete(self, system, user):
        self.seen.append((system, user))
        msg = json.loads(user)
        if system.startswith("PROPOSER"):
            if self.empty:
                return '{"mechanisms": []}'
            return json.dumps({"mechanisms": [{"theory_id": "echo", "ladder": ["ECHO::" + msg["expression"]]}]})
        return json.dumps({"expr": msg["description"].removeprefix("ECHO::")})


@pytest.fixture(scope="module")
def world(vocab):
    df = make_synthetic_panel(600, 24, PlantedSpec(ret_beta=0.52), seed=4)
    return df, Frame(df, vocab, fill_missing=0.0), df["mhat"].to_numpy(), df["fold"].to_numpy()


def test_residual_coefficient_is_the_joint_ols_coefficient(world, vocab):
    df, frame, y, folds = world
    e = parse("theory_sticky_q_b0qtr", vocab)
    ctrl = design([parse("fe_q_b1qtr", vocab)], frame, {})[:, :1]
    rows = np.isin(folds, [1, 2, 3, 4]) & np.isfinite(y)
    X = np.column_stack([np.ones(rows.sum()), design([e], frame, {})[rows, 0], ctrl[rows, 0]])
    beta = np.linalg.lstsq(X, y[rows], rcond=None)[0]
    assert residual_coefficient(e, {}, frame, y, folds, ctrl) == pytest.approx(beta[1])


def controls_only_cv_r2(y, folds, ctrl):
    """Rotating-fold CV R^2 of the target on an intercept and the controls alone, folds 1-4."""
    rows = np.flatnonzero(np.isin(folds, [1, 2, 3, 4]) & np.isfinite(y))
    X, ys, fs = np.column_stack([np.ones(len(rows)), ctrl[rows]]), y[rows], folds[rows]
    pred = np.empty(len(rows))
    for f in (1, 2, 3, 4):
        tr, te = fs != f, fs == f
        pred[te] = X[te] @ np.linalg.lstsq(X[tr], ys[tr], rcond=None)[0]
    return 1 - np.sum((ys - pred) ** 2) / np.sum((ys - ys.mean()) ** 2)


def test_marginal_r2_subtracts_the_controls(world, vocab):
    df, frame, y, folds = world
    e = parse("agg_min(WALK__ret_t, k=3) * abs(Fq2_b1qtr)", vocab)
    ctrl = design([parse("theory_sticky_q_b0qtr", vocab)], frame, {})
    params, r2m = marginal_r2([e], frame, y, folds, ctrl)
    full = cv_r2([e], frame, y, folds, params, controls=ctrl)
    base = controls_only_cv_r2(y, folds, ctrl)
    assert r2m == pytest.approx(full - base)
    _, alone = marginal_r2([e], frame, y, folds, None)
    assert alone == pytest.approx(cv_r2([e], frame, y, folds, {}))


def pair(r2, nodes, name="p"):
    return ProjectedPair(description=name, theory_id=name, expr_text="fe_q_b1qtr", params={}, r2_marginal=r2,
                         nodes=nodes, source_expr="fe_q_b1qtr")


def test_select_prefers_simpler_pairs_at_nearly_the_same_fit():
    assert select([], 0.001) is None
    assert select([pair(0.10, 9, "a"), pair(0.05, 3, "b")], 0.001).theory_id == "a"
    assert select([pair(0.1000, 9, "a"), pair(0.0995, 3, "b")], 0.001).theory_id == "b"
    assert select([pair(0.10, 5, "a"), pair(0.10, 5, "b")], 0.001).theory_id == "a"


def test_project_binds_each_frontier_candidate_and_refits(world, vocab):
    df, frame, y, folds = world
    res = run_search(frame, y, folds, vocab, UnitsGate(), TINY, columns=RESTRICTED_COLUMNS,
                     families=RESTRICTED_FAMILIES)
    llm = EchoLLM()
    pairs = project(res.frontier, llm, PROMPTS, frame, y, folds, vocab, None, max_n=3)
    n = min(3, len(res.frontier))
    assert 1 <= len(pairs) <= n
    best = max(res.frontier, key=lambda c: c.r2_cv)
    assert any(same_class(parse(p.expr_text, vocab), parse(best.expr, vocab)) for p in pairs)
    proposals = [json.loads(u) for s, u in llm.seen if s.startswith("PROPOSER")]
    assert len(proposals) == n and all("fitted_residual_coefficient" in m for m in proposals)
    assert all(np.isfinite(p.r2_marginal) and p.nodes > 0 for p in pairs)


def test_run_induction_rounds_controls_checkpoints_and_resume(world, vocab, tmp_path, monkeypatch):
    df, frame, y, folds = world
    cfg = InductionConfig(rounds=2, restarts=1, ga=TINY, frontier_max=2, min_gain=-1.0)
    found = run_induction(cfg, frame, y, folds, vocab, UnitsGate(), EchoLLM(), PROMPTS, tmp_path,
                          columns=RESTRICTED_COLUMNS, families=RESTRICTED_FAMILIES)
    assert [t.round for t in found] == [1, 2]
    assert (tmp_path / "round_1.json").exists() and (tmp_path / "round_2.json").exists()
    spec = json.loads((tmp_path / "theories.json").read_text())
    assert [s["round"] for s in spec] == [1, 2] and all({"name", "exprs", "init"} <= set(s) for s in spec)
    # Round 2 maximized marginal R^2 over round 1's theory.
    e1 = parse(found[0].expr, vocab)
    ctrl = design([e1], frame, found[0].params)[:, :1]
    _, want = marginal_r2([parse(found[1].expr, vocab)], frame, y, folds, ctrl, init=found[1].params)
    assert found[1].r2_marginal == pytest.approx(want, abs=1e-3)
    calls = []
    monkeypatch.setattr(induction, "run_search_restarts", lambda *a, **k: calls.append(1))
    again = run_induction(cfg, frame, y, folds, vocab, UnitsGate(), EchoLLM(), PROMPTS, tmp_path,
                          columns=RESTRICTED_COLUMNS, families=RESTRICTED_FAMILIES)
    assert calls == [] and [t.expr for t in again] == [t.expr for t in found]


def test_run_induction_stops_when_nothing_binds(world, vocab, tmp_path):
    df, frame, y, folds = world
    cfg = InductionConfig(rounds=3, restarts=1, ga=TINY, frontier_max=2)
    found = run_induction(cfg, frame, y, folds, vocab, UnitsGate(), EchoLLM(empty=True), PROMPTS, tmp_path,
                          columns=RESTRICTED_COLUMNS, families=RESTRICTED_FAMILIES)
    assert found == [] and (tmp_path / "round_1.json").exists() and not (tmp_path / "round_2.json").exists()


def test_induction_rescores_the_search_frontier_on_all_rows():
    """The adopted search rescores each restart's 200 best kept candidates on every fold 1-4 row before the frontier
    goes to the proposer (docs/replication/decisions.md, final run 2026-12-05)."""
    assert InductionConfig().ga.rescore_top == 200
