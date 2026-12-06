import numpy as np
import pytest

from theory_induction.experiment import RESTRICTED_COLUMNS, RESTRICTED_FAMILIES
from theory_induction.expr import parse
from theory_induction.fit import SEARCH_FOLDS, _controls, cv_r2, fit_inner, r2
from theory_induction.frame import Frame
from theory_induction.gate import UnitsGate
from dataclasses import replace

from theory_induction.search import KEEP, GAConfig, crossover, mutate, run_search, run_search_restarts
from theory_induction.spines import MAX_UNARY, SPINES, AggFill, Genome, random_genome
from theory_induction.synth import PlantedSpec, make_synthetic_panel

COLUMNS, FAMILIES = RESTRICTED_COLUMNS, RESTRICTED_FAMILIES


@pytest.fixture(scope="module")
def planted(vocab):
    df = make_synthetic_panel(1500, 30, PlantedSpec(), seed=21)
    return df, Frame(df, vocab)


def test_mutation_and_crossover_keep_genomes_valid(vocab):
    rng = np.random.default_rng(0)
    for _ in range(300):
        a = random_genome(rng, vocab, columns=COLUMNS, families=FAMILIES)
        b = random_genome(rng, vocab, spine=a.spine, columns=COLUMNS, families=FAMILIES)
        for child in (mutate(a, rng, vocab, COLUMNS, FAMILIES), crossover(a, b, rng)):
            slots = SPINES[child.spine].slots
            assert len(child.fills) == len(slots)
            for slot, fill in zip(slots, child.fills):
                assert isinstance(fill, AggFill) == (slot == "A")
            assert len(child.unary) <= MAX_UNARY
            assert all(0 <= i < len(slots) for i, _ in child.unary)
        assert crossover(a, b, rng).spine == a.spine


def test_spine_move_carries_as_many_fills_as_fit(vocab):
    rng = np.random.default_rng(3)
    g = Genome("damped_agg", (AggFill("decay", "WALK__theory_sticky_q"), "fe_q_b1qtr"))
    shrank = False
    for _ in range(200):
        child = mutate(g, rng, vocab, COLUMNS, FAMILIES, move="spine")
        slots = SPINES[child.spine].slots
        assert child.spine != g.spine
        if "A" in slots:
            assert AggFill("decay", "WALK__theory_sticky_q") in child.fills
        if "v" in slots:
            assert "fe_q_b1qtr" in child.fills
        shrank |= len(slots) < 2
    assert shrank  # moves to smaller spines must stay possible


def test_crossover_requires_same_spine(vocab):
    rng = np.random.default_rng(1)
    a = Genome("gap_vv", ("Fq1_b1qtr", "Fq2_b1qtr"))
    b = Genome("prod_vv", ("Fq1_b1qtr", "Fq2_b1qtr"))
    with pytest.raises(ValueError):
        crossover(a, b, rng)


def test_units_gate(vocab):
    gate = UnitsGate()
    assert gate.p_bind(Genome("gap_vv", ("prc_t_b1mo", "numup_aq_q1_b0mo")), vocab) == 0.0
    assert gate.p_bind(Genome("gap_vv", ("Fq1_b1qtr", "EPS_quarter_b0qtr")), vocab) == 1.0
    assert gate.p_bind(Genome("ratio_vv", ("prc_t_b1mo", "numup_aq_q1_b0mo")), vocab) == 1.0
    bad_news = Genome("damped_agg", (AggFill("decay", "WALK__theory_sticky_q"), "fe_q_b1qtr"))
    assert gate.p_bind(bad_news, vocab) == 1.0
    assert gate.p_bind(Genome("gap_av", (AggFill("mean", "WALK__ret_t"), "Fq2_b1qtr")), vocab) == 0.0


def test_units_gate_transcendental_ops(vocab):
    gate = UnitsGate()
    on = lambda col, op: gate.p_bind(Genome("single_col", (col,), unary=((0, op),)), vocab)  # noqa: E731
    assert on("theory_sticky_q_b0qtr", "exp") == 0.0  # exp of dollars per share
    assert on("Fq3_b1qtr", "log") == 0.0  # log of a signed EPS level
    assert on("ret_t_b1mo", "exp") == 1.0
    assert on("prc_t_b1mo", "log") == 1.0
    assert on("numest_aq_q1_b0mo", "log") == 1.0
    assert gate.p_bind(Genome("sgated_other_v", ("Fq2_b1qtr", "fe_q_b1qtr")), vocab) == 1.0


def small_config(**kw):
    base = dict(pop_size=60, n_generations=25, elite=20, n_immigrants=8, row_subsample=8000, seed=0)
    base.update(kw)
    return GAConfig(**base)


def test_search_is_deterministic_and_monotone(planted, vocab):
    df, frame = planted
    cfg = small_config(pop_size=20, n_generations=4, elite=8, n_immigrants=4, local_search_top=0)
    args = (frame, df["mhat"].to_numpy(), df["fold"].to_numpy(), vocab, UnitsGate(), cfg)
    a = run_search(*args, columns=COLUMNS, families=FAMILIES)
    b = run_search(*args, columns=COLUMNS, families=FAMILIES)
    assert a.best.expr == b.best.expr and a.best.r2_cv == b.best.r2_cv
    assert all(x <= y + 1e-12 for x, y in zip(a.history, a.history[1:]))
    assert all(c.p_bind >= KEEP for c in a.frontier)


TINY_COLUMNS = ["theory_sticky_q_b0qtr", "fe_q_b1qtr", "fe_q_b2qtr", "Fq2_b1qtr", "yhat_q_h1_b0qtr",
                "EPS_quarter_b0qtr", "ret_t_b1mo", "prc_t_b1mo", "numest_aq_q1_b0mo", "stdev_aq_q1_b0mo"]
TINY_FAMILIES = ["WALK__theory_sticky_q", "WALK__fe_q", "WALK__ret_t", "WALK__prc_t"]


def ceiling(df):
    """R^2 of the true planted signal against the black box on the search folds."""
    rows = np.isin(df["fold"].to_numpy(), SEARCH_FOLDS)
    return r2(df["mhat"].to_numpy()[rows], df["signal"].to_numpy()[rows])


def assert_recovered(res, df):
    assert res.best.r2_cv >= 0.95 * ceiling(df)
    fams = {f.family for f in res.best.genome.fills if isinstance(f, AggFill)}
    cols = {f for f in res.best.genome.fills if isinstance(f, str)}
    assert "WALK__theory_sticky_q" in fams, res.best.expr
    assert cols & {"fe_q_b1qtr", "theory_adaptive_q_b0qtr"}, res.best.expr


def test_small_budget_search_finds_the_sticky_mechanism(planted, vocab):
    """What a 40 x 15 search reliably does (measured over 6 seeds): find the sticky mechanism at >= 90% of the
    ceiling. Exact recovery of the bad-news gate at this budget is seed-dependent (1 of 6 seeds), so it is
    checked in the slow suite with a larger budget and restarts."""
    df, frame = planted
    res = run_search(frame, df["mhat"].to_numpy(), df["fold"].to_numpy(), vocab, UnitsGate(),
                     small_config(pop_size=40, n_generations=15, elite=12, n_immigrants=6),
                     columns=TINY_COLUMNS, families=TINY_FAMILIES)
    assert res.best.r2_cv >= 0.90 * ceiling(df)
    assert "theory_sticky_q" in res.best.expr


def test_restarts_combine_seeds(planted, vocab):
    df, frame = planted
    cfg = small_config(pop_size=12, n_generations=2, elite=4, n_immigrants=2, local_search_top=0)
    args = (frame, df["mhat"].to_numpy(), df["fold"].to_numpy(), vocab, UnitsGate())
    singles = [run_search(*args, replace(cfg, seed=s), columns=TINY_COLUMNS, families=TINY_FAMILIES)
               for s in (0, 1)]
    multi = run_search_restarts(*args, cfg, seeds=(0, 1), columns=TINY_COLUMNS, families=TINY_FAMILIES)
    assert multi.best.r2_cv == max(r.best.r2_cv for r in singles)
    union = {c.expr for r in singles for c in r.frontier}
    assert {c.expr for c in multi.frontier} <= union


@pytest.mark.slow
def test_search_recovers_planted_theory_small_vocabulary(planted, vocab):
    df, frame = planted
    res = run_search_restarts(frame, df["mhat"].to_numpy(), df["fold"].to_numpy(), vocab, UnitsGate(),
                              small_config(pop_size=60, n_generations=30, elite=20, n_immigrants=8),
                              seeds=(0, 1, 2), columns=TINY_COLUMNS, families=TINY_FAMILIES)
    assert_recovered(res, df)


@pytest.mark.slow
def test_search_recovers_planted_theory(planted, vocab):
    df, frame = planted
    res = run_search_restarts(frame, df["mhat"].to_numpy(), df["fold"].to_numpy(), vocab, UnitsGate(),
                              small_config(pop_size=80, n_generations=40, elite=25, n_immigrants=10),
                              seeds=(0, 1, 2), columns=COLUMNS, families=FAMILIES)
    assert_recovered(res, df)


@pytest.mark.slow
def test_search_recovers_planted_theory_full_vocabulary(planted, vocab):
    df, frame = planted
    res = run_search(frame, df["mhat"].to_numpy(), df["fold"].to_numpy(), vocab, UnitsGate(),
                     GAConfig(pop_size=150, n_generations=60, elite=40, n_immigrants=15, row_subsample=8000))
    fams = {f.family for f in res.best.genome.fills if isinstance(f, AggFill)}
    assert "WALK__theory_sticky_q" in fams


def test_pareto_matches_brute_force():
    from theory_induction.search import Candidate, pareto
    rng = np.random.default_rng(5)
    cands = [Candidate(Genome("single_col", ("Fq1_b1qtr",)), f"e{i}", float(r), float(p), {})
             for i, (r, p) in enumerate(zip(rng.choice(20, 300) / 20, rng.choice(10, 300) / 10))]
    brute = {c.expr for c in cands if not any(o.r2_cv >= c.r2_cv and o.p_bind >= c.p_bind and
                                              (o.r2_cv > c.r2_cv or o.p_bind > c.p_bind) for o in cands)}
    assert {(c.r2_cv, c.p_bind) for c in pareto(cands)} == {(c.r2_cv, c.p_bind) for c in cands if c.expr in brute}


def test_neighbors_capped_per_slot():
    from theory_induction.search import neighbors
    g = Genome("gap_vv", ("Fq1_b1qtr", "Fq2_b1qtr"))
    nb = neighbors(g, COLUMNS, FAMILIES, max_per_slot=5, rng=np.random.default_rng(0))
    assert len(nb) == 10
    assert len(neighbors(g, COLUMNS, FAMILIES)) == 2 * (len(COLUMNS) - 1)


@pytest.mark.parametrize("with_controls", [False, True])
def test_rescore_scores_the_frontier_on_every_search_row(planted, vocab, with_controls):
    """GAConfig.rescore_top: the top kept candidates by subsample score are refit and scored on every fold 1-4 row
    with a finite target, and the frontier and best come from those scores. Subsample scores overstate the winners
    of a large search (final run, round 1: frontier 0.35-0.39 on 8k rows, 0.27 refit on all rows), and restarts draw
    different subsamples, so their scores are not comparable until rescored (docs/replication/decisions.md)."""
    df, frame = planted
    y, folds = df["mhat"].to_numpy(), df["fold"].to_numpy()
    controls = df[["theory_sticky_q_b0qtr"]].to_numpy(float) if with_controls else None
    cfg = small_config(pop_size=20, n_generations=3, elite=8, n_immigrants=4, local_search_top=0,
                       row_subsample=3000, rescore_top=12)
    res = run_search(frame, y, folds, vocab, UnitsGate(), cfg, columns=TINY_COLUMNS, families=TINY_FAMILIES,
                     controls=controls)
    rows = np.flatnonzero(np.isin(folds, SEARCH_FOLDS) & np.isfinite(y))
    assert len(rows) > cfg.row_subsample
    sub, ys, fs = frame.take(rows), y[rows], folds[rows]
    C = None if controls is None else _controls(controls, rows)
    base = cv_r2([], sub, ys, fs, {}, controls=C) if C is not None else 0.0
    assert 0 < len(res.frontier) <= cfg.rescore_top
    for c in res.frontier:
        e = parse(c.expr, vocab)
        fit = fit_inner([e], sub, ys, np.arange(len(ys)), mode="search", seed=cfg.seed, controls=C)
        full = cv_r2([e], sub, ys, fs, fit.params, controls=C, X=fit.extras["X"]) - base
        assert c.r2_cv == pytest.approx(full, abs=1e-9), c.expr
    assert res.best.expr == res.frontier[0].expr
    assert res.best.r2_cv == max(c.r2_cv for c in res.frontier)


def test_rescore_off_by_default():
    assert GAConfig().rescore_top == 0
    with pytest.raises(ValueError):
        GAConfig(rescore_top=-1)
