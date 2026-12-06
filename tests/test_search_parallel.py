"""Parallel candidate evaluation (GAConfig.n_jobs): it must change speed, never results.

Parallel: the fits within one batch (initial population, a generation's local-search neighbours, its children and
immigrants), which depend only on the formula and the data. Serial: candidate generation (one RNG stream, in a fixed
order), generations, local search before children (children's parents include its results), rounds, restarts.
"""
import importlib.util
import multiprocessing
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from theory_induction.experiment import RESTRICTED_COLUMNS, RESTRICTED_FAMILIES
from theory_induction.frame import Frame
from theory_induction.gate import UnitsGate
from theory_induction.search import GAConfig, run_search, run_search_restarts
from theory_induction.synth import PlantedSpec, make_synthetic_panel

REPO = Path(__file__).resolve().parents[1]
CFG = GAConfig(pop_size=16, n_generations=3, elite=6, n_immigrants=3, row_subsample=3000,
               local_search_top=1, local_search_max=8)


@pytest.fixture(scope="module")
def planted(vocab):
    df = make_synthetic_panel(800, 24, PlantedSpec(), seed=5)
    return df, Frame(df, vocab)


def search(planted, vocab, n_jobs, controls=None, restarts=None, **cfg_kw):
    df, frame = planted
    args = (frame, df["mhat"].to_numpy(), df["fold"].to_numpy(), vocab, UnitsGate())
    cfg = replace(CFG, n_jobs=n_jobs, **cfg_kw)
    kw = dict(columns=RESTRICTED_COLUMNS, families=RESTRICTED_FAMILIES, controls=controls)
    if restarts:
        return run_search_restarts(*args, cfg, seeds=restarts, **kw)
    return run_search(*args, cfg, **kw)


def assert_same(a, b):
    """Same formulas, scores, constants, history and frontier (scores to float round-off)."""
    assert a.best.expr == b.best.expr
    assert a.n_evaluated == b.n_evaluated
    np.testing.assert_allclose(a.history, b.history, rtol=0, atol=1e-10)
    assert sorted(a.best.params) == sorted(b.best.params)
    keys = sorted(a.best.params)
    np.testing.assert_allclose([a.best.params[k] for k in keys], [b.best.params[k] for k in keys],
                               rtol=1e-9, atol=1e-12)
    assert [c.expr for c in a.frontier] == [c.expr for c in b.frontier]
    np.testing.assert_allclose([c.r2_cv for c in a.frontier], [c.r2_cv for c in b.frontier], rtol=0, atol=1e-10)


def test_parallel_search_matches_serial(planted, vocab):
    assert_same(search(planted, vocab, 1), search(planted, vocab, 3))


def test_parallel_search_with_controls_matches_serial(planted, vocab):
    """Round 2+: every candidate is scored on marginal R^2 over a theory already found."""
    df, _ = planted
    controls = df[["theory_sticky_q_b0qtr"]].to_numpy(float)
    assert_same(search(planted, vocab, 1, controls=controls), search(planted, vocab, 3, controls=controls))


def test_parallel_restarts_match_serial(planted, vocab):
    assert_same(search(planted, vocab, 1, restarts=(0, 1)), search(planted, vocab, 3, restarts=(0, 1)))


def test_parallel_rescore_matches_serial(planted, vocab):
    """GAConfig.rescore_top: the full-row rescoring of the top candidates gives the same frontier in workers."""
    df, _ = planted
    controls = df[["theory_sticky_q_b0qtr"]].to_numpy(float)
    assert_same(search(planted, vocab, 1, controls=controls, restarts=(0, 1), rescore_top=8),
                search(planted, vocab, 3, controls=controls, restarts=(0, 1), rescore_top=8))


def test_parallel_search_leaves_no_worker_processes(planted, vocab):
    search(planted, vocab, 2)
    assert multiprocessing.active_children() == []


@pytest.mark.parametrize("bad", [0, -1])
def test_n_jobs_must_be_positive(planted, vocab, bad):
    with pytest.raises(ValueError):
        search(planted, vocab, bad)


def test_cli_passes_jobs_into_the_search(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("run_synthetic_experiment",
                                                  REPO / "scripts" / "run_synthetic_experiment.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_synthetic_experiment"] = mod
    spec.loader.exec_module(mod)
    seen = {}

    def fake_run(cfg, out):
        seen["cfg"] = cfg
        return {"rounds": [], "fold5": {}}

    monkeypatch.setattr(mod, "run_experiment", fake_run)
    mod.main(["--jobs", "4", "--out", str(tmp_path)])
    assert seen["cfg"].ga.n_jobs == 4


def test_synthetic_job_uses_the_cpus_it_requests():
    text = (REPO / "jobs" / "synthetic.sbatch").read_text()
    assert "--jobs" in text and "SLURM_CPUS_PER_TASK" in text
