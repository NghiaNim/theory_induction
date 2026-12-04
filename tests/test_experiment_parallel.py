"""Parallel final scoring in run_experiment: the fold-5 fits (induced, known, published) are independent, so with
GAConfig.n_jobs > 1 they run in worker processes, and the report must be the same as with n_jobs = 1.

Why: on Sherlock the 12 serial final fits were ~83 s of a 343 s run that no core count could shorten
(docs/replication/decisions.md, "Cluster performance").
"""
import multiprocessing
from dataclasses import replace

import numpy as np

from theory_induction.experiment import ExperimentConfig, run_experiment
from theory_induction.search import GAConfig

TINY = ExperimentConfig(n_firms=300, n_quarters=16, rounds=2, restarts=1, vocab="restricted",
                        ga=GAConfig(pop_size=8, n_generations=1, elite=3, n_immigrants=2, row_subsample=2000,
                                    local_search_top=0))


def run(tmp_path, n_jobs, name):
    cfg = replace(TINY, ga=replace(TINY.ga, n_jobs=n_jobs))
    return run_experiment(cfg, tmp_path / name)


def test_parallel_final_scoring_matches_serial(tmp_path):
    serial, parallel = run(tmp_path, 1, "serial"), run(tmp_path, 3, "parallel")
    assert [r["expr"] for r in serial["rounds"]] == [r["expr"] for r in parallel["rounds"]]
    assert serial["fold5"].keys() == parallel["fold5"].keys()
    keys = sorted(serial["fold5"])
    np.testing.assert_allclose([serial["fold5"][k] for k in keys], [parallel["fold5"][k] for k in keys],
                               rtol=0, atol=1e-10)


def test_final_fits_leave_the_main_process_when_n_jobs_gt_1(tmp_path, monkeypatch):
    """The 12 fold-5 fits (2 induced alone, joint, 5 known, all five, 3 published) run in workers, not here."""
    import theory_induction.experiment as ex
    calls = []
    real = ex.eval_r2

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(ex, "eval_r2", counting)
    run(tmp_path, 1, "serial")
    assert len(calls) == 12
    calls.clear()
    run(tmp_path, 3, "parallel")
    assert calls == [], f"{len(calls)} final fits ran in the main process"


def test_parallel_experiment_leaves_no_worker_processes(tmp_path):
    run(tmp_path, 2, "p")
    assert multiprocessing.active_children() == []
