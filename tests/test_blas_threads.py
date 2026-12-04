"""BLAS stays at one thread for the whole synthetic run, not just inside the search.

Found on Sherlock (2026-12-04): on a 16-core allocation both OpenBLAS copies (numpy's and scipy's) started at 16
threads despite OMP_NUM_THREADS=1, and run_search's threadpool_limits(1) block restored 16 on exit, so the final
fold-5 scoring ran 16 spinning threads: CPU/wall 14.5 for the same result as CPU/wall 1.0 under an explicit limit.
"""
import contextlib
import importlib.util
import sys
from pathlib import Path

import pytest
import threadpoolctl

REPO = Path(__file__).resolve().parents[1]


def load_cli():
    spec = importlib.util.spec_from_file_location("run_synthetic_experiment",
                                                  REPO / "scripts" / "run_synthetic_experiment.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_synthetic_experiment"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_cli_runs_the_whole_experiment_under_a_one_thread_blas_limit(monkeypatch, tmp_path):
    mod = load_cli()
    state = {"depth": 0, "limits": []}

    @contextlib.contextmanager
    def recorder(limits=None, user_api=None):
        state["limits"].append(limits)
        state["depth"] += 1
        try:
            yield
        finally:
            state["depth"] -= 1

    def fake_run(cfg, out):
        state["inside"] = state["depth"]
        return {"rounds": [], "fold5": {}}

    monkeypatch.setattr(mod, "threadpool_limits", recorder)
    monkeypatch.setattr(mod, "run_experiment", fake_run)
    mod.main(["--out", str(tmp_path)])
    assert state.get("inside", 0) >= 1, "run_experiment must run inside threadpool_limits"
    assert state["limits"] and all(l == 1 for l in state["limits"]), state["limits"]


@pytest.mark.skipif(not threadpoolctl.threadpool_info(), reason="no BLAS visible to threadpoolctl (e.g. macOS Accelerate)")
def test_blas_reports_one_thread_during_the_run(monkeypatch, tmp_path):
    """Runs where OpenBLAS is visible, e.g. the fast suite inside Sherlock's setup job (-c 4)."""
    mod = load_cli()
    seen = {}

    def fake_run(cfg, out):
        seen["threads"] = [i["num_threads"] for i in threadpoolctl.threadpool_info()]
        return {"rounds": [], "fold5": {}}

    monkeypatch.setattr(mod, "run_experiment", fake_run)
    mod.main(["--out", str(tmp_path)])
    assert seen["threads"] and max(seen["threads"]) == 1, seen


def test_synthetic_job_caps_openblas_threads():
    text = (REPO / "jobs" / "synthetic.sbatch").read_text()
    assert "OPENBLAS_NUM_THREADS=1" in text
