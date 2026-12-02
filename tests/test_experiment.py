import json

import pytest

from theory_induction.experiment import ExperimentConfig, run_experiment
from theory_induction.paper_theories import PUBLISHED_FOLD5
from theory_induction.search import GAConfig


@pytest.mark.slow
def test_two_rounds_recover_both_planted_terms(tmp_path):
    cfg = ExperimentConfig(n_firms=1500, n_quarters=30, ret_beta=PUBLISHED_FOLD5["worst_recent_return"]["beta"], rounds=2, seed=21, restarts=2,
                           ga=GAConfig(pop_size=60, n_generations=25, elite=20, n_immigrants=8, row_subsample=8000))
    report = run_experiment(cfg, out_dir=tmp_path)
    families = {f for r in report["rounds"] for f in r["families"]}
    assert {"WALK__theory_sticky_q", "WALK__ret_t"} <= families
    assert report["fold5"]["induced_joint"] >= 0.9 * report["fold5"]["true_signal"]
    assert report["fold5"]["induced_joint"] > report["fold5"]["known_all_five"]
    saved = json.loads((tmp_path / "report.json").read_text())
    assert saved["fold5"] == report["fold5"]
