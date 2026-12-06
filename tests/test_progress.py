"""Progress reports from long steps: the search every k generations, labeling every k fills (observability spec)."""
from collections import Counter
from dataclasses import replace

import pytest

from theory_induction.experiment import RESTRICTED_COLUMNS, RESTRICTED_FAMILIES
from theory_induction.frame import Frame
from theory_induction.gate import UnitsGate
from theory_induction.labels import progress_line
from theory_induction.search import GAConfig, run_search, run_search_restarts
from theory_induction.synth import PlantedSpec, make_synthetic_panel

CFG = GAConfig(pop_size=16, n_generations=4, elite=6, n_immigrants=3, row_subsample=3000, local_search_top=1,
               local_search_max=8, progress_every=2)


@pytest.fixture(scope="module")
def world(vocab):
    df = make_synthetic_panel(500, 20, PlantedSpec(), seed=6)
    return Frame(df, vocab), df["mhat"].to_numpy(), df["fold"].to_numpy()


def test_search_reports_every_k_generations(world, vocab):
    frame, y, folds = world
    seen = []
    res = run_search(frame, y, folds, vocab, UnitsGate(), CFG, columns=RESTRICTED_COLUMNS,
                     families=RESTRICTED_FAMILIES, progress=seen.append)
    assert [p["generation"] for p in seen] == [2, 4]
    assert all({"generation", "best_r2", "best_expr", "best_p_bind", "n_evaluated"} <= set(p) for p in seen)
    assert seen[-1]["best_r2"] == pytest.approx(res.history[-1])
    assert seen[0]["n_evaluated"] <= seen[1]["n_evaluated"]


def test_progress_is_off_at_zero_and_carries_the_seed_across_restarts(world, vocab):
    frame, y, folds = world
    quiet = []
    run_search(frame, y, folds, vocab, UnitsGate(), replace(CFG, progress_every=0), columns=RESTRICTED_COLUMNS,
               families=RESTRICTED_FAMILIES, progress=quiet.append)
    assert quiet == []
    seen = []
    run_search_restarts(frame, y, folds, vocab, UnitsGate(), CFG, [3, 4], columns=RESTRICTED_COLUMNS,
                        families=RESTRICTED_FAMILIES, progress=seen.append)
    assert [(p["seed"], p["generation"]) for p in seen] == [(3, 2), (3, 4), (4, 2), (4, 4)]


def test_label_progress_line():
    line = progress_line(50, 920, 230, 1.8512, Counter({"sampled": 49, "bound_back": 28, "single_slot": 1}), 0)
    for part in ("50/920 fills", "230 calls", "$1.85", "sampled 49", "bound_back 28", "single_slot 1", "errors 0"):
        assert part in line
