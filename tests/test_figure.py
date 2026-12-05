"""Figure 11 (fold-5 R^2 with firm-bootstrap CIs) on a planted synthetic panel (stage 7 of the pipeline design)."""
import json

import numpy as np
import pytest
from scipy.stats import norm

from theory_induction.expr import parse
from theory_induction.figure import paired_bootstrap, score_theories, write_figure11
from theory_induction.fit import eval_r2, firm_bootstrap, r2
from theory_induction.frame import Frame
from theory_induction.paper_theories import ALL_FIVE, KNOWN, PUBLISHED, PUBLISHED_FOLD5
from theory_induction.synth import PlantedSpec, make_synthetic_panel

N_DRAWS = 40


@pytest.fixture(scope="module")
def world(vocab):
    df = make_synthetic_panel(800, 24, PlantedSpec(), seed=2)
    frame = Frame(df, vocab, fill_missing=0.0)
    return df, frame, df["dF"].to_numpy(), df["fold"].to_numpy(), df["firm"].to_numpy()


THEORIES = {
    "sticky": {"group": "known", "exprs": KNOWN["sticky"]},
    "adaptive": {"group": "known", "exprs": KNOWN["adaptive"]},
    "five known theories": {"group": "combined", "exprs": ALL_FIVE},
    "sticky unless bad news": {"group": "induced", "exprs": [PUBLISHED["sticky_unless_bad_news"]],
                               "init": PUBLISHED_FOLD5["sticky_unless_bad_news"]["params"]},
}


@pytest.fixture(scope="module")
def scores(world, vocab):
    df, frame, y, folds, firms = world
    return {s.name: s for s in score_theories(THEORIES, frame, y, folds, firms, vocab, n_draws=N_DRAWS, seed=0)}


def test_scores_are_fold5_r2_with_constants_fit_on_folds_1_to_4(world, scores, vocab):
    df, frame, y, folds, firms = world
    ref = eval_r2([parse(e, vocab) for e in KNOWN["sticky"]], frame, y, folds)
    s = scores["sticky"]
    assert s.group == "known" and np.isclose(s.r2, ref.r2)
    assert np.array_equal(s.test_rows, ref.extras["test_rows"]) and np.allclose(s.pred, ref.extras["test_pred"])
    te = ref.extras["test_rows"]
    lo, hi = firm_bootstrap(lambda idx: r2(y[te][idx], s.pred[idx]), firms[te], n_draws=N_DRAWS, seed=0)
    assert np.allclose(s.ci, (lo, hi))  # predictions fixed, fold-5 firms resampled
    bad = scores["sticky unless bad news"]
    init = PUBLISHED_FOLD5["sticky_unless_bad_news"]["params"]
    want = eval_r2([parse(PUBLISHED["sticky_unless_bad_news"], vocab)], frame, y, folds, init=init)
    assert np.isclose(bad.r2, want.r2) and set(bad.params) == set(want.params)
    assert bad.r2 > s.r2  # the planted mechanism


def test_paired_bootstrap_of_an_r2_difference(world, scores):
    df, frame, y, folds, firms = world
    a, b = scores["sticky unless bad news"], scores["sticky"]
    res = paired_bootstrap(a, b, y, firms, n_draws=N_DRAWS, seed=0)
    assert np.isclose(res.diff, a.r2 - b.r2)
    assert len(res.draws) == N_DRAWS
    assert np.allclose(res.ci, np.percentile(res.draws, [2.5, 97.5]))
    # p: normal approximation, 2 (1 - Phi(|diff| / sd of the paired bootstrap differences))
    assert res.p == pytest.approx(2 * norm.sf(abs(res.diff) / np.std(res.draws, ddof=1)))
    assert res.ci[0] > 0 and res.p < 0.05
    same = paired_bootstrap(b, b, y, firms, n_draws=N_DRAWS, seed=0)
    assert same.diff == 0 and same.p == 1.0


def test_figure11_writes_sorted_bars_and_the_combined_line(tmp_path, scores):
    path = tmp_path / "figure11"
    write_figure11(list(scores.values()), path)
    spec = json.loads(path.with_suffix(".json").read_text())
    bars = spec["bars"]
    assert [b["name"] for b in bars] == sorted((s.name for s in scores.values() if s.group != "combined"),
                                               key=lambda n: scores[n].r2)
    assert {b["group"] for b in bars} == {"known", "induced"}
    assert all(len(b["ci"]) == 2 for b in bars)
    assert spec["five_known_combined"] == pytest.approx(scores["five known theories"].r2)
    assert path.with_suffix(".png").stat().st_size > 1000
