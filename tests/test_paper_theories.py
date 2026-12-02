import numpy as np
import pytest

from theory_induction.expr import evaluate, parse
from theory_induction.fit import eval_r2, r2
from theory_induction.frame import Frame
from theory_induction.paper_theories import KNOWN, PUBLISHED, PUBLISHED_FOLD5
from theory_induction.synth import PlantedSpec, make_synthetic_panel


@pytest.fixture(scope="module")
def panel():
    return make_synthetic_panel(1500, 30, PlantedSpec(), seed=5)


def test_inventory():
    assert set(KNOWN) == {"fire", "adaptive", "sticky", "diagnostic", "constant_gain"}
    assert len(PUBLISHED) == 10 and set(PUBLISHED_FOLD5) == set(PUBLISHED)
    assert PUBLISHED_FOLD5["sticky_unless_bad_news"]["params"] == {"c1": 0.2453, "c2": 0.541, "c3": 0.05}


def test_all_parse_and_evaluate(panel, vocab):
    frame = Frame(panel, vocab)
    for src in [s for srcs in KNOWN.values() for s in srcs]:
        assert np.isfinite(evaluate(parse(src, vocab), frame, {})).all()
    for name, src in PUBLISHED.items():
        e = parse(src, vocab)
        params = PUBLISHED_FOLD5[name]["params"]
        assert set(params) == set(e.params), name
        assert np.isfinite(evaluate(e, frame, params)).all(), name


def test_planted_theory_scores_like_the_truth(panel, vocab):
    frame = Frame(panel, vocab)
    y, folds = panel["dF"].to_numpy(), panel["fold"].to_numpy()
    test = folds == 5
    truth = r2(y[test], panel["signal"].to_numpy()[test])
    bad_news = eval_r2([parse(PUBLISHED["sticky_unless_bad_news"], vocab)], frame, y, folds).r2
    sticky = eval_r2([parse(s, vocab) for s in KNOWN["sticky"]], frame, y, folds).r2
    assert bad_news >= 0.95 * truth
    assert bad_news > sticky
