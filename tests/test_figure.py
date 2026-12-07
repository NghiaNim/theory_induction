"""Figure 11 (fold-5 R^2 with firm-bootstrap CIs) on a planted synthetic panel (stage 7 of the pipeline design)."""
import json

import numpy as np
import pytest
from scipy.stats import norm

from theory_induction.expr import parse
from theory_induction.figure import (figure11_figure, gap_closed, greedy_path, marginal_r2s, mhat_r2,
                                     pairwise_correlations, paired_bootstrap, score_theories, union_theory,
                                     write_figure11)
from theory_induction.fit import SEARCH_FOLDS, cv_r2, eval_r2, fit_inner, firm_bootstrap, r2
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


# ------------------------------------------------- Figures 12-14 (section 5.1, Table A17)

BAD = "sticky unless bad news"
BAD_INIT = PUBLISHED_FOLD5["sticky_unless_bad_news"]["params"]
KNOWN_T = {k: {"group": "known", "exprs": v} for k, v in KNOWN.items()}
INDUCED_T = {BAD: {"group": "induced", "exprs": [PUBLISHED["sticky_unless_bad_news"]], "init": BAD_INIT},
             "hd sticky": {"group": "induced", "exprs": [PUBLISHED["hd_sticky"]],
                           "init": PUBLISHED_FOLD5["hd_sticky"]["params"]}}


def fold5(exprs, init, world, vocab):
    df, frame, y, folds, firms = world
    return eval_r2([parse(e, vocab) for e in exprs], frame, y, folds, init=init)


def test_union_theory_concatenates_expressions_once_and_renames_constants_per_expression():
    u = union_theory([KNOWN_T["diagnostic"], KNOWN_T["fire"], INDUCED_T[BAD]])
    assert u["group"] == "combined"
    assert u["exprs"] == ["theory_fire_q_b0qtr", "theory_diagnostic_q_b0qtr", PUBLISHED["sticky_unless_bad_news"]]
    assert u["init"] == {f"e2:{k}": v for k, v in BAD_INIT.items()}  # fit.joint_params naming
    single = union_theory([INDUCED_T[BAD]], group="induced")
    assert single["exprs"] == [PUBLISHED["sticky_unless_bad_news"]] and single["init"] == BAD_INIT


def test_marginal_r2_of_induced_over_the_five_known_and_of_each_known_over_the_other_four(world, vocab):
    """Fig 12 notes: ours = R^2(five known + theory) - R^2(five known); known = R^2(all five) - R^2(other four);
    fit on folds 1-4, R^2 on fold 5, CI from a paired firm bootstrap of fold 5."""
    df, frame, y, folds, firms = world
    res = {m.name: m for m in marginal_r2s(KNOWN_T, INDUCED_T, frame, y, folds, firms, vocab, n_draws=N_DRAWS)}
    assert set(res) == set(KNOWN_T) | set(INDUCED_T)
    five = fold5(ALL_FIVE, None, world, vocab).r2
    with_bad = fold5(ALL_FIVE + INDUCED_T[BAD]["exprs"], {f"e5:{k}": v for k, v in BAD_INIT.items()}, world, vocab)
    m = res[BAD]
    assert m.group == "induced" and m.diff == pytest.approx(with_bad.r2 - five, abs=1e-10)
    assert m.ci[0] > 0  # the planted mechanism adds over the five known
    others = [e for e in ALL_FIVE if e != "theory_sticky_q_b0qtr"]
    assert res["sticky"].group == "known"
    assert res["sticky"].diff == pytest.approx(five - fold5(others, None, world, vocab).r2, abs=1e-10)
    assert abs(res["fire"].diff) < 1e-10  # rational is nested by diagnostic (Fig 12 notes)
    assert all(m.ci[0] <= m.diff <= m.ci[1] for m in res.values())


def _set_fit(exprs, init, world, vocab):
    df, frame, y, folds, firms = world
    es = [parse(e, vocab) for e in exprs]
    rows = np.flatnonzero(np.isin(folds, SEARCH_FOLDS))
    fit = fit_inner(es, frame, y, rows, mode="final", init=init)
    return fit, cv_r2(es, frame, y, folds, fit.params)


@pytest.mark.slow  # joint refits: ~10 s each, over the fast suite's 2-minute budget
def test_greedy_alone_picks_by_pooled_out_of_fold_r2_and_scores_on_fold_5(world, vocab):
    """Table A17 'Alone': each step adds the theory with the highest pooled out-of-fold R^2 within folds 1-4,
    constants refit jointly on folds 1-4; the cumulative R^2 is on fold 5."""
    df, frame, y, folds, firms = world
    cands = {"sticky": KNOWN_T["sticky"], "adaptive": KNOWN_T["adaptive"], **INDUCED_T}
    path = greedy_path([], cands, frame, y, folds, vocab, criterion="cv")
    assert sorted(p.name for p in path) == sorted(cands)
    first = max(cands, key=lambda n: _set_fit(cands[n]["exprs"], cands[n].get("init"), world, vocab)[1])
    assert path[0].name == first == BAD  # the planted mechanism
    for i in (0, len(path) - 1):
        u = union_theory([cands[p.name] for p in path[: i + 1]])
        assert path[i].r2 == pytest.approx(fold5(u["exprs"], u["init"], world, vocab).r2, abs=1e-9)


@pytest.mark.slow  # joint refits: ~10 s each, over the fast suite's 2-minute budget
def test_greedy_on_known_picks_by_in_sample_r2_with_the_five_known(world, vocab):
    """Table A17 'On known': chosen by in-sample R^2 on folds 1-4 of [the theories so far + the five known]."""
    df, frame, y, folds, firms = world
    base = [{"group": "combined", "exprs": ALL_FIVE}]
    path = greedy_path(base, INDUCED_T, frame, y, folds, vocab, criterion="in_sample")
    def in_sample(n):
        u = union_theory(base + [INDUCED_T[n]])
        return _set_fit(u["exprs"], u["init"], world, vocab)[0].r2
    assert path[0].name == max(INDUCED_T, key=in_sample)
    u = union_theory(base + [INDUCED_T[path[0].name]])
    assert path[0].r2 == pytest.approx(fold5(u["exprs"], u["init"], world, vocab).r2, abs=1e-9)
    with pytest.raises(ValueError):
        greedy_path(base, INDUCED_T, frame, y, folds, vocab, criterion="fold5")


def test_pairwise_correlations_of_fold5_predictions(scores):
    """Fig 13: correlation of fitted predictions for every pair of theories."""
    s, a, b = scores["sticky"], scores["adaptive"], scores[BAD]
    pairs = pairwise_correlations([s, a, b])
    assert [(x, y) for x, y, _ in pairs] == [("sticky", "adaptive"), ("sticky", BAD), ("adaptive", BAD)]
    assert pairs[0][2] == pytest.approx(np.corrcoef(s.pred, a.pred)[0, 1])


def test_gap_closed_and_mhat_r2(world):
    """Section 5.1 / fn 29: share of the gap between the five known theories and m-hat closed; m-hat's R^2 is
    one linear regression of the forecast revision on m-hat, fit on folds 1-4 and scored on fold 5."""
    assert gap_closed(0.275, 0.218, 0.393) == pytest.approx((0.275 - 0.218) / (0.393 - 0.218))
    df, frame, y, folds, firms = world
    m = df["mhat"].to_numpy(float)
    tr, te = np.isin(folds, SEARCH_FOLDS) & np.isfinite(m), (folds == 5) & np.isfinite(m)
    b = np.polyfit(m[tr], y[tr], 1)
    assert mhat_r2(m, y, folds) == pytest.approx(r2(y[te], np.polyval(b, m[te])), abs=1e-9)


# ------------------------------------------------- Figure 11 layout (paper Fig 11, p. 22; horizontal bars on request)

KNOWN_BARS = [("fire", 0.006), ("diagnostic", 0.009), ("constant gain", 0.017), ("adaptive", 0.072), ("sticky", 0.168)]
LONG_BARS = ([{"name": n, "group": "known", "r2": r, "ci": [r - 0.01, r + 0.01]} for n, r in KNOWN_BARS]
             + [{"name": f"R{i} adaptive error correction net of stale disagreement gated by forecast level",
                 "group": "induced", "r2": 0.0151 * i, "ci": [0.0151 * i - 0.01, 0.0151 * i + 0.01]}
                for i in range(1, 11)])
BEST = max(LONG_BARS, key=lambda b: b["r2"])["name"]


def _drawn(fig):
    fig.canvas.draw()
    return fig.canvas.get_renderer()


def test_figure11_is_horizontal_bars_best_on_top():
    fig = figure11_figure(LONG_BARS, combined=0.183)
    ax = fig.axes[0]
    rects = list(ax.patches)
    assert len(rects) == len(LONG_BARS)
    assert sorted(r.get_width() for r in rects) == pytest.approx(sorted(b["r2"] for b in LONG_BARS))
    assert len({round(r.get_height(), 9) for r in rects}) == 1  # horizontal: equal heights, length = R^2
    top = max(rects, key=lambda r: r.get_y())
    assert top.get_width() == pytest.approx(max(b["r2"] for b in LONG_BARS))
    labels = sorted(ax.get_yticklabels(), key=lambda t: t.get_position()[1])
    assert [t.get_text() for t in labels] == [b["name"] for b in sorted(LONG_BARS, key=lambda b: b["r2"])]


def test_figure11_styles_known_italic_and_induced_bold_like_the_paper():
    ax = figure11_figure(LONG_BARS, combined=0.183).axes[0]
    group = {b["name"]: b["group"] for b in LONG_BARS}
    for t in ax.get_yticklabels():
        if group[t.get_text()] == "known":
            assert t.get_fontstyle() == "italic", t.get_text()
        else:
            assert t.get_fontweight() in ("bold", 700), t.get_text()


def test_figure11_draws_and_labels_the_five_known_line():
    ax = figure11_figure(LONG_BARS, combined=0.183).axes[0]
    assert any(len(set(line.get_xdata())) == 1 and line.get_xdata()[0] == pytest.approx(0.183)
               and line.get_linestyle() == "--" for line in ax.get_lines())
    assert any("five known theories" in t.get_text() for t in ax.texts)


@pytest.mark.parametrize("p, text", [(0.391, "p = 0.39"), (0.0004, "p < 0.001")])
def test_figure11_annotates_the_best_induced_vs_sticky_test(p, text):
    paired = {"theory": BEST, "vs": "sticky", "diff": 0.0058, "ci": [-0.0067, 0.019], "p": p}
    ax = figure11_figure(LONG_BARS, combined=0.183, paired=paired).axes[0]
    assert any(text in t.get_text() for t in ax.texts)


def test_figure11_long_labels_fit_and_do_not_overlap():
    fig = figure11_figure(LONG_BARS, combined=0.183)
    r = _drawn(fig)
    ax, frame = fig.axes[0], fig.bbox
    boxes = sorted((t.get_window_extent(r) for t in ax.get_yticklabels()), key=lambda b: b.y0)
    for b in boxes:
        assert b.x0 >= frame.x0 - 1 and b.x1 <= frame.x1 + 1 and b.y0 >= frame.y0 - 1 and b.y1 <= frame.y1 + 1
    assert all(lo.y1 <= hi.y0 + 0.5 for lo, hi in zip(boxes, boxes[1:]))
    legend = ax.get_legend()
    if legend is not None:  # the legend must not sit on any bar
        lb = legend.get_window_extent(r)
        assert not any(lb.overlaps(p.get_window_extent(r)) for p in ax.patches)
