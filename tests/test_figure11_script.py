"""scripts/figure11.py end to end on a planted panel: Figure 11 plus Figures 12-14 and the T5-T7/K5 targets."""
import importlib.util
import json
from pathlib import Path

import pytest

from theory_induction.paper_theories import PUBLISHED, PUBLISHED_FOLD5
from theory_induction.synth import PlantedSpec, make_synthetic_panel

REPO = Path(__file__).resolve().parents[1]
# Fig 14's greedy joint refits take ~15 s even on this small panel: slow suite (fast suite budget 2 min).
pytestmark = pytest.mark.slow


def load_script():
    spec = importlib.util.spec_from_file_location("figure11_script", REPO / "scripts" / "figure11.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fig11")
    make_synthetic_panel(400, 24, PlantedSpec(), seed=3).to_parquet(tmp / "panel.parquet", index=False)
    theories = [{"name": "R1 bad news", "exprs": [PUBLISHED["sticky_unless_bad_news"]],
                 "init": PUBLISHED_FOLD5["sticky_unless_bad_news"]["params"]},
                {"name": "R2 hd sticky", "exprs": [PUBLISHED["hd_sticky"]],
                 "init": PUBLISHED_FOLD5["hd_sticky"]["params"]},
                {"name": "R3 worst return", "exprs": [PUBLISHED["worst_recent_return"]],
                 "init": PUBLISHED_FOLD5["worst_recent_return"]["params"]}]
    (tmp / "theories.json").write_text(json.dumps(theories))
    out = tmp / "out"
    rep = load_script().main(["--panel", str(tmp / "panel.parquet"), "--out", str(out), "--theories",
                              str(tmp / "theories.json"), "--firm-column", "firm", "--n-draws", "20"])
    return rep, out


def test_figures_12_to_14_are_written(report):
    rep, out = report
    for n in (11, 12, 13, 14):
        assert (out / f"figure{n}.json").exists() and (out / f"figure{n}.png").stat().st_size > 1000


def test_figure12_has_every_theory_with_a_paired_ci(report):
    rep, out = report
    fig = json.loads((out / "figure12.json").read_text())
    names = {m["name"]: m for m in fig["marginal"]}
    assert set(names) == {"fire", "adaptive", "sticky", "diagnostic", "constant gain", "R1 bad news",
                          "R2 hd sticky", "R3 worst return"}
    assert all(m["group"] in ("known", "induced") and len(m["ci"]) == 2 for m in names.values())
    assert names["R1 bad news"]["ci"][0] > 0
    assert fig["induced_positive"] == sum(m["ci"][0] > 0 for m in names.values() if m["group"] == "induced")


def test_figure13_correlations_by_group(report):
    rep, out = report
    fig = json.loads((out / "figure13.json").read_text())
    assert len(fig["known"]["pairs"]) == 10 and len(fig["induced"]["pairs"]) == 3
    for g in ("known", "induced"):
        vals = [p[2] for p in fig[g]["pairs"]]
        assert fig[g]["mean"] == pytest.approx(sum(vals) / len(vals))


def test_figure14_paths_and_gap(report):
    rep, out = report
    fig = json.loads((out / "figure14.json").read_text())
    assert [s["name"] for s in fig["known_in_publication_order"]] == ["adaptive", "fire", "sticky", "constant gain",
                                                                      "diagnostic"]
    assert sorted(s["name"] for s in fig["alone"]) == sorted(s["name"] for s in fig["on_known"]) == \
        ["R1 bad news", "R2 hd sticky", "R3 worst return"]
    assert fig["alone"][0]["name"] == "R1 bad news"
    five = fig["known_in_publication_order"][-1]["r2"]
    assert five == pytest.approx(fig["five_known"])
    assert fig["gap_closed"] == pytest.approx((fig["alone"][-1]["r2"] - five) / (fig["mhat_r2"] - five))


def test_targets_t5_t7_and_k5_are_reported(report):
    rep, out = report
    want = {"T5_best_two", "T5_all_ten", "T5_gap_closed", "T6_induced_positive_marginal", "T7_corr_induced",
            "T7_corr_known", "K5_adaptive_plus_rational", "K5_plus_sticky"}
    assert want <= set(rep["targets"])
    fig14 = json.loads((out / "figure14.json").read_text())
    assert rep["targets"]["T5_best_two"]["observed"] == pytest.approx(fig14["alone"][1]["r2"])
    assert rep["targets"]["K5_plus_sticky"]["observed"] == pytest.approx(fig14["known_in_publication_order"][2]["r2"])
