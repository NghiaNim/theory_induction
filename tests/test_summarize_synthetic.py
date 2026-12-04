"""scripts/summarize_synthetic.py: per-seed table and the verdicts (rule v1, pre-registered; rule v2) for synthetic runs.

Scoring rules are fixed in docs/replication/decisions.md ("Search-budget experiment"); the expressions below are
the baseline run's (20261203-222000-synthetic-wguHXj), classified by hand before the rules were coded.
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "summarize_synthetic.py"

BASELINE = {  # seed: (round 1, round 2, gap_closed)
    0: ("agg_min(WALK__ret_t, k=k1) * (c1 + c2 * sgate(square(F_aq_y2_b3mo), c3, c4))",
        "agg_decay(WALK__theory_sticky_q, c=c4) * (c1 + c2 * gate(theory_adaptive_q_b0qtr, c3))", 1.014),
    1: ("agg_decay(WALK__theory_sticky_q, c=c2) / (c1 + dead(agg_min(WALK__ret_t, k=k1), c3))",
        "agg_min(WALK__ret_t, k=k1) * (c1 + c2 * sgate(abs(abs(F_aq_q2_b1mo)), c3, c4))", 1.004),
    2: ("agg_min(WALK__ret_t, k=k1) * dead(abs(agg_mean(LADDER__aq__b9__q, k=k2)), c1)",
        "agg_decay(WALK__theory_sticky_q, c=c4) * (c1 + c2 * gate(dead(fe_q_b1qtr, c5), c3))", 1.016),
    3: ("(dead(F_aq_q1_b10mo, c2) - theory_sticky_q_b0qtr) / (c1 + abs(Fq1_b10qtr))",
        "dead(agg_min(WALK__ret_t, k=k1), c3) * sgate(abs(agg_mean(LADDER__aq__b6__q, k=k2)), c1, c2)", 0.954),
    4: ("agg_min(WALK__ret_t, k=k1) * dead(abs(agg_max(WALK__F_aq_y2, k=k2)), c1)",
        "agg_decay(WALK__theory_sticky_q, c=c4) * (c1 + c2 * gate(dead(theory_adaptive_q_b0qtr, c5), c3))", 1.008),
    5: ("dead(agg_min(WALK__ret_t, k=k1), c1) * abs(agg_max(LADDER__aq__b5__y, k=k2))",
        "agg_decay(WALK__theory_sticky_q, c=c4) * (c1 + c2 * gate(fe_q_b1qtr, c3))", 1.003),
    6: ("agg_min(WALK__ret_t, k=k1) * dead(abs(agg_max(LADDER__aq__b8__q, k=k2)), c1)",
        "agg_decay(WALK__theory_sticky_q, c=c4) * (c1 + c2 * gate(dead(theory_adaptive_q_b0qtr, c5), c3))", 1.007),
    7: ("exp(agg_min(WALK__ret_t, k=k1)) * sgate(agg_decay(WALK__theory_sticky_q, c=c3), c1, c2)",
        "agg_min(WALK__ret_t, k=k1) * (c1 + c2 * sgate(F_aq_y1_b1mo, c3, c4))", 0.906),
}
STICKY_SEEDS = {0, 2, 4, 5, 6}

ARM_B = {  # 200 x 3 (20261203-231206-synthetic-R6KDd0): v1 accepts seeds 2, 5, 6; v2 also 0, 3, 4, 7 (wrapped surprise)
    0: ("agg_min(WALK__ret_t, k=k1) * (c1 + c2 * sgate(square(F_aq_y2_b3mo), c3, c4))",
        "agg_decay(WALK__theory_sticky_q, c=c4) * (c1 + c2 * gate(dead(dead(fe_q_b1qtr, c5), c6), c3))", 1.012),
    1: ("(dead(Fq3_b12qtr, c2) - theory_sticky_q_b0qtr) / (c1 + abs(F_aq_q2_b2mo))",
        "dead(agg_min(WALK__ret_t, k=k1), c3) * sgate(abs(Fq3_b2qtr), c1, c2)", 0.963),
    2: ("agg_min(WALK__ret_t, k=k1) * dead(abs(agg_mean(LADDER__aq__b9__q, k=k2)), c1)",
        "agg_decay(WALK__theory_sticky_q, c=c4) * (c1 + c2 * gate(dead(fe_q_b1qtr, c5), c3))", 1.016),
    3: ("agg_min(WALK__ret_t, k=k1) * abs(agg_max(LADDER__aq__b10__q, k=k2))",
        "agg_decay(WALK__theory_sticky_q, c=c4) * (c1 + c2 * gate(sign(dead(fe_q_b1qtr, c5)), c3))", 1.008),
    4: ("dead(agg_min(WALK__ret_t, k=k1), c1) * abs(agg_max(LADDER__aq__b12__q, k=k2))",
        "agg_decay(WALK__theory_sticky_q, c=c5) * (c1 + c2 * sgate(dead(dead(theory_adaptive_q_b0qtr, c6), c7), c3, c4))",
        1.008),
    5: ("dead(agg_min(WALK__ret_t, k=k1), c1) * abs(agg_max(LADDER__aq__b5__y, k=k2))",
        "agg_decay(WALK__theory_sticky_q, c=c4) * (c1 + c2 * gate(dead(theory_adaptive_q_b0qtr, c5), c3))", 1.003),
    6: ("agg_min(WALK__ret_t, k=k1) * dead(abs(agg_max(LADDER__aq__b8__q, k=k2)), c1)",
        "agg_decay(WALK__theory_sticky_q, c=c4) * (c1 + c2 * gate(fe_q_b1qtr, c3))", 1.007),
    7: ("dead(agg_min(WALK__ret_t, k=k1), c1) * abs(agg_max(LADDER__aq__b8__y, k=k2))",
        "agg_decay(WALK__theory_sticky_q, c=c4) * (c1 + c2 * gate(sign(dead(theory_adaptive_q_b0qtr, c5)), c3))", 1.013),
}


@pytest.fixture(scope="module")
def ss():
    spec = importlib.util.spec_from_file_location("summarize_synthetic", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["summarize_synthetic"] = mod
    spec.loader.exec_module(mod)
    return mod


def write_run(root, seeds=BASELINE, missing=()):
    for seed, (r1, r2, gap) in seeds.items():
        if seed in missing:
            continue
        d = root / "out" / f"task-{seed}"
        d.mkdir(parents=True)
        (d / "report.json").write_text(json.dumps({
            "config": {"seed": seed, "ga": {"n_generations": 200}, "restarts": 1},
            "rounds": [{"round": 1, "expr": r1}, {"round": 2, "expr": r2}],
            "fold5": {"gap_closed": gap, "induced_joint": 0.3, "true_signal": 0.31},
        }))
    return root


def test_classify_matches_the_hand_reading(ss):
    for seed, (r1, r2, _) in BASELINE.items():
        flags = [ss.classify(e) for e in (r1, r2)]
        assert any(f["return_term"] for f in flags), seed
        assert any(f["sticky_bad_news"] for f in flags) == (seed in STICKY_SEEDS), seed


@pytest.mark.parametrize("expr, sticky", [
    ("agg_decay(WALK__theory_sticky_q, c=c4) * (c1 + c2 * sgate(fe_q_b2qtr, c3, c4))", True),
    ("theory_sticky_q_b0qtr * gate(dead(theory_adaptive_q_b1qtr, c2), c1)", True),
    ("agg_decay(WALK__theory_sticky_q, c=c4) * (c1 + c2 * gate(EPS_quarter_b0qtr, c3))", False),  # not a surprise
    ("agg_decay(WALK__theory_sticky_q, c=c4) * gate(fe_q_b1qtr, c3) + agg_min(WALK__ret_t, k=k1)", False),  # merged
])
def test_classify_sticky_rule(ss, expr, sticky):
    assert ss.classify(expr)["sticky_bad_news"] is sticky
    assert ss.classify(expr)["sticky_bad_news_v2"] is sticky  # v2 agrees wherever v1 applies


@pytest.mark.parametrize("expr, v1, v2", [
    ("agg_decay(WALK__theory_sticky_q, c=c4) * (c1 + c2 * gate(dead(dead(fe_q_b1qtr, c5), c6), c3))", False, True),
    ("agg_decay(WALK__theory_sticky_q, c=c4) * (c1 + c2 * gate(sign(dead(fe_q_b1qtr, c5)), c3))", False, True),
    ("agg_decay(WALK__theory_sticky_q, c=c5) * (c1 + c2 * sgate(sign(dead(fe_q_b1qtr, c6)), c3, c4))", False, True),
    ("agg_decay(WALK__theory_sticky_q, c=c4) * (c1 + c2 * gate(sign(theory_adaptive_q_b0qtr), c3))", False, True),
    ("agg_decay(WALK__theory_sticky_q, c=c4) * (c1 + c2 * gate(abs(fe_q_b1qtr), c3))", False, False),  # size, not sign
    ("agg_decay(WALK__theory_sticky_q, c=c4) * (c1 + c2 * gate(dead(abs(fe_q_b1qtr), c5), c3))", False, False),
    ("agg_decay(WALK__theory_sticky_q, c=c4) * gate(sign(fe_q_b1qtr), c3) + agg_min(WALK__ret_t, k=k1)", False, False),
])
def test_classify_rule_v2_accepts_dead_and_sign_wrappers(ss, expr, v1, v2):
    flags = ss.classify(expr)
    assert flags["sticky_bad_news"] is v1 and flags["sticky_bad_news_v2"] is v2


def test_summarize_baseline_verdict(ss, tmp_path):
    s = ss.summarize(write_run(tmp_path))
    assert [r["seed"] for r in s["rows"]] == list(range(8))
    assert s["criteria"] == {"gap_closed": False, "return_term": True, "sticky_bad_news": False,
                             "sticky_bad_news_v2": False}
    assert s["counts"] == {"gap_closed": 7, "return_term": 8, "sticky_bad_news": 5, "sticky_bad_news_v2": 5,
                           "seeds": 8}
    assert s["adopt"] is False and s["adopt_v1"] is False


def test_summarize_arm_b_differs_between_rules(ss, tmp_path):
    s = ss.summarize(write_run(tmp_path, ARM_B))
    assert s["counts"]["sticky_bad_news"] == 3 and s["counts"]["sticky_bad_news_v2"] == 7
    assert s["adopt_v1"] is False  # the pre-registered rule
    assert s["adopt"] is True      # rule v2 (informed by this arm, hence the fresh-seed re-run)


def test_summarize_passes_when_all_criteria_hold(ss, tmp_path):
    good = {k: (r1, r2, 1.0) for k, (r1, r2, _) in BASELINE.items()}
    good.update({1: BASELINE[0], 3: BASELINE[2], 7: BASELINE[4]})
    good = {k: (r1, r2, 1.0) for k, (r1, r2, _) in good.items()}
    s = ss.summarize(write_run(tmp_path, good))
    assert s["criteria"] == {"gap_closed": True, "return_term": True, "sticky_bad_news": True,
                             "sticky_bad_news_v2": True}
    assert s["adopt"] is True and s["adopt_v1"] is True


def test_missing_tasks_make_the_verdict_incomplete(ss, tmp_path):
    s = ss.summarize(write_run(tmp_path, missing={6}))
    assert s["missing"] == [6]
    assert s["adopt"] is None and s["adopt_v1"] is None


def test_cli_prints_table_and_verdict(tmp_path):
    run = write_run(tmp_path / "run")
    r = subprocess.run([sys.executable, str(SCRIPT), str(run)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "seed" in r.stdout and "0.906" in r.stdout
    assert "adopt: no" in r.stdout
    assert "rule v1" in r.stdout and "rule v2" in r.stdout
