"""scripts/peek.py: a one-screen digest of a run directory (observability spec). Runs on Python 3.6 on Sherlock."""
import ast
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PEEK = REPO / "scripts" / "peek.py"


def run(d):
    r = subprocess.run([sys.executable, str(PEEK), str(d)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


def candidate(expr, r2, p):
    return {"expr": expr, "r2_cv": r2, "p_bind": p, "params": {}, "nodes": 5, "genome": {}}


def test_peek_summarizes_an_induction_run(tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "meta.json").write_text(json.dumps({"run_id": "R1", "job": "induction", "args": ["--rounds", "10"]}))
    (tmp_path / "slurm-7.out").write_text("The following modules were not unloaded:\n  1) devel   2) math\n"
                                          "[  10s] round 1 gen 25/500 best R2 0.3100\n[  20s] round 1 gen 50/500 best R2 0.3300\n")
    sel = {"description": "Forecasters update toward the machine forecast", "expr_text": "theory_sticky_q_b0qtr",
           "r2_marginal": 0.3312, "theory_id": "sticky"}
    (tmp_path / "out" / "round_1.json").write_text(json.dumps(
        {"round": 1, "best": candidate("a", 0.34, 0.7), "frontier": [], "pairs": [], "selection": sel,
         "llm": {"spent_usd": 0.42, "calls": 50, "cache_hits": 0}}))
    (tmp_path / "out" / "round_2.json").write_text(json.dumps(
        {"round": 2, "best": candidate("b", 0.01, 0.6), "frontier": [], "pairs": [], "selection": None,
         "llm": {"spent_usd": 0.10, "calls": 12, "cache_hits": 0}}))
    (tmp_path / "out" / "search_3.json").write_text(json.dumps(
        {"best": candidate("agg_min(WALK__ret_t, k=k1) * abs(Fq2_b1qtr)", 0.0123, 0.81), "frontier": []}))
    out = run(tmp_path)
    assert "induction" in out and "--rounds 10" in out
    assert "best R2 0.3300" in out and "modules were not unloaded" not in out
    assert "round 1" in out and "Forecasters update toward the machine forecast" in out and "0.3312" in out
    assert "round 2" in out and "nothing selected" in out
    assert "round 3" in out and "projection pending" in out and "agg_min(WALK__ret_t" in out
    assert "$0.52" in out  # summed LLM spend of the finished rounds


def test_peek_reports_headline_numbers_and_labels(tmp_path):
    (tmp_path / "out").mkdir()
    labels = tmp_path / "labels.jsonl"
    rows = [{"source": "sampled", "label": 0}] * 3 + [{"source": "bound_back", "label": 1}] * 2
    labels.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "meta.json").write_text(json.dumps({"run_id": "R2", "job": "labels",
                                                    "args": ["--out", str(labels), "--n", "10"]}))
    (tmp_path / "out" / "mhat_report.json").write_text(json.dumps({"K3_mhat": 0.3453, "K4_all_five_on_mhat": 0.34}))
    (tmp_path / "out" / "gate_report.json").write_text(json.dumps({"heldout_auc": 0.8871, "heldout_accuracy": 0.803}))
    (tmp_path / "out" / "known.json").write_text(json.dumps({"sticky": {"pooled_cv": 0.1465, "fold5": 0.1679}}))
    out = run(tmp_path)
    assert "K3_mhat" in out and "0.3453" in out
    assert "heldout_auc" in out and "0.8871" in out
    assert "sticky" in out and "0.1465" in out
    assert "sampled" in out and "3" in out and "bound_back" in out and "label 1: 2" in out


def test_peek_runs_on_python_3_6():
    src = PEEK.read_text()
    ast.parse(src, feature_version=(3, 6))
    assert "from __future__ import annotations" not in src and "dataclasses" not in src
