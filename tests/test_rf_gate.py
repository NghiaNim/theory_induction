"""The random-forest bindability proxy p_bind: Table A9's 131 fill features and the calibrated forest (Table A10).

Stage 5b of docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md.
"""
import zlib

import numpy as np
import pytest

from theory_induction.rf_gate import FEATURE_NAMES, RFGate, fill_features, train_rf_gate
from theory_induction.spines import AggFill, Genome, SPINES, random_genome
from theory_induction.vocab import ROLES


def feats(genome, vocab):
    return dict(zip(FEATURE_NAMES, fill_features(genome, vocab)))


def test_feature_vector_has_table_a9_groups():
    assert len(FEATURE_NAMES) == 131 and len(set(FEATURE_NAMES)) == 131
    groups = {}
    for n in FEATURE_NAMES:
        groups[n.split(":")[0] if ":" in n else n] = groups.get(n.split(":")[0] if ":" in n else n, 0) + 1
    assert groups["role"] == 10 and groups["unit"] == 4 and groups["recency"] == 4
    assert groups["family_kind"] == 3 and groups["family_hash"] == 16 and groups["column_hash"] == 32
    assert groups["pair"] == 55
    for scalar in ("n_slots", "n_ordered_family_slots", "n_unordered_family_slots", "same_unit", "n_units",
                   "n_roles", "units_precheck"):
        assert groups[scalar] == 1


def test_features_of_a_two_column_gap(vocab):
    f = feats(Genome("gap_vv", ("EPS_quarter_b0qtr", "Fq1_b1qtr")), vocab)
    assert f["role:eps_level"] == 1 and f["role:consensus_level"] == 1 and f["role:price"] == 0
    assert f["unit:eps"] == 2
    assert f["recency:lag0"] == 1 and f["recency:lag1_3"] == 1 and f["recency:lag4plus"] == 0
    a, b = sorted(["consensus_level", "eps_level"], key=ROLES.index)
    assert f[f"pair:{a}|{b}"] == 1 and sum(v for k, v in f.items() if k.startswith("pair:")) == 1
    assert f["n_slots"] == 2 and f["n_ordered_family_slots"] == 0 and f["n_unordered_family_slots"] == 0
    assert f["same_unit"] == 1 and f["n_units"] == 1 and f["n_roles"] == 2 and f["units_precheck"] == 0
    for name in ("EPS_quarter_b0qtr", "Fq1_b1qtr"):
        assert f[f"column_hash:{zlib.crc32(name.encode()) % 32}"] >= 1
    assert sum(v for k, v in f.items() if k.startswith("column_hash:")) == 2
    assert sum(v for k, v in f.items() if k.startswith("family_hash:")) == 0


def test_features_of_a_family_slot_and_a_unit_clash(vocab):
    f = feats(Genome("single_agg", (AggFill("mean", "WALK__ret_t"),)), vocab)
    assert f["role:return"] == 1 and f["unit:return"] == 1 and f["family_kind:lag"] == 1
    assert f["recency:lag1_3"] == 1  # the family's newest member is ret_t_b1mo
    assert f["n_ordered_family_slots"] == 1 and f[f"family_hash:{zlib.crc32(b'WALK__ret_t') % 16}"] == 1
    assert f["pair:return|return"] == 0  # one slot, no pairs
    clash = feats(Genome("gap_vv", ("prc_t_b1mo", "numup_aq_q1_b0mo")), vocab)
    assert clash["units_precheck"] == 1 and clash["same_unit"] == 0 and clash["n_units"] == 2
    machine = feats(Genome("gap_aa", (AggFill("decay", "WALK__theory_sticky_q"), AggFill("max", "WALK__fe_q"))), vocab)
    assert machine["family_kind:machine"] == 1 and machine["family_kind:lag"] == 1


def planted_labels(vocab, n, seed):
    """Label 1 iff the fill has no unit clash and uses a consensus or theory variable: a learnable rule."""
    rng = np.random.default_rng(seed)
    genomes = [random_genome(rng, vocab) for _ in range(n)]
    X = np.array([fill_features(g, vocab) for g in genomes])
    names = list(FEATURE_NAMES)
    y = ((X[:, names.index("units_precheck")] == 0)
         & ((X[:, names.index("role:consensus_level")] + X[:, names.index("role:theory_revision")]) > 0)).astype(int)
    return genomes, X, y


def test_trained_gate_learns_a_planted_rule_and_reports_heldout_fit(vocab):
    genomes, X, y = planted_labels(vocab, 1500, seed=0)
    gate, report = train_rf_gate(X, y, seed=0, holdout=0.2)
    assert {"n_train", "n_heldout", "positive_rate", "train_auc", "train_accuracy", "heldout_auc",
            "heldout_accuracy"} <= set(report)
    assert report["n_heldout"] == 300 and report["n_train"] == 1200
    assert report["heldout_auc"] > 0.95 and report["heldout_accuracy"] > 0.9
    p = np.array([gate.p_bind(g, vocab) for g in genomes[:200]])
    assert ((p >= 0) & (p <= 1)).all()
    agree = ((p >= 0.5).astype(int) == y[:200]).mean()
    assert agree > 0.9
    _, report2 = train_rf_gate(X, y, seed=0, holdout=0.2)
    assert report2 == report  # seeded


def test_single_slot_spines_are_always_bindable(vocab):
    genomes, X, y = planted_labels(vocab, 300, seed=1)
    gate, _ = train_rf_gate(X, np.zeros_like(y) if y.all() else y, seed=0, holdout=0.2)
    assert gate.p_bind(Genome("single_col", ("numup_aq_q1_b0mo",)), vocab) == 1.0
    assert gate.p_bind(Genome("single_agg", (AggFill("trend", "WALK__prc_t"),)), vocab) == 1.0
    assert set(SPINES) >= {"single_col", "single_agg"}


def test_gate_round_trips_through_a_file(vocab, tmp_path):
    genomes, X, y = planted_labels(vocab, 400, seed=2)
    gate, _ = train_rf_gate(X, y, seed=0, holdout=0.2)
    gate.save(tmp_path / "gate.pkl")
    back = RFGate.load(tmp_path / "gate.pkl")
    g = genomes[5]
    assert back.p_bind(g, vocab) == pytest.approx(gate.p_bind(g, vocab))
