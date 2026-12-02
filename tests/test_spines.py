import zlib

import numpy as np
import pytest

from conftest import random_frame_df
from theory_induction.expr import evaluate, parse
from theory_induction.frame import Frame
from theory_induction.spines import SPINES, AggFill, Genome, genome_to_expr, random_genome


@pytest.fixture(scope="module")
def frame(vocab):
    return Frame(random_frame_df(200, seed=3), vocab)


def test_all_72_spines():
    assert len(SPINES) == 72


def test_slot_types_match_table_a7():
    assert SPINES["damped_agg"].slots == ("A", "v")
    assert SPINES["prod_ratio_gap_v"].slots == ("v", "v", "v", "v")
    assert SPINES["gated_ratio_av_by_agg"].slots == ("A", "A", "v", "v")
    assert SPINES["single_col"].slots == ("v",)
    assert SPINES["sgated_by_agg_v"].slots == ("v", "A")


def test_bad_news_genome(vocab, frame):
    g = Genome("damped_agg", (AggFill("decay", "WALK__theory_sticky_q"), "fe_q_b1qtr"))
    e = genome_to_expr(g, vocab)
    assert len(e.params) == 4
    assert e.families == {"WALK__theory_sticky_q"} and e.columns == {"fe_q_b1qtr"}
    out = evaluate(e, frame, {p: 0.3 for p in e.params})
    assert np.isfinite(out).all()


def test_unary_decoration_rendered(vocab):
    g = Genome("prod_av", (AggFill("min", "WALK__ret_t"), "Fq2_b1qtr"), unary=((1, "abs"),))
    assert "abs(Fq2_b1qtr)" in genome_to_expr(g, vocab).render()
    g2 = Genome("single_agg", (AggFill("decay", "WALK__theory_sticky_q"),), unary=((0, "dead"),))
    assert genome_to_expr(g2, vocab).render().startswith("dead(agg_decay(")


@pytest.mark.parametrize("name", sorted(SPINES))
def test_every_spine_evaluates_without_inf(name, vocab, frame):
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    for _ in range(5):
        g = random_genome(rng, vocab, spine=name)
        assert g.spine == name
        e = genome_to_expr(g, vocab)
        out = evaluate(e, frame, {p: 0.5 for p in e.params})
        assert not np.isinf(out).any()


def test_fills_respect_slot_types(vocab):
    rng = np.random.default_rng(0)
    for _ in range(200):
        g = random_genome(rng, vocab)
        for slot, fill in zip(SPINES[g.spine].slots, g.fills):
            assert isinstance(fill, AggFill) == (slot == "A")


def test_too_many_unary_ops_rejected(vocab):
    with pytest.raises(ValueError):
        Genome("single_col", ("Fq2_b1qtr",), unary=((0, "abs"), (0, "log"), (0, "sign")))
    with pytest.raises(ValueError):
        genome_to_expr(Genome("gap_vv", ("Fq2_b1qtr",)), vocab)  # wrong number of fills


@pytest.mark.parametrize("name", sorted(SPINES))
def test_render_preserves_the_tree(name, vocab):
    rng = np.random.default_rng(zlib.crc32(name.encode()) + 1)
    for _ in range(5):
        e = genome_to_expr(random_genome(rng, vocab, spine=name), vocab)
        assert parse(e.render(), vocab).root == e.root, e.render()


def test_protected_division_is_not_reassociated(vocab):
    import pandas as pd
    df = random_frame_df(3, seed=0)
    df["Fq2_b1qtr"] = [0.0, 2.0, 1.0]  # x2 = 0 in row 0
    df["Fq1_b1qtr"] = [1.0, 4.0, -5.0]
    df["Fq3_b1qtr"] = [0.5, 5.0, 1.0]
    frame = Frame(pd.DataFrame(df), vocab)
    e = genome_to_expr(Genome("prod_ratio_v_vv", ("Fq1_b1qtr", "Fq2_b1qtr", "Fq3_b1qtr")), vocab)
    np.testing.assert_allclose(evaluate(parse(e.render(), vocab), frame, {}), evaluate(e, frame, {}))
