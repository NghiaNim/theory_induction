import numpy as np
import pytest

from conftest import random_frame_df
from theory_induction import ops
from theory_induction.expr import ExprSyntaxError, UnknownName, evaluate, parse
from theory_induction.frame import Frame
from theory_induction.paper_theories import PUBLISHED

BAD_NEWS = PUBLISHED["sticky_unless_bad_news"]


@pytest.fixture(scope="module")
def frame(vocab):
    return Frame(random_frame_df(64, seed=1), vocab)


def test_parse_metadata(vocab):
    e = parse(BAD_NEWS, vocab)
    assert e.params == ["c1", "c2", "c3"]
    assert e.families == {"WALK__theory_sticky_q"}
    assert e.columns == {"fe_q_b1qtr"}


def test_unknown_names_rejected(vocab):
    with pytest.raises(UnknownName):
        parse("foo + 1", vocab)
    with pytest.raises((UnknownName, ExprSyntaxError)):
        parse("__import__('os')", vocab)
    with pytest.raises(ExprSyntaxError):
        parse("Fq2_b1qtr.real", vocab)
    with pytest.raises(ExprSyntaxError):
        parse("agg_mean(Fq2_b1qtr, k=2)", vocab)  # aggregate needs a family


def test_slash_is_protected_division(vocab, frame):
    e = parse("Fq2_b1qtr / Fq1_b1qtr", vocab)
    expected = ops.pdiv(frame.col("Fq2_b1qtr"), frame.col("Fq1_b1qtr"))
    np.testing.assert_allclose(evaluate(e, frame, {}), expected)


def test_window_param_rounds(vocab, frame):
    e = parse("agg_mean(WALK__ret_t, k=k1)", vocab)
    np.testing.assert_allclose(evaluate(e, frame, {"k1": 2.7}), ops.agg_mean(frame.fam("WALK__ret_t"), 3))


def test_bad_news_evaluates(vocab, frame):
    e = parse(BAD_NEWS, vocab)
    out = evaluate(e, frame, {"c1": 0.25, "c2": 0.54, "c3": 0.05})
    g = ops.agg_decay(frame.fam("WALK__theory_sticky_q"), 0.25)
    bad = (frame.col("fe_q_b1qtr") <= -0.05).astype(float)
    np.testing.assert_allclose(out, g * (1 + 0.54 * bad))


def test_node_count(vocab):
    assert parse("Fq2_b1qtr - fe_q_b1qtr", vocab).nodes == 3
    assert parse(BAD_NEWS, vocab).nodes == 8  # decay, family, *, +, *, gate, neg, column


def test_render_round_trips(vocab):
    for src in [BAD_NEWS, "-(Fq2_b1qtr - Fq1_b1qtr) / (c1 + abs(Fq2_b1qtr))",
                "sgate(fe_q_b1qtr / abs(Fq2_b1qtr), c1, c2) * abs(Fq2_b1qtr)",
                "dead(agg_trend(WALK__prc_t, k=k1), c1) - 2.5"]:
        e = parse(src, vocab)
        assert parse(e.render(), vocab).render() == e.render()


def test_nan_inputs_do_not_raise(vocab):
    df = random_frame_df(10, seed=2)
    df.loc[:4, "fe_q_b1qtr"] = np.nan
    out = evaluate(parse(BAD_NEWS, vocab), Frame(df, vocab), {"c1": 0.2, "c2": 0.5, "c3": 0.05})
    assert np.isnan(out[:5]).all() and np.isfinite(out[5:]).all()


def test_constant_expression_broadcasts(vocab, frame):
    assert evaluate(parse("c1", vocab), frame, {"c1": 2.0}).shape == (frame.n,)


def test_zero_fill_convention(vocab):
    df = random_frame_df(4, seed=3)
    df.loc[0, "Fq1_b1qtr"] = np.nan
    df.loc[0, ["ret_t_b1mo", "ret_t_b2mo", "ret_t_b3mo"]] = [1.0, np.nan, 3.0]
    raw, filled = Frame(df, vocab), Frame(df, vocab, fill_missing=0.0)
    gap = parse("Fq2_b1qtr - Fq1_b1qtr", vocab)
    assert np.isnan(evaluate(gap, raw, {})[0])
    assert evaluate(gap, filled, {})[0] == pytest.approx(df.loc[0, "Fq2_b1qtr"])
    mean3 = parse("agg_mean(WALK__ret_t, k=3)", vocab)
    assert evaluate(mean3, raw, {})[0] == pytest.approx(2.0)
    assert evaluate(mean3, filled, {})[0] == pytest.approx(4.0 / 3.0)
    assert evaluate(gap, filled.take(np.array([0, 1])), {})[0] == pytest.approx(df.loc[0, "Fq2_b1qtr"])


def test_frame_rejects_missing_vocab_columns(vocab):
    df = random_frame_df(4, seed=3).drop(columns=["Fq1_b1qtr"])
    with pytest.raises(KeyError, match="Fq1_b1qtr"):
        Frame(df, vocab)
    Frame(df, vocab.restrict(c for c in vocab.columns if c != "Fq1_b1qtr"))


def test_frame_handles_nullable_dtypes_and_nested_takes(vocab):
    import pandas as pd
    df = random_frame_df(6, seed=4)
    df["Fq1_b1qtr"] = pd.array([1.0, None, 3.0, 4.0, 5.0, 6.0], dtype="Float64")
    frame = Frame(df, vocab)
    assert np.isnan(frame.col("Fq1_b1qtr")[1])
    nested = frame.take(np.array([1, 3, 5])).take(np.array([2, 0]))
    np.testing.assert_allclose(nested.col("Fq2_b1qtr"), df["Fq2_b1qtr"].to_numpy()[[5, 1]])
    assert frame._cols.keys() == {"Fq1_b1qtr"}  # sub-frames do not populate the parent's cache


def test_parser_rejects_non_constant_windows(vocab):
    with pytest.raises(ExprSyntaxError):
        parse("agg_mean(WALK__ret_t, k=Fq2_b1qtr)", vocab)
    assert parse("agg_decay(WALK__ret_t, c=-c1)", vocab).params == ["c1"]


def test_repeated_subtrees_are_shared(vocab):
    e = parse("agg_decay(WALK__theory_sticky_q, c=c1) * sgate(agg_decay(WALK__theory_sticky_q, c=c1), c2, c3)",
              vocab)
    assert e.root.left is e.root.right.args[0]


def test_deep_nesting_is_a_syntax_error(vocab):
    with pytest.raises(ExprSyntaxError):
        parse("-" * 20000 + "Fq1_b1qtr", vocab)
