"""Labels for the bindability proxy: sampled fills labeled by proposer -> binder, plus bound-back f' (section C.3).

Stage 5b of docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md. A fake LLM stands in for OpenRouter.
"""
import json

import numpy as np
import pytest

from theory_induction.binding import Prompts, same_class
from theory_induction.expr import parse
from theory_induction.labels import genome_from_expr, label_genome, render_with_params, sample_genomes
from theory_induction.spines import SPINES, AggFill, Genome, genome_to_expr, random_genome, render_genome

PROMPTS = Prompts(binder="BINDER\n\nCTX", proposer="PROPOSER\n\nCTX")


class FakeLLM:
    def __init__(self, proposal, bindings):
        self.proposal, self.bindings, self.seen = proposal, bindings, []

    def complete(self, system, user):
        self.seen.append((system, user))
        if system.startswith("PROPOSER"):
            return self.proposal
        return self.bindings[json.loads(user)["description"]]


# ------------------------------------------------------------- expression -> genome


def test_every_rendered_genome_maps_back_to_an_equivalent_genome(vocab):
    rng = np.random.default_rng(0)
    for name in SPINES:
        for _ in range(3):
            g = random_genome(rng, vocab, spine=name, p_unary=0.3)
            e = genome_to_expr(g, vocab)
            back = genome_from_expr(e, vocab)
            assert back is not None, render_genome(g)
            assert same_class(genome_to_expr(back, vocab), e), (render_genome(g), render_genome(back))


def test_binder_style_expressions_map_onto_spines(vocab):
    g = genome_from_expr(parse("abs(Fq2_b1qtr) * agg_min(WALK__ret_t, k=k1)", vocab), vocab)
    assert g is not None and SPINES[g.spine].template in ("A1 * x1",)
    assert set(g.fills) == {AggFill("min", "WALK__ret_t"), "Fq2_b1qtr"} and len(g.unary) == 1
    g2 = genome_from_expr(parse("(1 + c2 * gate(-fe_q_b1qtr, c3)) * agg_decay(WALK__theory_sticky_q, c=c1)",
                                vocab), vocab)
    assert g2 is None or same_class(genome_to_expr(g2, vocab), parse(
        "agg_decay(WALK__theory_sticky_q, c=c1) * (1 + c2 * gate(-fe_q_b1qtr, c3))", vocab))
    assert genome_from_expr(parse("fe_q_b1qtr * fe_q_b2qtr * fe_q_b3qtr * fe_q_b4qtr", vocab), vocab) is None
    three_unary = parse("abs(sign(log(EPS_quarter_b0qtr))) - Fq1_b1qtr", vocab)
    assert genome_from_expr(three_unary, vocab) is None  # over the budget of two unary operations


def test_render_with_params_writes_fitted_numbers(vocab):
    e = parse("agg_decay(WALK__theory_sticky_q, c=c1) * gate(-fe_q_b1qtr, c2)", vocab)
    text = render_with_params(e, {"c1": 0.2453, "c2": 0.05})
    assert "c1" not in text and "c2" not in text and "0.2453" in text and "0.05" in text
    assert same_class(parse(text, vocab), e)


def test_sample_genomes_is_seeded_and_covers_spines(vocab):
    a = sample_genomes(np.random.default_rng(3), vocab, 400)
    b = sample_genomes(np.random.default_rng(3), vocab, 400)
    assert a == b and len(a) == 400
    assert len({g.spine for g in a}) > 50
    assert all(len(g.unary) <= 2 for g in a)


# ------------------------------------------------------------- labeling one fill


def fit_fn(expr):
    """Stand-in for the constant fit against m-hat: every wildcard 0.5, fitted coefficient 0.3."""
    return {p: 0.5 for p in expr.params}, 0.3


def test_single_slot_fills_are_bindable_without_llm_calls(vocab):
    llm = FakeLLM("", {})
    ex = label_genome(Genome("single_col", ("numup_aq_q1_b0mo",)), llm, PROMPTS, vocab, fit_fn)
    assert [(e.label, e.source) for e in ex] == [(1, "single_slot")]
    assert llm.seen == []


def test_a_matching_binding_labels_the_fill_and_adds_bound_back_examples(vocab):
    g = Genome("gated_other_v", ("fe_q_b1qtr", "ret_t_b1mo"))
    proposal = json.dumps({"mechanisms": [{"theory_id": "t", "ladder": ["rich", "simple"]},
                                          {"theory_id": "u", "ladder": ["other"]}]})
    llm = FakeLLM(proposal, {
        "rich": '{"expr": "fe_q_b1qtr * gate(ret_t_b1mo, c1)"}',           # same class as g: label 1
        "simple": '{"expr": "fe_q_b1qtr"}',                                # bound back: a single column
        "other": '{"expr": "fe_q_b1qtr * fe_q_b2qtr * fe_q_b3qtr * fe_q_b4qtr"}',  # no spine: dropped
    })
    ex = label_genome(g, llm, PROMPTS, vocab, fit_fn)
    assert ex[0].genome == g and ex[0].label == 1 and ex[0].source == "sampled"
    back = [e for e in ex if e.source == "bound_back"]
    assert all(e.label == 1 for e in back)
    assert any(e.genome == Genome("single_col", ("fe_q_b1qtr",)) for e in back)
    assert len(back) == 1  # f' in the same class as the fill adds nothing; the non-spine one is dropped
    system, user = llm.seen[0]
    assert system == PROMPTS.proposer and "0.5" in json.loads(user)["expression"]
    assert json.loads(user)["fitted_residual_coefficient"] == pytest.approx(0.3)


def test_no_match_labels_the_fill_unbindable(vocab):
    g = Genome("gap_vv", ("prc_t_b1mo", "numup_aq_q1_b0mo"))
    llm = FakeLLM(json.dumps({"mechanisms": []}), {})
    ex = label_genome(g, llm, PROMPTS, vocab, fit_fn)
    assert [(e.label, e.source) for e in ex] == [(0, "sampled")]
