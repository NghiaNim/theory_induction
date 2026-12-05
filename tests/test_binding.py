"""Proposer/binder bindability check and the shape-and-variables match (paper section C.3; stage 5a of the design).

A fake LLM stands in for OpenRouter: it answers the proposer and the binder from canned replies.
"""
import json

import pytest

from theory_induction.binding import (
    Mechanism, Prompts, bind, check_bindable, load_prompts, propose, same_class, shape_key, variables,
)
from theory_induction.expr import parse

PROMPTS = Prompts(binder="BINDER CORE\n\nCONTEXT", proposer="PROPOSER CORE\n\nCONTEXT")


class FakeLLM:
    """Replies by role: `proposals` for the proposer, then `bindings[description]` for each binder call."""

    def __init__(self, proposal: str, bindings: dict[str, str]):
        self.proposal, self.bindings = proposal, bindings
        self.seen = []

    def complete(self, system, user):
        self.seen.append((system, user))
        if system.startswith("PROPOSER"):
            return self.proposal
        return self.bindings[json.loads(user)["description"]]


@pytest.mark.parametrize("f, g, same", [
    ("fe_q_b1qtr - Fq1_b1qtr", "Fq1_b1qtr - fe_q_b1qtr", True),  # variable order is free
    ("agg_decay(WALK__theory_sticky_q, c=0.2453) * (1 + 0.541 * gate(-fe_q_b1qtr, 0.05))",
     "(1 + c2 * gate(-fe_q_b1qtr, c3)) * agg_decay(WALK__theory_sticky_q, c=c1)", True),  # constants free, * commutes
    ("agg_mean(WALK__drev_aq_q2, k=2)", "agg_mean(WALK__drev_aq_q2, k=k1)", True),
    ("agg_decay(WALK__theory_sticky_q, c=0.24)", "agg_decay(WALK__theory_fire_q, c=c1)", False),  # other variable
    ("fe_q_b1qtr * gate(ret_t_b1mo, 0.1)", "fe_q_b1qtr * sgate(ret_t_b1mo, c1, c2)", False),  # other shape
    ("agg_min(WALK__ret_t, k=3)", "agg_min(WALK__ret_t, k=k1) * abs(Fq2_b1qtr)", False),  # extra scaler
    ("agg_min(WALK__ret_t, k=3)", "agg_max(WALK__ret_t, k=k1)", False),  # other aggregate
])
def test_same_class_is_shape_and_variable_set(vocab, f, g, same):
    assert same_class(parse(f, vocab), parse(g, vocab)) is same


def test_shape_key_and_variables(vocab):
    e = parse("agg_min(WALK__ret_t, k=3) * abs(Fq2_b1qtr)", vocab)
    assert variables(e) == frozenset({"WALK__ret_t", "Fq2_b1qtr"})
    assert shape_key(e) == shape_key(parse("abs(Fq1_b1qtr) * agg_min(WALK__prc_t, k=k1)", vocab))
    assert "WALK__ret_t" not in shape_key(e) and "3" not in shape_key(e)


def test_load_prompts_assembles_core_and_context(tmp_path):
    for name, text in [("binder_core.txt", "BINDER\n"), ("proposer_core.txt", "PROPOSER\n"),
                       ("context_quarterly.txt", "QUARTERLY CONTEXT\n")]:
        (tmp_path / name).write_text(text)
    p = load_prompts(tmp_path)
    assert p.binder.startswith("BINDER") and p.binder.rstrip().endswith("QUARTERLY CONTEXT")
    assert p.proposer.startswith("PROPOSER") and "QUARTERLY CONTEXT" in p.proposer
    assert "\n\n" in p.binder


def test_propose_sends_expression_and_coefficient_and_parses_ladders():
    reply = json.dumps({"mechanisms": [{"theory_id": "sticky_bad_news", "ladder": ["rich", "simple"]}]})
    llm = FakeLLM(reply, {})
    out = propose(llm, PROMPTS, "0.31 * agg_decay(WALK__theory_sticky_q, c=0.25)", 0.312345)
    assert out == [Mechanism("sticky_bad_news", ("rich", "simple"))]
    system, user = llm.seen[0]
    assert system == PROMPTS.proposer
    assert json.loads(user) == {"expression": "0.31 * agg_decay(WALK__theory_sticky_q, c=0.25)",
                                "fitted_residual_coefficient": 0.3123}
    assert propose(FakeLLM("not json", {}), PROMPTS, "x", 1.0) == []


def test_bind_returns_the_expression_or_none():
    llm = FakeLLM("", {"d1": '{"expr": "fe_q_b1qtr - Fq1_b1qtr"}', "d2": '{"expr": null}', "d3": "garbage"})
    assert bind(llm, PROMPTS, "d1") == "fe_q_b1qtr - Fq1_b1qtr"
    assert llm.seen[0][0] == PROMPTS.binder and json.loads(llm.seen[0][1]) == {"description": "d1"}
    assert bind(llm, PROMPTS, "d2") is None
    assert bind(llm, PROMPTS, "d3") is None


def test_check_bindable_binds_every_rung_and_matches(vocab):
    f_text = "agg_decay(WALK__theory_sticky_q, c=0.25) * (1 + 0.5 * gate(-fe_q_b1qtr, 0.05))"
    proposal = json.dumps({"mechanisms": [
        {"theory_id": "bad_news", "ladder": ["rich", "simple"]},
        {"theory_id": "other", "ladder": ["alt"]},
    ]})
    llm = FakeLLM(proposal, {
        "rich": '{"expr": "(1 + c2 * gate(-fe_q_b1qtr, c3)) * agg_decay(WALK__theory_sticky_q, c=c1)"}',
        "simple": '{"expr": "agg_decay(WALK__theory_sticky_q, c=c1)"}',
        "alt": '{"expr": "not_a_column - Fq1_b1qtr"}',
    })
    res = check_bindable(llm, PROMPTS, parse(f_text, vocab), f_text, 0.3, vocab)
    assert res.bindable
    assert [(p.theory_id, p.description, p.match) for p in res.pairs] == [
        ("bad_news", "rich", True), ("bad_news", "simple", False), ("other", "alt", False)]
    assert res.pairs[1].expr is not None and res.pairs[2].expr is None
    assert len(llm.seen) == 4  # one proposer call, three binder calls


def test_check_bindable_without_a_match(vocab):
    f_text = "fe_q_b1qtr * gate(numup_aq_q1_b0mo, 2)"
    llm = FakeLLM(json.dumps({"mechanisms": [{"theory_id": "x", "ladder": ["d"]}]}),
                  {"d": '{"expr": "fe_q_b1qtr"}'})
    res = check_bindable(llm, PROMPTS, parse(f_text, vocab), f_text, 0.1, vocab)
    assert not res.bindable and res.pairs[0].expr is not None
    empty = check_bindable(FakeLLM('{"mechanisms": []}', {}), PROMPTS, parse(f_text, vocab), f_text, 0.1, vocab)
    assert not empty.bindable and empty.pairs == []
