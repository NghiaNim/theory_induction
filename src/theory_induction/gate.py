"""Bindability gates used inside the search (paper section 4.5, Appendix C.3).

The paper's gate is a random forest trained on LLM proposer/binder verdicts (p_bind >= 0.5 keeps a candidate).
Until those labels exist, `UnitsGate` encodes the one rule the paper states explicitly — a difference or sum of
quantities in different units (e.g. a price minus a count) means nothing — and passes everything else.
"""
from __future__ import annotations

from typing import Protocol

from .expr import Bin, Call, Col, Fam, Neg, Node, Num, Param
from .spines import Genome, genome_to_expr
from .vocab import Vocabulary

UNITLESS = "1"
WILDCARD = None
# Transcendental ops need a dimensionless (or, for log, a positive-scale) argument; exp/log of a signed
# dollars-per-share quantity changes meaning with the unit, so no theory would write it.
EXP_OK = {UNITLESS, "return", WILDCARD}
LOG_OK = {UNITLESS, "price", "count", WILDCARD}


class BindabilityGate(Protocol):
    def p_bind(self, g: Genome, vocab: Vocabulary) -> float: ...


class UnitMismatch(Exception):
    pass


def _unit(node: Node, vocab: Vocabulary):
    if isinstance(node, (Num, Param)):
        return WILDCARD
    if isinstance(node, Col):
        return vocab.columns[node.name].unit
    if isinstance(node, Fam):
        return vocab.columns[vocab.families[node.name].members[0]].unit
    if isinstance(node, Neg):
        return _unit(node.arg, vocab)
    if isinstance(node, Bin):
        a, b = _unit(node.left, vocab), _unit(node.right, vocab)
        if node.op in "+-":
            if a is not WILDCARD and b is not WILDCARD and a != b:
                raise UnitMismatch(f"{a} {node.op} {b}")
            return a if a is not WILDCARD else b
        if a is WILDCARD or b is WILDCARD:
            return a if a is not WILDCARD else b
        if node.op == "/" and a == b:
            return UNITLESS
        if a == UNITLESS or b == UNITLESS:
            return b if a == UNITLESS else a
        return f"({a}{node.op}{b})"
    if isinstance(node, Call):
        if node.fn.startswith("agg_"):
            return _unit(node.args[0], vocab)
        inner = [_unit(a, vocab) for a in node.args]  # checks nested arithmetic
        if node.fn == "exp" and inner[0] not in EXP_OK:
            raise UnitMismatch(f"exp of {inner[0]}")
        if node.fn == "log" and inner[0] not in LOG_OK:
            raise UnitMismatch(f"log of {inner[0]}")
        if node.fn in ("gate", "sgate", "sign", "exp", "log"):
            return UNITLESS
        if node.fn == "pdiv":
            return _unit(Bin("/", node.args[0], node.args[1]), vocab)
        if node.fn == "square":
            return f"({inner[0]}^2)" if inner[0] not in (WILDCARD, UNITLESS) else inner[0]
        return inner[0]  # abs, dead keep the unit
    raise TypeError(node)


class UnitsGate:
    """p_bind = 0 if any +/- mixes units, else 1."""

    def p_bind(self, g: Genome, vocab: Vocabulary) -> float:
        try:
            _unit(genome_to_expr(g, vocab).root, vocab)
        except UnitMismatch:
            return 0.0
        return 1.0
