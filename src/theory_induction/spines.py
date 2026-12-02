"""The 72 prespecified spines (paper Table A7) and genomes = spine + slot fills + unary decorations.

Templates use slot placeholders ``x1, x2, ...`` (v-slots: single columns) and ``A1, A2, ...`` (A-slots: an
aggregate over an ordered family), numbered separately in slot order, plus template constants ``c1...``.
A genome's fills follow the spine's slot order. Rendering renumbers so slot parameters never collide with
template constants: decay rates and dead-zone widths continue the ``c`` numbering, windows use ``k1, k2, ...``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

from .expr import Expr, parse
from .vocab import Vocabulary

AggOp = Literal["mean", "max", "min", "trend", "std", "range", "decay"]
AGG_OPS: tuple[str, ...] = ("mean", "max", "min", "trend", "std", "range", "decay")
UNARY_OPS: tuple[str, ...] = ("sign", "abs", "square", "exp", "log", "dead")
MAX_UNARY = 2


@dataclass(frozen=True)
class Spine:
    name: str
    slots: tuple[str, ...]
    template: str


def _s(name: str, slots: str, template: str) -> Spine:
    return Spine(name, tuple(s.strip() for s in slots.split(",")), template)


_TABLE_A7 = [
    _s("single_col", "v", "x1"),
    _s("single_agg", "A", "A1"),
    _s("gap_vv", "v, v", "x1 - x2"),
    _s("gap_av", "A, v", "A1 - x1"),
    _s("gap_aa", "A, A", "A1 - A2"),
    _s("sum3", "v, v, v", "x1 + (x2 - x3)"),
    _s("ratio_vv", "v, v", "x1 / x2"),
    _s("ratio_av", "A, v", "A1 / x1"),
    _s("ratio_va", "v, A", "x1 / A1"),
    _s("ratio_gap_v", "v, v, v", "(x1 - x2) / x3"),
    _s("ratio_v_floor_v", "v, v", "x1 / (c1 + x2)"),
    _s("ratio_a_floor_v", "A, v", "A1 / (c1 + x1)"),
    _s("ratio_v_floor_a", "v, A", "x1 / (c1 + A1)"),
    _s("ratio_a_floor_a", "A, A", "A1 / (c1 + A2)"),
    _s("ratio_gap_floor_v", "v, v, v", "(x1 - x2) / (c1 + x3)"),
    _s("prod_vv", "v, v", "x1 * x2"),
    _s("prod_av", "A, v", "A1 * x1"),
    _s("prod_aa", "A, A", "A1 * A2"),
    _s("factored_gap", "v, v, v", "(x1 - x2) * x3"),
    _s("gated_self_v", "v", "x1 * gate(x1, c1)"),
    _s("gated_other_v", "v, v", "x1 * gate(x2, c1)"),
    _s("gated_self_a", "A", "A1 * gate(A1, c1)"),
    _s("gated_other_a", "A, v", "A1 * gate(x1, c1)"),
    _s("gated_gap", "v, v, v", "(x1 - x2) * gate(x3, c1)"),
    _s("one_sided_gap", "v, v", "(x1 - x2) * gate(x1 - x2, c1)"),
    _s("asym_triple_v", "v, v", "x1 * x2 * gate(x2, c1)"),
    _s("asym_triple_a", "A, v", "A1 * x1 * gate(A1, c1)"),
    _s("sgated_self_v", "v", "x1 * sgate(x1, c1, c2)"),
    _s("sgated_other_v", "v, v", "x1 * sgate(x2, c1, c2)"),
    _s("sgated_self_a", "A", "A1 * sgate(A1, c1, c2)"),
    _s("sgated_other_a", "A, v", "A1 * sgate(x1, c1, c2)"),
    _s("sgated_gap", "v, v, v", "(x1 - x2) * sgate(x3, c1, c2)"),
    _s("sgated_one_sided_gap", "v, v", "(x1 - x2) * sgate(x1 - x2, c1, c2)"),
    _s("sgated_asym_triple_v", "v, v", "x1 * x2 * sgate(x2, c1, c2)"),
    _s("sgated_asym_triple_a", "A, v", "A1 * x1 * sgate(A1, c1, c2)"),
    _s("gated_by_agg_v", "v, A", "x1 * gate(A1, c1)"),
    _s("sgated_by_agg_v", "v, A", "x1 * sgate(A1, c1, c2)"),
    _s("gated_by_agg_a", "A, A", "A1 * gate(A2, c1)"),
    _s("sgated_by_agg_a", "A, A", "A1 * sgate(A2, c1, c2)"),
    _s("damped_other_v", "v, v", "x1 * (c1 + c2 * gate(x2, c3))"),
    _s("sdamped_other_v", "v, v", "x1 * (c1 + c2 * sgate(x2, c3, c4))"),
    _s("damped_self_v", "v", "x1 * (c1 + c2 * gate(x1, c3))"),
    _s("sdamped_self_v", "v", "x1 * (c1 + c2 * sgate(x1, c3, c4))"),
    _s("damped_agg", "A, v", "A1 * (c1 + c2 * gate(x1, c3))"),
    _s("sdamped_agg", "A, v", "A1 * (c1 + c2 * sgate(x1, c3, c4))"),
    _s("damped_self_a", "A", "A1 * (c1 + c2 * gate(A1, c3))"),
    _s("sdamped_self_a", "A", "A1 * (c1 + c2 * sgate(A1, c3, c4))"),
    _s("prod_ratio_v_av", "v, A, v", "x1 * (A1 / x2)"),
    _s("prod_ratio_a_av", "A, A, v", "A2 * (A1 / x1)"),
    _s("prod_ratio_v_aa", "v, A, A", "x1 * (A1 / A2)"),
    _s("prod_ratio_v_vv", "v, v, v", "x3 * (x1 / x2)"),
    _s("prod_ratio_v_va", "v, v, A", "x1 * (x2 / A1)"),
    _s("prod_ratio_a_vv", "A, v, v", "A1 * (x1 / x2)"),
    _s("ratio_prod_vv_v", "v, v, v", "x1 * x2 / x3"),
    _s("ratio_prod_av_v", "A, v, v", "A1 * x1 / x2"),
    _s("prod_ratio_gap_v", "v, v, v, v", "x4 * ((x1 - x2) / x3)"),
    _s("ratio_v_floor_ratio_vv", "v, v, v", "x1 / (c1 + x2 / x3)"),
    _s("ratio_v_floor_ratio_av", "v, v, A", "x1 / (c1 + A1 / x2)"),
    _s("self_gated_ratio_vv", "v, v, v", "x3 * gate(x1 / x2, c1) * (x1 / x2)"),
    _s("self_gated_ratio_av", "A, v, v", "x2 * gate(A1 / x1, c1) * (A1 / x1)"),
    _s("self_gated_ratio_aa", "A, A, v", "x1 * gate(A1 / A2, c1) * (A1 / A2)"),
    _s("gated_ratio_vvv", "v, v, v, v", "x4 * gate(x3, c1) * (x1 / x2)"),
    _s("gated_ratio_av", "A, v, v, v", "x3 * gate(x2, c1) * (A1 / x1)"),
    _s("gated_ratio_av_by_agg", "A, A, v, v", "x2 * gate(A2, c1) * (A1 / x1)"),
    _s("gated_by_own_ratio_v", "v, v", "x2 * gate(x2 / x1, c1)"),
    _s("gated_by_own_ratio_a", "A, v", "A1 * gate(A1 / x1, c1)"),
    _s("gated_prod_v", "v, v, v", "x1 * x2 * gate(x3, c1)"),
    _s("one_sided_gap_av", "A, v", "(A1 - x1) * gate(A1 - x1, c1)"),
    _s("damped_by_ratio_vv", "v, v, v", "x3 * (c1 + c2 * (x1 / x2))"),
    _s("damped_by_ratio_av", "A, v, v", "x2 * (c1 + c2 * (A1 / x1))"),
    _s("ratio_self_gated_num_v", "v, v, v", "x3 * (x2 * gate(x2, c1) / x1)"),
    _s("ratio_self_gated_num_a", "A, v, v", "x2 * (A1 * gate(A1, c1) / x1)"),
]
SPINES: dict[str, Spine] = {s.name: s for s in _TABLE_A7}
assert len(SPINES) == 72


@dataclass(frozen=True)
class AggFill:
    op: str
    family: str


Fill = str | AggFill


@dataclass(frozen=True)
class Genome:
    spine: str
    fills: tuple[Fill, ...]
    unary: tuple[tuple[int, str], ...] = ()

    def __post_init__(self):
        if len(self.unary) > MAX_UNARY:
            raise ValueError(f"at most {MAX_UNARY} unary decorations per candidate")
        for _, op in self.unary:
            if op not in UNARY_OPS:
                raise ValueError(f"unknown unary op {op!r}")


_PLACEHOLDER = re.compile(r"\b([xA])(\d+)\b")
_CONST = re.compile(r"\bc(\d+)\b")


def render_genome(g: Genome) -> str:
    spine = SPINES[g.spine]
    if len(g.fills) != len(spine.slots):
        raise ValueError(f"{g.spine} takes {len(spine.slots)} fills, got {len(g.fills)}")
    n_const = max((int(m) for m in _CONST.findall(spine.template)), default=0)
    next_c, next_k = n_const + 1, 1
    terms: dict[str, str] = {}
    counters = {"v": 0, "A": 0}
    for i, (slot, fill) in enumerate(zip(spine.slots, g.fills)):
        counters[slot] += 1
        if slot == "A":
            if not isinstance(fill, AggFill) or fill.op not in AGG_OPS:
                raise ValueError(f"slot {i} of {g.spine} needs an AggFill")
            if fill.op == "decay":
                term = f"agg_decay({fill.family}, c=c{next_c})"
                next_c += 1
            else:
                term = f"agg_{fill.op}({fill.family}, k=k{next_k})"
                next_k += 1
        else:
            if not isinstance(fill, str):
                raise ValueError(f"slot {i} of {g.spine} needs a column name")
            term = fill
        for idx, op in g.unary:
            if idx == i:
                if op == "dead":
                    term = f"dead({term}, c{next_c})"
                    next_c += 1
                else:
                    term = f"{op}({term})"
        terms[f"{'x' if slot == 'v' else 'A'}{counters[slot]}"] = term
    return _PLACEHOLDER.sub(lambda m: f"({terms[m.group(0)]})", spine.template)


def genome_to_expr(g: Genome, vocab: Vocabulary) -> Expr:
    return parse(render_genome(g), vocab)


def random_fill(rng: np.random.Generator, slot: str, columns: Sequence[str], families: Sequence[str]) -> Fill:
    if slot == "A":
        return AggFill(str(rng.choice(AGG_OPS)), str(rng.choice(families)))
    return str(rng.choice(columns))


def random_genome(rng: np.random.Generator, vocab: Vocabulary, spine: str | None = None,
                  columns: Sequence[str] | None = None, families: Sequence[str] | None = None,
                  p_unary: float = 0.15) -> Genome:
    columns = list(columns) if columns is not None else list(vocab.columns)
    families = list(families) if families is not None else list(vocab.families)
    name = spine or str(rng.choice(list(SPINES)))
    slots = SPINES[name].slots
    fills = tuple(random_fill(rng, s, columns, families) for s in slots)
    unary = []
    for _ in range(MAX_UNARY):
        if rng.random() < p_unary:
            unary.append((int(rng.integers(len(slots))), str(rng.choice(UNARY_OPS))))
    return Genome(name, fills, tuple(unary))
