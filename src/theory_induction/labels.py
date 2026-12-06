"""Labels for the bindability proxy (paper Appendix C.3, Table A8; stage 5b of
docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md).

Fills are sampled uniformly over the 72 spines and labeled by the proposer -> binder check: a fill is bindable if
some bound formula is in its class. Every bound formula f' that maps onto a spine is itself bindable by construction,
so each one outside the sampled fill's class adds a positive "bound-back" example. Single-slot spines are deemed
bindable without an LLM call.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .binding import Completer, Prompts, check_bindable, shape_key, variables
from .expr import AGG_TABLE, Bin, Call, Col, Expr, Neg, Node, Num, Param, _is_constant, parse, render
from .rf_gate import SINGLE_SLOT
from .spines import AGG_OPS, MAX_UNARY, SPINES, UNARY_OPS, AggFill, Fill, Genome, genome_to_expr, random_genome
from .vocab import Column, Vocabulary

FitFn = Callable[[Expr], tuple[Mapping[str, float], float]]


@dataclass(frozen=True)
class LabeledExample:
    genome: Genome
    label: int
    source: str  # "single_slot" | "sampled" | "bound_back"
    description: str | None = None  # the matching (sampled) or binding (bound_back) description
    expr_text: str | None = None  # the formula the proposer saw (sampled) or the binder returned (bound_back)


def sample_genomes(rng: np.random.Generator, vocab: Vocabulary, n: int, columns: Sequence[str] | None = None,
                   families: Sequence[str] | None = None, p_unary: float = 0.15) -> list[Genome]:
    """`n` fills: a spine uniformly from the 72, slots filled at random, at most two unary operations."""
    return [random_genome(rng, vocab, columns=columns, families=families, p_unary=p_unary) for _ in range(n)]


def _with_numbers(node: Node, params: Mapping[str, float], sig: int) -> Node:
    if isinstance(node, Param):
        v = float(f"{float(params[node.name]):.{sig}g}")
        if not np.isfinite(v):
            raise ValueError(f"{node.name} = {v} cannot be written as a number")
        return Neg(Num(-v)) if v < 0 else Num(v)
    if isinstance(node, Neg):
        return Neg(_with_numbers(node.arg, params, sig))
    if isinstance(node, Bin):
        return Bin(node.op, _with_numbers(node.left, params, sig), _with_numbers(node.right, params, sig))
    if isinstance(node, Call):
        return Call(node.fn, tuple(_with_numbers(a, params, sig) for a in node.args))
    return node


def render_with_params(expr: Expr, params: Mapping[str, float], sig: int = 4) -> str:
    """The expression with its wildcards replaced by the fitted numbers (`sig` significant digits)."""
    return render(_with_numbers(expr.root, params, sig))


# ------------------------------------------------------------- expression -> genome

_SLOT_NAMES = [f"{k}{i}" for k in "xA" for i in range(1, 5)]
_PATTERN_VOCAB = Vocabulary({n: Column(n, "", "", 0, "") for n in _SLOT_NAMES}, {})
# Spine templates as trees (slot placeholders are Col nodes), the most specific first: fewest slots, then Table A7.
_PATTERNS = [(name, parse(SPINES[name].template, _PATTERN_VOCAB).root)
             for name in sorted(SPINES, key=lambda s: len(SPINES[s].slots))]

Reading = tuple[Fill, tuple[str, ...]]  # a slot term: its fill and its unary operations, innermost first


def _slot_reading(node: Node, kind: str) -> Reading | None:
    """A slot term = a column (v-slot) or an aggregate of a family (A-slot) under unary operations."""
    ops: list[str] = []
    while isinstance(node, Call) and node.fn in UNARY_OPS:
        if node.fn == "dead":
            if not _is_constant(node.args[1]):
                return None
        ops.append(node.fn)
        node = node.args[0]
    if kind == "x" and isinstance(node, Col):
        fill: Fill = node.name
    elif kind == "A" and isinstance(node, Call) and node.fn in AGG_TABLE and node.fn[len("agg_"):] in AGG_OPS:
        fill = AggFill(node.fn[len("agg_"):], node.args[0].name)
    else:
        return None
    return fill, tuple(reversed(ops))


def _match(pat: Node, node: Node, env: dict[str, Reading]):
    """Every slot assignment under which `node` is `pat` (+ and * commutative; template constants match any
    constant); a slot used twice must hold the same term."""
    if isinstance(pat, Col):
        reading = _slot_reading(node, pat.name[0])
        if reading is not None and env.get(pat.name, reading) == reading:
            yield {**env, pat.name: reading}
    elif isinstance(pat, (Num, Param)):
        if _is_constant(node):
            yield env
    elif isinstance(pat, Neg):
        if isinstance(node, Neg):
            yield from _match(pat.arg, node.arg, env)
    elif isinstance(pat, Bin):
        if isinstance(node, Bin) and node.op == pat.op:
            orders = [(node.left, node.right)] + ([(node.right, node.left)] if pat.op in "+*" else [])
            for a, b in orders:
                for e in _match(pat.left, a, env):
                    yield from _match(pat.right, b, e)
    elif isinstance(pat, Call):
        if isinstance(node, Call) and node.fn == pat.fn and len(node.args) == len(pat.args):
            yield from _match_args(pat.args, node.args, env)


def _match_args(pats: Sequence[Node], nodes: Sequence[Node], env: dict[str, Reading]):
    if not pats:
        yield env
        return
    for e in _match(pats[0], nodes[0], env):
        yield from _match_args(pats[1:], nodes[1:], e)


def genome_from_expr(expr: Expr, vocab: Vocabulary) -> Genome | None:
    """The spine-and-fill reading of an expression (e.g. a binder's formula), or None if no spine fits.

    Unifies with each template, + and * commutative, any column or aggregate of a family in a slot, at most
    MAX_UNARY unary operations (`spines.UNARY_OPS`) wrapping slot terms. Several spines can fit one formula (a
    repeated variable fits a "self" spine and its "other" twin); the one with the fewest slots wins.
    """
    for name, pat in _PATTERNS:
        spine = SPINES[name]
        for env in _match(pat, expr.root, {}):
            counters = {"v": 0, "A": 0}
            fills, unary = [], []
            for i, slot in enumerate(spine.slots):
                counters[slot] += 1
                fill, ops = env[f"{'x' if slot == 'v' else 'A'}{counters[slot]}"]
                fills.append(fill)
                unary += [(i, op) for op in ops]
            if len(unary) <= MAX_UNARY:
                return Genome(name, tuple(fills), tuple(unary))
    return None


# ------------------------------------------------------------- labeling


def _class_key(e: Expr) -> tuple[str, frozenset[str]]:
    return shape_key(e), variables(e)


def label_genome(genome: Genome, client: Completer, prompts: Prompts, vocab: Vocabulary,
                 fit_fn: FitFn) -> list[LabeledExample]:
    """The sampled example (label = bindable) and one bound-back example (label 1) per distinct class of bound
    formula that maps onto a spine and lies outside the fill's class. Single-slot spines: label 1, no LLM call.

    `fit_fn(expr) -> (params, fitted_coef)` fits the wildcards (in production: against m-hat on folds 1-4) and
    gives the coefficient on f from the joint regression, which the proposer reads.
    """
    if genome.spine in SINGLE_SLOT:
        return [LabeledExample(genome, 1, "single_slot")]
    f = genome_to_expr(genome, vocab)
    params, coef = fit_fn(f)
    text = render_with_params(f, params)
    res = check_bindable(client, prompts, f, text, coef, vocab)
    match = next((p.description for p in res.pairs if p.match), None)
    out = [LabeledExample(genome, int(res.bindable), "sampled", match, text)]
    seen = {_class_key(f)}
    for p in res.pairs:
        g = genome_from_expr(p.expr, vocab) if p.expr is not None else None
        if g is None:
            continue
        key = _class_key(genome_to_expr(g, vocab))
        if key not in seen:
            seen.add(key)
            out.append(LabeledExample(g, 1, "bound_back", p.description, p.expr_text))
    return out


SOURCES = ("sampled", "bound_back", "single_slot")  # LabeledExample.source, in the order progress lines show them


def progress_line(done: int, total: int, calls: int, spent_usd: float, sources: Mapping[str, int],
                  errors: int) -> str:
    """One labeling progress line, e.g. "50/920 fills, 230 calls, $1.85, examples: sampled 49, bound_back 28,
    single_slot 1, errors 0" (example counts in `SOURCES` order, any other source after them)."""
    names = [s for s in SOURCES if s in sources] + sorted(s for s in sources if s not in SOURCES)
    examples = ", ".join(f"{s} {sources[s]}" for s in names) or "none"
    return f"{done}/{total} fills, {calls} calls, ${spent_usd:.2f}, examples: {examples}, errors {errors}"


# ------------------------------------------------------------- JSON


def genome_to_json(g: Genome) -> dict:
    fills = [{"op": f.op, "family": f.family} if isinstance(f, AggFill) else f for f in g.fills]
    return {"spine": g.spine, "fills": fills, "unary": [[i, op] for i, op in g.unary]}


def genome_from_json(d: Mapping) -> Genome:
    fills = tuple(AggFill(f["op"], f["family"]) if isinstance(f, Mapping) else str(f) for f in d["fills"])
    return Genome(d["spine"], fills, tuple((int(i), str(op)) for i, op in d["unary"]))
