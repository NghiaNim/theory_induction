"""The proposer -> binder bindability check (paper section 4.5, Appendix C.3; stage 5a of
docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md).

The proposer reads a fitted expression and its coefficient against the residual target and returns mechanisms, each
a ladder of verbal descriptions from rich to simple; the binder turns one description back into a formula in the
grammar of Fig A4 (prompt cores Figs A4/A5, domain context Fig A8 Panel A). f is bindable if some bound formula is
in f's class: the same shape and the same set of variables, with constants and variable order free (C.3).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .expr import Bin, Call, Col, Expr, Fam, Neg, Node, _is_constant, parse
from .llm import parse_json_object
from .vocab import Vocabulary


class Completer(Protocol):
    def complete(self, system: str, user: str) -> str: ...


@dataclass(frozen=True)
class Prompts:
    """Full system prompts: each core followed by one domain-context block."""
    binder: str
    proposer: str


@dataclass(frozen=True)
class Mechanism:
    theory_id: str
    ladder: tuple[str, ...]


@dataclass(frozen=True)
class BoundPair:
    theory_id: str
    description: str
    expr_text: str | None
    expr: Expr | None  # None when the binder returned null or text that does not parse in the vocabulary
    match: bool


@dataclass(frozen=True)
class BindResult:
    bindable: bool
    pairs: list[BoundPair]


def load_prompts(prompt_dir: str | Path, context: str = "quarterly") -> Prompts:
    """`{binder,proposer}_core.txt` + blank line + `context_<context>.txt` from `prompt_dir`."""
    d = Path(prompt_dir)
    ctx = (d / f"context_{context}.txt").read_text().strip()

    def system(core: str) -> str:
        return f"{(d / f'{core}_core.txt').read_text().strip()}\n\n{ctx}\n"

    return Prompts(binder=system("binder"), proposer=system("proposer"))


def _reply_object(client: Completer, system: str, user: str) -> dict | None:
    try:
        return parse_json_object(client.complete(system, user))
    except ValueError:
        return None


def propose(client: Completer, prompts: Prompts, expr_text: str, fitted_coef: float) -> list[Mechanism]:
    """The proposer's mechanisms for `expr_text`; malformed output gives [] (malformed entries are skipped)."""
    user = json.dumps({"expression": expr_text, "fitted_residual_coefficient": round(float(fitted_coef), 4)})
    obj = _reply_object(client, prompts.proposer, user)
    mechs = obj.get("mechanisms") if obj else None
    out = []
    for m in mechs if isinstance(mechs, list) else []:
        if not isinstance(m, dict) or not isinstance(m.get("theory_id"), str) or not isinstance(m.get("ladder"), list):
            continue
        ladder = tuple(r for r in m["ladder"] if isinstance(r, str) and r.strip())
        if ladder:
            out.append(Mechanism(m["theory_id"], ladder))
    return out


def bind(client: Completer, prompts: Prompts, description: str) -> str | None:
    """The binder's expression for one description; None for `{"expr": null}` or malformed output."""
    obj = _reply_object(client, prompts.binder, json.dumps({"description": description}))
    expr = obj.get("expr") if obj else None
    return expr.strip() if isinstance(expr, str) and expr.strip() else None


def _shape(node: Node) -> str:
    if _is_constant(node):
        return "c"
    if isinstance(node, (Col, Fam)):
        return "v"
    if isinstance(node, Neg):
        return f"neg({_shape(node.arg)})"
    if isinstance(node, Bin):
        a, b = _shape(node.left), _shape(node.right)
        if node.op in "+*":
            a, b = sorted((a, b))
        return f"{node.op}({a},{b})"
    if isinstance(node, Call):
        return f"{node.fn}({','.join(_shape(a) for a in node.args)})"
    raise TypeError(node)


def shape_key(expr: Expr) -> str:
    """The tree with variables -> v, constants (numbers, wildcards, k=/c= arguments) -> c, + and * operands sorted."""
    return _shape(expr.root)


def variables(expr: Expr) -> frozenset[str]:
    return frozenset(expr.columns | expr.families)


def same_class(f: Expr, g: Expr) -> bool:
    """Same shape and same variable set (C.3): constants and variable order are free."""
    return shape_key(f) == shape_key(g) and variables(f) == variables(g)


def check_bindable(client: Completer, prompts: Prompts, f: Expr, f_text: str, fitted_coef: float,
                   vocab: Vocabulary) -> BindResult:
    """One proposer call for f, one binder call per rung of every mechanism; bindable if any bound formula matches."""
    pairs = []
    for m in propose(client, prompts, f_text, fitted_coef):
        for description in m.ladder:
            text = bind(client, prompts, description)
            try:
                g = parse(text, vocab) if text is not None else None
            except ValueError:  # ExprSyntaxError, UnknownName
                g = None
            pairs.append(BoundPair(m.theory_id, description, text, g, g is not None and same_class(f, g)))
    return BindResult(any(p.match for p in pairs), pairs)
