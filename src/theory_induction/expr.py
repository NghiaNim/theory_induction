"""Expressions in the binder grammar (paper Fig A4): parse, render, count nodes, evaluate.

Grammar: infix + - * / (``/`` is protected division), unary minus, ``gate(a, b)``, ``sgate(x, c, s)``,
``dead(x, c)``, ``sign/abs/square/exp/log(x)``, ``pdiv(a, b)``, window aggregates
``agg_{mean,max,min,trend,std,range}(FAMILY, k=...)`` and ``agg_decay(FAMILY, c=...)``. Terminals are vocabulary
columns, wildcards ``c<N>``/``k<N>`` (inner constants fitted downstream) and numeric literals.
Parsing uses Python's ``ast`` under a whitelist; nothing is ever evaluated as Python.
"""
from __future__ import annotations

import ast
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from . import ops
from .frame import Frame
from .vocab import Vocabulary

PARAM_RE = re.compile(r"^[ck]\d+$")
WINDOW_AGGS = {"agg_mean", "agg_max", "agg_min", "agg_trend", "agg_std", "agg_range"}
AGGS = WINDOW_AGGS | {"agg_decay"}
FUNCS = {"gate": 2, "sgate": 3, "dead": 2, "pdiv": 2, "sign": 1, "abs": 1, "square": 1, "exp": 1, "log": 1}
BINOPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
PREC = {"+": 1, "-": 1, "*": 2, "/": 2}


class ExprSyntaxError(ValueError):
    pass


class UnknownName(ExprSyntaxError):
    pass


# ------------------------------------------------------------------- nodes


@dataclass(frozen=True)
class Num:
    value: float


@dataclass(frozen=True)
class Col:
    name: str


@dataclass(frozen=True)
class Fam:
    name: str


@dataclass(frozen=True)
class Param:
    name: str


@dataclass(frozen=True)
class Neg:
    arg: "Node"


@dataclass(frozen=True)
class Bin:
    op: str
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class Call:
    fn: str
    args: tuple["Node", ...]


Node = Num | Col | Fam | Param | Neg | Bin | Call


# -------------------------------------------------------------------- parse


def _to_node(n: ast.AST, vocab: Vocabulary) -> Node:
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
        return Num(float(n.value))
    if isinstance(n, ast.Name):
        if PARAM_RE.match(n.id):
            return Param(n.id)
        if n.id in vocab.columns:
            return Col(n.id)
        if n.id in vocab.families:
            return Fam(n.id)
        raise UnknownName(f"unknown name {n.id!r}")
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
        arg = _to_node(n.operand, vocab)
        return Neg(arg) if isinstance(n.op, ast.USub) else arg
    if isinstance(n, ast.BinOp) and type(n.op) in BINOPS:
        return Bin(BINOPS[type(n.op)], _to_node(n.left, vocab), _to_node(n.right, vocab))
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
        fn = n.func.id
        args = [_to_node(a, vocab) for a in n.args]
        kwargs = {kw.arg: _to_node(kw.value, vocab) for kw in n.keywords}
        if fn in AGGS:
            key = "c" if fn == "agg_decay" else "k"
            if set(kwargs) - {key} or len(args) + len(kwargs) != 2:
                raise ExprSyntaxError(f"{fn} takes (FAMILY, {key}=...)")
            par = kwargs.get(key, args[1] if len(args) > 1 else None)
            if not isinstance(args[0], Fam):
                raise ExprSyntaxError(f"{fn} needs a family as its first argument")
            return Call(fn, (args[0], par))
        if fn in FUNCS:
            if kwargs or len(args) != FUNCS[fn]:
                raise ExprSyntaxError(f"{fn} takes {FUNCS[fn]} positional arguments")
            if any(isinstance(a, Fam) for a in args):
                raise ExprSyntaxError("families may only appear inside aggregates")
            return Call(fn, tuple(args))
        raise UnknownName(f"unknown function {fn!r}")
    raise ExprSyntaxError(f"unsupported syntax: {ast.dump(n)[:80]}")


@dataclass(frozen=True)
class Expr:
    root: Node
    params: list[str] = field(compare=False)
    columns: set[str] = field(compare=False)
    families: set[str] = field(compare=False)
    nodes: int = field(compare=False)

    def render(self) -> str:
        return render(self.root)


def _walk(node: Node):
    yield node
    if isinstance(node, Neg):
        yield from _walk(node.arg)
    elif isinstance(node, Bin):
        yield from _walk(node.left)
        yield from _walk(node.right)
    elif isinstance(node, Call):
        for a in node.args:
            yield from _walk(a)


def make_expr(root: Node) -> Expr:
    params: list[str] = []
    cols: set[str] = set()
    fams: set[str] = set()
    nodes = 0
    for nd in _walk(root):
        if isinstance(nd, Param):
            if nd.name not in params:
                params.append(nd.name)
        elif isinstance(nd, Col):
            cols.add(nd.name)
            nodes += 1
        elif isinstance(nd, Fam):
            fams.add(nd.name)
            nodes += 1
        elif isinstance(nd, (Neg, Bin, Call)):
            nodes += 1
    if isinstance(root, Fam):
        raise ExprSyntaxError("a bare family is not an expression")
    return Expr(root, params, cols, fams, nodes)


def parse(src: str, vocab: Vocabulary) -> Expr:
    try:
        tree = ast.parse(src.strip(), mode="eval")
    except SyntaxError as e:
        raise ExprSyntaxError(str(e)) from e
    return make_expr(_to_node(tree.body, vocab))


# ------------------------------------------------------------------- render


def _fmt_num(v: float) -> str:
    return str(int(v)) if float(v).is_integer() and abs(v) < 1e15 else format(v, ".12g")


def _prec(node: Node) -> int:
    if isinstance(node, Bin):
        return PREC[node.op]
    if isinstance(node, Neg):
        return 3
    return 4


def render(node: Node) -> str:
    if isinstance(node, Num):
        return _fmt_num(node.value)
    if isinstance(node, (Col, Fam, Param)):
        return node.name
    if isinstance(node, Neg):
        inner = render(node.arg)
        return f"-{inner}" if _prec(node.arg) >= 3 else f"-({inner})"
    if isinstance(node, Bin):
        p = PREC[node.op]
        left = render(node.left)
        if _prec(node.left) < p:
            left = f"({left})"
        right = render(node.right)
        # Any same-precedence right child keeps its parentheses: protected division is not associative,
        # so x * (a / b) must not become x * a / b.
        if _prec(node.right) <= p:
            right = f"({right})"
        return f"{left} {node.op} {right}"
    if isinstance(node, Call):
        if node.fn in AGGS:
            key = "c" if node.fn == "agg_decay" else "k"
            return f"{node.fn}({render(node.args[0])}, {key}={render(node.args[1])})"
        return f"{node.fn}({', '.join(render(a) for a in node.args)})"
    raise TypeError(node)


# ----------------------------------------------------------------- evaluate

_ELEMENTWISE = {
    "gate": ops.gate, "pdiv": ops.pdiv, "sign": ops.sign, "abs": ops.abs_, "square": ops.square,
    "exp": ops.exp_, "log": ops.log_,
}
_AGG_FNS = {
    "agg_mean": ops.agg_mean, "agg_max": ops.agg_max, "agg_min": ops.agg_min, "agg_trend": ops.agg_trend,
    "agg_std": ops.agg_std, "agg_range": ops.agg_range, "agg_decay": ops.agg_decay,
}
_BIN_FNS = {"+": ops.add, "-": ops.sub, "*": ops.mul, "/": ops.pdiv}


def _scalar(node: Node, params: Mapping[str, float]) -> float:
    if isinstance(node, Num):
        return node.value
    if isinstance(node, Param):
        return float(params[node.name])
    if isinstance(node, Neg):
        return -_scalar(node.arg, params)
    raise ExprSyntaxError("aggregate windows/decay rates must be constants")


class Memo:
    """Single-slot cache per subtree: reuses a subtree's value while the params it depends on are unchanged.

    Bound to one frame. Memory stays at one array per node, so it is safe inside long optimizer runs.
    """

    def __init__(self, frame: Frame):
        self.frame = frame
        self._deps: dict[int, tuple[str, ...]] = {}
        self._slots: dict[int, tuple[tuple, np.ndarray]] = {}

    def deps(self, node: Node) -> tuple[str, ...]:
        key = id(node)
        out = self._deps.get(key)
        if out is None:
            out = tuple(sorted({nd.name for nd in _walk(node) if isinstance(nd, Param)}))
            self._deps[key] = out
        return out


def _eval(node: Node, frame: Frame, params: Mapping[str, float], memo: Memo | None = None):
    if isinstance(node, Num):
        return node.value
    if isinstance(node, Param):
        return float(params[node.name])
    if isinstance(node, Col):
        return frame.col(node.name)
    if memo is not None:
        sig = tuple(params[p] for p in memo.deps(node))
        hit = memo._slots.get(id(node))
        if hit is not None and hit[0] == sig:
            return hit[1]
    if isinstance(node, Neg):
        out = -np.asarray(_eval(node.arg, frame, params, memo), dtype=float)
    elif isinstance(node, Bin):
        out = _BIN_FNS[node.op](_eval(node.left, frame, params, memo), _eval(node.right, frame, params, memo))
    elif isinstance(node, Call):
        if node.fn in _AGG_FNS:
            out = _AGG_FNS[node.fn](frame.fam(node.args[0].name), _scalar(node.args[1], params))
        else:
            vals = [_eval(a, frame, params, memo) for a in node.args]
            if node.fn == "sgate":
                out = ops.sgate(*vals)
            elif node.fn == "dead":
                out = ops.dead(*vals)
            else:
                out = _ELEMENTWISE[node.fn](*vals)
    else:
        raise TypeError(node)
    if memo is not None:
        memo._slots[id(node)] = (sig, out)
    return out


def evaluate(expr: Expr, frame: Frame, params: Mapping[str, float], memo: Memo | None = None) -> np.ndarray:
    if memo is not None and memo.frame is not frame:
        raise ValueError("memo is bound to a different frame")
    out = np.asarray(_eval(expr.root, frame, params, memo), dtype=float)
    return np.broadcast_to(out, (frame.n,)).copy() if out.ndim == 0 else out
