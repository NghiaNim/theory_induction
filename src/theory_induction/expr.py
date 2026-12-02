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
# Aggregates -> (implementation, keyword of their constant): decay rates are c-wildcards, windows k-wildcards.
AGG_TABLE = {
    "agg_mean": (ops.agg_mean, "k"), "agg_max": (ops.agg_max, "k"), "agg_min": (ops.agg_min, "k"),
    "agg_trend": (ops.agg_trend, "k"), "agg_std": (ops.agg_std, "k"), "agg_range": (ops.agg_range, "k"),
    "agg_decay": (ops.agg_decay, "c"),
}
AGGS = set(AGG_TABLE)
WINDOW_AGGS = {fn for fn, (_, key) in AGG_TABLE.items() if key == "k"}
# Elementwise functions -> (implementation, arity).
FUNC_TABLE = {
    "gate": (ops.gate, 2), "sgate": (ops.sgate, 3), "dead": (ops.dead, 2), "pdiv": (ops.pdiv, 2),
    "sign": (ops.sign, 1), "abs": (ops.abs_, 1), "square": (ops.square, 1), "exp": (ops.exp_, 1),
    "log": (ops.log_, 1),
}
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


def _is_constant(node: Node) -> bool:
    return isinstance(node, (Num, Param)) or (isinstance(node, Neg) and _is_constant(node.arg))


def _to_node(n: ast.AST, vocab: Vocabulary, interned: dict) -> Node:
    """Build the node for `n`; equal subtrees come back as one shared object (so the Memo computes them once)."""
    node = _build(n, vocab, interned)
    return interned.setdefault(node, node)


def _build(n: ast.AST, vocab: Vocabulary, interned: dict) -> Node:
    def sub(x: ast.AST) -> Node:
        return _to_node(x, vocab, interned)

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
        arg = sub(n.operand)
        return Neg(arg) if isinstance(n.op, ast.USub) else arg
    if isinstance(n, ast.BinOp) and type(n.op) in BINOPS:
        return Bin(BINOPS[type(n.op)], sub(n.left), sub(n.right))
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
        fn = n.func.id
        args = [sub(a) for a in n.args]
        kwargs = {kw.arg: sub(kw.value) for kw in n.keywords}
        if fn in AGG_TABLE:
            key = AGG_TABLE[fn][1]
            if set(kwargs) - {key} or len(args) + len(kwargs) != 2:
                raise ExprSyntaxError(f"{fn} takes (FAMILY, {key}=...)")
            par = kwargs.get(key, args[1] if len(args) > 1 else None)
            if not isinstance(args[0], Fam):
                raise ExprSyntaxError(f"{fn} needs a family as its first argument")
            if not _is_constant(par):
                raise ExprSyntaxError(f"{fn}'s {key}= must be a constant or wildcard")
            return Call(fn, (args[0], par))
        if fn in FUNC_TABLE:
            arity = FUNC_TABLE[fn][1]
            if kwargs or len(args) != arity:
                raise ExprSyntaxError(f"{fn} takes {arity} positional arguments")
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
    if isinstance(root, Fam):
        raise ExprSyntaxError("a bare family is not an expression")
    walked = list(_walk(root))
    params = list(dict.fromkeys(nd.name for nd in walked if isinstance(nd, Param)))
    cols = {nd.name for nd in walked if isinstance(nd, Col)}
    fams = {nd.name for nd in walked if isinstance(nd, Fam)}
    nodes = sum(not isinstance(nd, (Num, Param)) for nd in walked)  # variables + operations
    return Expr(root, params, cols, fams, nodes)


def parse(src: str, vocab: Vocabulary) -> Expr:
    try:
        tree = ast.parse(src.strip(), mode="eval")
    except SyntaxError as e:
        raise ExprSyntaxError(str(e)) from e
    except (RecursionError, MemoryError) as e:  # pathological nesting (e.g. malformed LLM output)
        raise ExprSyntaxError("expression nested too deeply") from e
    try:
        return make_expr(_to_node(tree.body, vocab, {}))
    except RecursionError as e:
        raise ExprSyntaxError("expression nested too deeply") from e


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
        if node.fn in AGG_TABLE:
            return f"{node.fn}({render(node.args[0])}, {AGG_TABLE[node.fn][1]}={render(node.args[1])})"
        return f"{node.fn}({', '.join(render(a) for a in node.args)})"
    raise TypeError(node)


# ----------------------------------------------------------------- evaluate

_BIN_FNS = {"+": ops.add, "-": ops.sub, "*": ops.mul, "/": ops.pdiv}


def _scalar(node: Node, params: Mapping[str, float]) -> float:
    if isinstance(node, Num):
        return node.value
    if isinstance(node, Param):
        return float(params[node.name])
    if isinstance(node, Neg):
        return -_scalar(node.arg, params)
    raise TypeError(node)  # the parser only admits constants here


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

    def get(self, node: Node, params: Mapping[str, float]):
        sig = tuple(params[p] for p in self.deps(node))
        hit = self._slots.get(id(node))
        return (hit[1] if hit is not None and hit[0] == sig else None), sig

    def put(self, node: Node, sig: tuple, value) -> None:
        self._slots[id(node)] = (sig, value)


def _eval(node: Node, frame: Frame, params: Mapping[str, float], memo: Memo | None = None):
    if isinstance(node, Num):
        return node.value
    if isinstance(node, Param):
        return float(params[node.name])
    if isinstance(node, Col):
        return frame.col(node.name)
    if memo is not None:
        hit, sig = memo.get(node, params)
        if hit is not None:
            return hit
    if isinstance(node, Neg):
        out = -np.asarray(_eval(node.arg, frame, params, memo), dtype=float)
    elif isinstance(node, Bin):
        out = _BIN_FNS[node.op](_eval(node.left, frame, params, memo), _eval(node.right, frame, params, memo))
    elif isinstance(node, Call):
        if node.fn == "agg_decay":
            out = ops.agg_decay_parts(*frame.decay_parts(node.args[0].name), _scalar(node.args[1], params))
        elif node.fn in AGG_TABLE:
            out = AGG_TABLE[node.fn][0](frame.fam(node.args[0].name), _scalar(node.args[1], params))
        else:
            out = FUNC_TABLE[node.fn][0](*(_eval(a, frame, params, memo) for a in node.args))
    else:
        raise TypeError(node)
    if memo is not None:
        memo.put(node, sig, out)
    return out


def evaluate_node(node: Node, frame: Frame, params: Mapping[str, float], memo: Memo | None = None) -> np.ndarray:
    """Evaluate any subtree to an array of length frame.n."""
    if memo is not None and memo.frame is not frame:
        raise ValueError("memo is bound to a different frame")
    out = np.asarray(_eval(node, frame, params, memo), dtype=float)
    return np.broadcast_to(out, (frame.n,)).copy() if out.ndim == 0 else out


def evaluate(expr: Expr, frame: Frame, params: Mapping[str, float], memo: Memo | None = None) -> np.ndarray:
    return evaluate_node(expr.root, frame, params, memo)
