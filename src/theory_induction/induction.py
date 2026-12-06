"""Induction rounds on real data (paper sections 4.5-4.7, Appendix C.4, fn 26; stage 6 of
docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md).

Round r searches for formulas that imitate the black box under the bindability gate, ranked by marginal R^2 over
the theories found in rounds 1..r-1, which enter as fixed controls (4.7); restarts under several seeds are combined
(fn 26). The LLM then projects the Pareto frontier (C.4): each candidate, rendered with its fitted constants, goes
through the proposer -> binder check with its coefficient against the target, controls partialled out, and every
bound function that parses comes back with its constants refit. A selection rule stands in for the researcher's
choice (one theory per round). Each round is checkpointed, so a run that times out resumes where it stopped.
"""
from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .binding import Completer, Prompts, check_bindable
from .expr import Bin, Call, Expr, Neg, Node, Num, Param, parse, render
from .fit import SEARCH_FOLDS, _controls, _ols, cv_r2, design, fit_inner
from .frame import Frame
from .gate import BindabilityGate
from .search import Candidate, GAConfig, Progress, SearchResult, run_search_restarts
from .spines import AggFill, Genome
from .vocab import Vocabulary


@dataclass(frozen=True)
class InductionConfig:
    rounds: int = 10
    restarts: int = 3
    # The adopted 500 x 3 search budget per round; each restart's 200 best kept candidates are rescored on every
    # fold 1-4 row before the frontier (docs/replication/decisions.md).
    ga: GAConfig = field(default_factory=lambda: GAConfig(pop_size=60, n_generations=500, elite=20,
                                                          n_immigrants=8, row_subsample=8000, n_jobs=8,
                                                          rescore_top=200))
    select_tol: float = 0.001
    min_gain: float = 0.001
    frontier_max: int = 20
    seed: int = 0


@dataclass(frozen=True)
class ProjectedPair:
    """A bound function from the projection of one frontier candidate, constants refit."""
    description: str
    theory_id: str
    expr_text: str
    params: dict[str, float]
    r2_marginal: float
    nodes: int
    source_expr: str
    match: bool = False  # in the source candidate's class (C.3)


@dataclass(frozen=True)
class Theory:
    """The selected pair of a round."""
    name: str
    round: int
    description: str
    theory_id: str
    expr: str
    params: dict[str, float]
    r2_marginal: float
    nodes: int
    source_expr: str


# ------------------------------------------------------------- fits


def _search_rows(target: np.ndarray, folds: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.isin(folds, SEARCH_FOLDS) & np.isfinite(target))


def residual_coefficient(expr: Expr, params: dict[str, float], frame: Frame, target: np.ndarray,
                         folds: np.ndarray, controls: np.ndarray | None) -> float:
    """Coefficient on f in the OLS of the target on [1, f, controls], fold 1-4 rows with a finite target."""
    rows = _search_rows(target, folds)
    X = np.hstack([design([expr], frame.take(rows), params), _controls(controls, rows)])
    _, coefs = _ols(X, np.asarray(target, dtype=float)[rows])
    return float(coefs[0])


def marginal_r2(exprs: Sequence[Expr], frame: Frame, target: np.ndarray, folds: np.ndarray,
                controls: np.ndarray | None, init: dict[str, float] | None = None) -> tuple[dict[str, float], float]:
    """Inner constants fit on folds 1-4 with the controls (final mode), then the rotating-CV R^2 of the joint model
    minus that of the controls alone: the search's objective, refit on every fold 1-4 row."""
    fit = fit_inner(exprs, frame, target, np.flatnonzero(np.isin(folds, SEARCH_FOLDS)), mode="final", init=init,
                    controls=controls)
    full = cv_r2(exprs, frame, target, folds, fit.params, controls=controls, X=fit.extras["X"])
    base = cv_r2([], frame, target, folds, {}, controls=controls) if controls is not None else 0.0
    return fit.params, float(full - base)


def render_with_constants(expr: Expr, params: dict[str, float]) -> str:
    """The expression with its fitted constants (4 significant digits) in place of its wildcards."""
    def sub(node: Node) -> Node:
        if isinstance(node, Param) and node.name in params:
            return Num(float(f"{params[node.name]:.4g}"))
        if isinstance(node, Neg):
            return Neg(sub(node.arg))
        if isinstance(node, Bin):
            return Bin(node.op, sub(node.left), sub(node.right))
        if isinstance(node, Call):
            return Call(node.fn, tuple(sub(a) for a in node.args))
        return node

    return render(sub(expr.root))


# ------------------------------------------------------------- projection and selection


def project(frontier: Sequence[Candidate], client: Completer, prompts: Prompts, frame: Frame, target: np.ndarray,
            folds: np.ndarray, vocab: Vocabulary, controls: np.ndarray | None, max_n: int) -> list[ProjectedPair]:
    """Proposer -> binder on the best `max_n` frontier candidates (C.4); every bound function that parses comes back
    with its constants refit by `marginal_r2` (each distinct function fit once)."""
    pairs, refits = [], {}
    for c in sorted(frontier, key=lambda c: -c.r2_cv)[:max_n]:
        f = parse(c.expr, vocab)
        coef = residual_coefficient(f, c.params, frame, target, folds, controls)
        res = check_bindable(client, prompts, f, render_with_constants(f, c.params), coef, vocab)
        for bp in res.pairs:
            if bp.expr is None:
                continue
            text = bp.expr.render()
            if text not in refits:
                refits[text] = marginal_r2([bp.expr], frame, target, folds, controls)
            params, r2m = refits[text]
            if np.isfinite(r2m):
                pairs.append(ProjectedPair(bp.description, bp.theory_id, text, params, r2m, bp.expr.nodes, c.expr,
                                           bp.match))
    return pairs


def select(pairs: Sequence[ProjectedPair], tol: float) -> ProjectedPair | None:
    """The highest marginal R^2; among pairs within `tol` of it, the fewest nodes; the first on ties."""
    if not pairs:
        return None
    best = max(p.r2_marginal for p in pairs)
    return min((p for p in pairs if p.r2_marginal >= best - tol), key=lambda p: p.nodes)


# ------------------------------------------------------------- rounds


def run_induction(cfg: InductionConfig, frame: Frame, target: np.ndarray, folds: np.ndarray, vocab: Vocabulary,
                  gate: BindabilityGate, client: Completer, prompts: Prompts, out_dir: str | Path,
                  columns: Sequence[str] | None = None, families: Sequence[str] | None = None,
                  progress: Progress | None = None) -> list[Theory]:
    """Rounds of search, projection and selection, each maximizing marginal R^2 over the theories already found.

    Stops when a round selects nothing or its selection gains less than `cfg.min_gain`. Writes
    `out_dir/round_<r>.json` (frontier, projected pairs, selection) and `out_dir/theories.json` (the format
    `scripts/figure11.py --theories` reads) after each round, and `search_<r>.json` as soon as a search ends.
    Existing round and search files are loaded instead of rerun.
    `progress` gets the searches' progress reports (`search.run_search_restarts`) with the `"round"` added.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    found: list[Theory] = []
    for r in range(1, cfg.rounds + 1):
        path = out / f"round_{r}.json"
        if path.exists():
            record = json.loads(path.read_text())
        else:
            tagged = None if progress is None else lambda p, r=r: progress({**p, "round": r})
            record = _round(r, cfg, frame, target, folds, vocab, gate, client, prompts, out, found, columns,
                            families, tagged)
            _write_json(path, record)
        sel = record["selection"]
        if sel is None or sel["r2_marginal"] < cfg.min_gain:
            break
        found.append(_theory(r, sel))
        _write_json(out / "theories.json", [
            {"name": t.name, "exprs": [t.expr], "init": t.params, "description": t.description, "round": t.round,
             "r2_marginal": t.r2_marginal} for t in found])
    return found


def _round(r: int, cfg: InductionConfig, frame: Frame, target: np.ndarray, folds: np.ndarray, vocab: Vocabulary,
           gate: BindabilityGate, client: Completer, prompts: Prompts, out: Path, found: list[Theory],
           columns: Sequence[str] | None, families: Sequence[str] | None, progress: Progress | None = None) -> dict:
    # Earlier theories enter as fixed controls: their expressions at their constants, on all rows (4.7).
    controls = (np.column_stack([design([parse(t.expr, vocab)], frame, t.params)[:, 0] for t in found])
                if found else None)
    search_path = out / f"search_{r}.json"
    if search_path.exists():
        search = json.loads(search_path.read_text())
    else:
        seeds = [cfg.seed + 100 * r + k for k in range(cfg.restarts)]
        res = run_search_restarts(frame, target, folds, vocab, gate, cfg.ga, seeds, progress=progress,
                                  columns=columns, families=families, controls=controls)
        search = _search_json(res, seeds)
        _write_json(search_path, search)
    frontier = [_candidate(c) for c in search["frontier"]]
    spent = _spend(client)
    pairs = project(frontier, client, prompts, frame, target, folds, vocab, controls, cfg.frontier_max)
    sel = select(pairs, cfg.select_tol)
    llm = {k: v - spent[k] for k, v in _spend(client).items()} if spent else None
    return {"round": r, **search, "pairs": [asdict(p) for p in pairs], "selection": sel and asdict(sel),
            "llm": llm}


def _theory(r: int, sel: dict) -> Theory:
    return Theory(name=f"R{r} {sel['theory_id'].replace('_', ' ')}", round=r, description=sel["description"],
                  theory_id=sel["theory_id"], expr=sel["expr_text"], params=sel["params"],
                  r2_marginal=sel["r2_marginal"], nodes=sel["nodes"], source_expr=sel["source_expr"])


def _spend(client) -> dict[str, float] | None:
    """The LLM client's counters (None for a client without them)."""
    if not hasattr(client, "spent_usd"):
        return None
    return {"spent_usd": client.spent_usd, "calls": client.calls, "cache_hits": client.cache_hits}


def _search_json(res: SearchResult, seeds: list[int]) -> dict:
    return {"seeds": seeds, "n_evaluated": res.n_evaluated, "history": res.history,
            "best": _candidate_json(res.best), "frontier": [_candidate_json(c) for c in res.frontier]}


def _candidate_json(c: Candidate) -> dict:
    g = c.genome
    fills = [[f.op, f.family] if isinstance(f, AggFill) else f for f in g.fills]
    return {"expr": c.expr, "r2_cv": c.r2_cv, "p_bind": c.p_bind, "params": c.params, "nodes": c.nodes,
            "genome": {"spine": g.spine, "fills": fills, "unary": [list(u) for u in g.unary]}}


def _candidate(d: dict) -> Candidate:
    g = d["genome"]
    fills = tuple(AggFill(*f) if isinstance(f, list) else f for f in g["fills"])
    genome = Genome(g["spine"], fills, tuple((i, op) for i, op in g["unary"]))
    return Candidate(genome, d["expr"], d["r2_cv"], d["p_bind"], d["params"], d["nodes"])


def _write_json(path: Path, obj) -> None:
    """Atomic: a run killed mid-write never leaves a checkpoint that would be loaded on resume."""
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=lambda o: o.item()))  # numpy scalars -> Python numbers
    os.replace(tmp, path)
