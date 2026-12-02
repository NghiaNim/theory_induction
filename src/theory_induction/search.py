"""Genetic search over spine genomes (paper section 4.4, Appendix C.2).

Objective: maximize the rotating-CV R^2 against the target (the black box, or its residual on earlier theories)
over genomes the bindability gate keeps (p_bind >= 0.5); only kept candidates breed. Moves: mutation (swap a
fill, shift a column's lag, move the fills onto another spine, toggle a unary decoration), same-spine crossover
(each slot inherited from either parent), and random immigrants. Returns the Pareto frontier of R^2 vs p_bind.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from .expr import ExprSyntaxError
from .fit import cv_r2, fit_inner
from .frame import Frame
from .gate import BindabilityGate
from .spines import (MAX_UNARY, SPINES, UNARY_OPS, AggFill, Genome, genome_to_expr, random_fill,
                     random_genome)
from .vocab import Vocabulary

LAG_RE = re.compile(r"^(.*_b)(\d+)(qtr|yr|mo)$")
KEEP = 0.5


@dataclass(frozen=True)
class GAConfig:
    pop_size: int = 120
    n_generations: int = 40
    elite: int = 30
    n_immigrants: int = 10
    p_crossover: float = 0.3
    max_unary: int = MAX_UNARY
    row_subsample: int = 20000
    n_jobs: int = 1
    seed: int = 0
    # Our addition (not in the paper's GA): each generation, try single-slot fill swaps on the top
    # `local_search_top` new elites (at most `local_search_max` alternatives per slot). Compensates for running
    # ~50 generations instead of the paper's ~500.
    local_search_top: int = 1
    local_search_max: int = 60


@dataclass(frozen=True)
class Candidate:
    genome: Genome
    expr: str
    r2_cv: float
    p_bind: float
    params: dict = field(compare=False)
    nodes: int = 0


@dataclass
class SearchResult:
    frontier: list[Candidate]
    best: Candidate
    history: list[float]
    n_evaluated: int = 0


# ------------------------------------------------------------- variation


def mutate(g: Genome, rng: np.random.Generator, vocab: Vocabulary, columns: Sequence[str],
           families: Sequence[str], max_unary: int = MAX_UNARY, move: str | None = None) -> Genome:
    slots = SPINES[g.spine].slots
    move = move or rng.choice(["swap", "lag", "spine", "unary"], p=[0.45, 0.2, 0.2, 0.15])
    fills, unary = list(g.fills), list(g.unary)
    if move == "swap":
        i = int(rng.integers(len(slots)))
        if slots[i] == "A" and rng.random() < 0.5:
            f = fills[i]
            fills[i] = (AggFill(str(rng.choice(["mean", "max", "min", "trend", "std", "range", "decay"])), f.family)
                        if rng.random() < 0.5 else AggFill(f.op, str(rng.choice(families))))
        else:
            fills[i] = random_fill(rng, slots[i], columns, families)
    elif move == "lag":
        v_idx = [i for i, s in enumerate(slots) if s == "v"]
        if v_idx:
            i = int(rng.choice(v_idx))
            m = LAG_RE.match(fills[i])
            if m:
                cand = f"{m.group(1)}{int(m.group(2)) + int(rng.choice([-1, 1]))}{m.group(3)}"
                if cand in columns:
                    fills[i] = cand
    elif move == "spine":
        # Move the set of fills onto any other spine, carrying as many as its slots can hold.
        # (Restricting to spines that host every fill made spines only grow and stalled the search.)
        new = str(rng.choice([s for s in SPINES if s != g.spine]))
        pools = {"v": [f for f, s in zip(g.fills, slots) if s == "v"],
                 "A": [f for f, s in zip(g.fills, slots) if s == "A"]}
        new_slots = SPINES[new].slots
        fills = [pools[s].pop(0) if pools[s] else random_fill(rng, s, columns, families) for s in new_slots]
        unary = [(i, op) for i, op in unary if i < len(new_slots)]
        return Genome(new, tuple(fills), tuple(unary))
    else:
        if unary and (len(unary) >= max_unary or rng.random() < 0.5):
            unary.pop(int(rng.integers(len(unary))))
        else:
            unary.append((int(rng.integers(len(slots))), str(rng.choice(UNARY_OPS))))
    return Genome(g.spine, tuple(fills), tuple(unary))


def crossover(a: Genome, b: Genome, rng: np.random.Generator) -> Genome:
    if a.spine != b.spine:
        raise ValueError("crossover needs parents on the same spine")
    fills = tuple(fa if rng.random() < 0.5 else fb for fa, fb in zip(a.fills, b.fills))
    return Genome(a.spine, fills, a.unary if rng.random() < 0.5 else b.unary)


# ---------------------------------------------------------------- search


def neighbors(g: Genome, columns: Sequence[str], families: Sequence[str], max_per_slot: int | None = None,
              rng: np.random.Generator | None = None) -> list[Genome]:
    """Genomes one slot away: other columns in a v-slot; other families or ops in an A-slot.

    With `max_per_slot`, each slot's alternatives are a random sample of that size (needs `rng`).
    """
    out = []
    for i, (slot, fill) in enumerate(zip(SPINES[g.spine].slots, g.fills)):
        if slot == "v":
            alts = [c for c in columns if c != fill]
        else:
            alts = [AggFill(fill.op, f) for f in families if f != fill.family]
            alts += [AggFill(op, fill.family) for op in ("mean", "max", "min", "trend", "std", "range", "decay")
                     if op != fill.op]
        if max_per_slot is not None and len(alts) > max_per_slot:
            alts = [alts[j] for j in sorted(rng.choice(len(alts), max_per_slot, replace=False))]
        for alt in alts:
            fills = list(g.fills)
            fills[i] = alt
            out.append(Genome(g.spine, tuple(fills), g.unary))
    return out


def pareto(cands: Sequence[Candidate]) -> list[Candidate]:
    """Candidates no other beats on both R^2 and p_bind (one sort and one sweep; ties on both are all kept)."""
    out, best_p, last = [], -np.inf, None
    for c in sorted(cands, key=lambda c: (-c.r2_cv, -c.p_bind)):
        if c.p_bind > best_p or (last is not None and (c.r2_cv, c.p_bind) == last):
            out.append(c)
            best_p, last = max(best_p, c.p_bind), (c.r2_cv, c.p_bind)
    return out


def run_search(frame: Frame, target: np.ndarray, folds: np.ndarray, vocab: Vocabulary, gate: BindabilityGate,
               config: GAConfig = GAConfig(), columns: Sequence[str] | None = None,
               families: Sequence[str] | None = None, controls: np.ndarray | None = None) -> SearchResult:
    """Search for the genome with the best CV R^2 against `target`.

    With `controls` (n x q prediction columns of theories already found), every candidate is scored on the joint
    model and `Candidate.r2_cv` is its marginal CV R^2 over the controls (paper section 4.7).
    """
    if config.n_jobs != 1:
        raise NotImplementedError("parallel evaluation is not implemented yet")
    rng = np.random.default_rng(config.seed)
    columns = list(columns) if columns is not None else list(vocab.columns)
    families = list(families) if families is not None else list(vocab.families)

    rows = np.flatnonzero(np.isin(folds, [1, 2, 3, 4]) & np.isfinite(target))
    if len(rows) > config.row_subsample:
        rows = np.sort(rng.choice(rows, config.row_subsample, replace=False))
    sub, ys, fs = frame.take(rows), np.asarray(target, float)[rows], np.asarray(folds)[rows]
    all_rows = np.arange(len(rows))
    C = None if controls is None else np.asarray(controls, float).reshape(len(target), -1)[rows]
    base = cv_r2([], sub, ys, fs, {}, controls=C) if C is not None else 0.0

    cache: dict[str, Candidate] = {}

    def evaluate(g: Genome) -> Candidate:
        p = gate.p_bind(g, vocab)
        try:
            e = genome_to_expr(g, vocab)
        except (ExprSyntaxError, ValueError):
            return Candidate(g, "", -np.inf, 0.0, {})
        key = e.render()
        if key in cache:
            return cache[key]
        if p < KEEP:
            cand = Candidate(g, key, -np.inf, p, {}, e.nodes)
        else:
            fit = fit_inner([e], sub, ys, all_rows, mode="search", seed=config.seed, controls=C)
            score = cv_r2([e], sub, ys, fs, fit.params, controls=C) - base
            cand = Candidate(g, key, score if np.isfinite(score) else -np.inf, p, fit.params, e.nodes)
        cache[key] = cand
        return cand

    def feasible(make) -> Candidate:
        for _ in range(20):
            c = evaluate(make())
            if c.p_bind >= KEEP:
                return c
        return c

    pop = [feasible(lambda: random_genome(rng, vocab, columns=columns, families=families))
           for _ in range(config.pop_size)]
    history: list[float] = []
    best = max(pop, key=lambda c: c.r2_cv)
    polished: set[str] = set()
    for _ in range(config.n_generations):
        kept = sorted({c.expr: c for c in pop if c.p_bind >= KEEP}.values(), key=lambda c: -c.r2_cv)
        for top in [c for c in kept if c.expr not in polished][: config.local_search_top]:
            polished.add(top.expr)
            kept.extend(evaluate(nb) for nb in neighbors(top.genome, columns, families,
                                                          config.local_search_max, rng))
        kept = sorted({c.expr: c for c in kept if c.p_bind >= KEEP}.values(), key=lambda c: -c.r2_cv)
        elites = kept[: config.elite] or pop[: config.elite]
        children: list[Candidate] = []
        while len(children) < config.pop_size - len(elites) - config.n_immigrants:
            a = elites[int(rng.integers(len(elites)))]
            mates = [c for c in elites if c.genome.spine == a.genome.spine and c is not a]
            if mates and rng.random() < config.p_crossover:
                b = mates[int(rng.integers(len(mates)))]
                children.append(feasible(lambda: crossover(a.genome, b.genome, rng)))
            else:
                children.append(feasible(lambda: mutate(a.genome, rng, vocab, columns, families,
                                                         config.max_unary)))
        immigrants = [feasible(lambda: random_genome(rng, vocab, columns=columns, families=families))
                      for _ in range(config.n_immigrants)]
        pop = elites + children + immigrants
        gen_best = max(pop, key=lambda c: c.r2_cv)
        if gen_best.r2_cv > best.r2_cv:
            best = gen_best
        history.append(best.r2_cv)

    kept_all = [c for c in cache.values() if c.p_bind >= KEEP and np.isfinite(c.r2_cv)]
    return SearchResult(pareto(kept_all), best, history, n_evaluated=len(cache))


def run_search_restarts(frame: Frame, target: np.ndarray, folds: np.ndarray, vocab: Vocabulary,
                        gate: BindabilityGate, config: GAConfig, seeds: Sequence[int],
                        **kwargs) -> SearchResult:
    """Rerun the search under several seeds and combine (paper fn 26): best overall, Pareto of the union."""
    runs = [run_search(frame, target, folds, vocab, gate, replace(config, seed=s), **kwargs) for s in seeds]
    best = max((r.best for r in runs), key=lambda c: c.r2_cv)
    history = [max(h) for h in zip(*(r.history for r in runs))]
    frontier = pareto({c.expr: c for r in runs for c in r.frontier}.values())
    return SearchResult(frontier, best, history, n_evaluated=sum(r.n_evaluated for r in runs))
