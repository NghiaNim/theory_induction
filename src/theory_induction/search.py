"""Genetic search over spine genomes (paper section 4.4, Appendix C.2).

Objective: maximize the rotating-CV R^2 against the target (the black box; in later rounds, the marginal R^2 over
the theories already found, which enter as fixed controls) over genomes the bindability gate keeps (p_bind >= 0.5); only kept candidates breed. Moves: mutation (swap a
fill, shift a column's lag, move the fills onto another spine, toggle a unary decoration), same-spine crossover
(each slot inherited from either parent), and random immigrants. Returns the Pareto frontier of R^2 vs p_bind.

Parallel evaluation (`GAConfig.n_jobs > 1`) changes speed, never results. Only the fits run in worker processes,
one batch at a time: the initial population, each generation's local-search neighbours, its children plus
immigrants, and (`GAConfig.rescore_top`) the final full-row refits. Everything else stays in this process in the
serial order: every RNG draw, the gate, the feasibility retries (they depend on p_bind, never on a fit) and the
cache, whose keys keep their serial insertion order.

Progress (`GAConfig.progress_every`, a `progress` callback) is reported from this process and reads the search's
state without changing it.
"""
from __future__ import annotations

import multiprocessing
import re
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .expr import Expr, ExprSyntaxError
from .fit import SEARCH_FOLDS, _controls, cv_r2, fit_inner
from .frame import Frame
from .gate import BindabilityGate
from .spines import (AGG_OPS, MAX_UNARY, SPINES, UNARY_OPS, AggFill, Genome, genome_to_expr, random_fill,
                     random_genome)
from .vocab import Vocabulary

LAG_RE = re.compile(r"^(.*_b)(\d+)(qtr|yr|mo)$")
KEEP = 0.5

# Called with {"generation", "best_r2", "best_expr", "best_p_bind", "n_evaluated"} (plus "seed" from
# run_search_restarts, "round" from induction.run_induction).
Progress = Callable[[dict], None]


@dataclass(frozen=True)
class GAConfig:
    pop_size: int = 120
    n_generations: int = 40
    elite: int = 30
    n_immigrants: int = 10
    p_crossover: float = 0.3
    max_unary: int = MAX_UNARY
    row_subsample: int = 20000
    # Worker processes for candidate fits; 1 fits in this process. Results do not depend on it.
    n_jobs: int = 1
    seed: int = 0
    # Our addition (not in the paper's GA): each generation, try single-slot fill swaps on the top
    # `local_search_top` new elites (at most `local_search_max` alternatives per slot). Compensates for running
    # ~50 generations instead of the paper's ~500.
    local_search_top: int = 1
    local_search_max: int = 60
    # Generations between progress reports to `run_search(progress=...)`; 0 = none. Results do not depend on it.
    progress_every: int = 25
    # Our addition: after the evolution, refit the best `rescore_top` kept candidates (by subsample score) on every
    # search row and build the frontier from those scores; 0 = off (frontier on subsample scores). Subsample scores
    # overstate a large search's winners, and restarts draw different subsamples (docs/replication/decisions.md).
    rescore_top: int = 0

    def __post_init__(self):
        if self.n_jobs < 1:
            raise ValueError(f"n_jobs must be at least 1, got {self.n_jobs}")
        if self.progress_every < 0:
            raise ValueError(f"progress_every must be 0 (off) or more, got {self.progress_every}")
        if self.rescore_top < 0:
            raise ValueError(f"rescore_top must be 0 (off) or more, got {self.rescore_top}")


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
            fills[i] = (AggFill(str(rng.choice(AGG_OPS)), f.family)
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
            alts += [AggFill(op, fill.family) for op in AGG_OPS if op != fill.op]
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


# ------------------------------------------------------------- fitting (in this process or in workers)


@dataclass(frozen=True, eq=False)
class _FitData:
    """Everything a candidate's fit depends on besides its formula: the search's row subsample, its folds, the
    controls on those rows, the controls-only CV R^2, and the seed."""
    frame: Frame
    y: np.ndarray
    folds: np.ndarray
    controls: np.ndarray | None
    base: float
    seed: int

    def fit(self, e: Expr) -> tuple[dict[str, float], float]:
        """Inner constants on the subsample, then the (marginal) rotating-CV R^2: the expensive part of a candidate."""
        fit = fit_inner([e], self.frame, self.y, np.arange(len(self.y)), mode="search", seed=self.seed,
                        controls=self.controls)
        score = cv_r2([e], self.frame, self.y, self.folds, fit.params, controls=self.controls,
                      X=fit.extras["X"]) - self.base
        return fit.params, score if np.isfinite(score) else -np.inf

    def compact(self, vocab: Vocabulary, columns: Sequence[str], families: Sequence[str]) -> dict:
        """What workers need, shipped once per worker: the subsample's values of the columns a genome can use."""
        return dict(compact_frame(self.frame, vocab, columns, families), y=self.y, folds=self.folds,
                    controls=self.controls, base=self.base, seed=self.seed)

    @classmethod
    def from_compact(cls, d: dict) -> "_FitData":
        return cls(frame_from_compact(d), d["y"], d["folds"], d["controls"], d["base"], d["seed"])

    @classmethod
    def on_rows(cls, frame: Frame, target: np.ndarray, folds: np.ndarray, controls: np.ndarray | None,
                rows: np.ndarray, seed: int) -> "_FitData":
        """The fit data of `rows` (positions in `frame`); computes the controls-only CV R^2 on them."""
        sub, ys, fs = frame.take(rows), np.asarray(target, float)[rows], np.asarray(folds)[rows]
        C = None if controls is None else _controls(controls, rows)
        base = cv_r2([], sub, ys, fs, {}, controls=C) if C is not None else 0.0
        return cls(sub, ys, fs, C, base, seed)


def compact_frame(frame: Frame, vocab: Vocabulary, columns: Sequence[str], families: Sequence[str]) -> dict:
    """The part of `frame` a worker needs, as plain arrays: the values of `columns` and of `families`' members
    (filled as `frame` fills them) and the vocabulary entries they need. `frame_from_compact` rebuilds it."""
    fams = {f: vocab.families[f] for f in families if f in vocab.families}
    wanted = {c for c in columns if c in vocab.columns}.union(*(f.members for f in fams.values()))
    names = [c for c in vocab.columns if c in wanted] + sorted(wanted - set(vocab.columns))
    return dict(values={c: frame.col(c) for c in names},
                vocab=Vocabulary({c: vocab.columns[c] for c in names if c in vocab.columns}, fams),
                fill_missing=frame.fill_missing)


def frame_from_compact(d: dict) -> Frame:
    # The values are already row-selected and filled, so the worker's Frame reads them back unchanged.
    return Frame(pd.DataFrame(d["values"]), d["vocab"], fill_missing=d["fill_missing"])


@contextmanager
def worker_pool(n_jobs: int, initializer, initargs: tuple) -> Iterator[ProcessPoolExecutor]:
    """`n_jobs` spawned worker processes, each set up once by `initializer(*initargs)`; shut down on exit."""
    # spawn everywhere: Linux jobs start workers the way the macOS tests do, and no threaded process is forked.
    pool = ProcessPoolExecutor(n_jobs, mp_context=multiprocessing.get_context("spawn"), initializer=initializer,
                               initargs=initargs)
    try:
        yield pool
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


_WORKER_DATA: _FitData | None = None  # set in each worker process by _init_worker


def _init_worker(compact: dict) -> None:
    global _WORKER_DATA
    threadpool_limits(1)  # one BLAS thread per worker: n_jobs workers use n_jobs cores (and match this process)
    _WORKER_DATA = _FitData.from_compact(compact)


def _fit_in_worker(e: Expr) -> tuple[dict[str, float], float]:
    return _WORKER_DATA.fit(e)


@contextmanager
def _fit_pool(n_jobs: int, data: _FitData, vocab: Vocabulary, columns: Sequence[str],
              families: Sequence[str]) -> Iterator[ProcessPoolExecutor | None]:
    """Worker processes for one search's fits (None when n_jobs == 1: fit in this process); shut down on exit."""
    if n_jobs == 1:
        yield None
        return
    with worker_pool(n_jobs, _init_worker, (data.compact(vocab, columns, families),)) as pool:
        yield pool


@dataclass(eq=False)
class _Pending:
    """A kept candidate whose fit waits for the rest of its batch; becomes `cand` when the batch is fitted."""
    genome: Genome
    key: str
    p_bind: float
    tree: Expr
    cand: Candidate | None = None


# ---------------------------------------------------------------- the GA


def run_search(frame: Frame, target: np.ndarray, folds: np.ndarray, vocab: Vocabulary, gate: BindabilityGate,
               config: GAConfig = GAConfig(), columns: Sequence[str] | None = None,
               families: Sequence[str] | None = None, controls: np.ndarray | None = None,
               progress: Progress | None = None) -> SearchResult:
    """Search for the genome with the best CV R^2 against `target`.

    With `controls` (n x q prediction columns of theories already found), every candidate is scored on the joint
    model and `Candidate.r2_cv` is its marginal CV R^2 over the controls (paper section 4.7).
    With `config.n_jobs > 1`, candidate fits run in that many worker processes; the result is the same.
    With `progress`, every `config.progress_every` generations (counting from 1) it is called with the generation,
    the best candidate so far (`best_r2`, `best_expr`, `best_p_bind`) and `n_evaluated`, the distinct expressions
    evaluated so far.
    With `config.rescore_top > 0`, that many of the best kept candidates are refit and scored on every search row
    (not just the subsample), and the frontier and best come from those scores; `history` stays on the subsample.
    """
    rng = np.random.default_rng(config.seed)
    columns = list(columns) if columns is not None else list(vocab.columns)
    families = list(families) if families is not None else list(vocab.families)

    all_rows = np.flatnonzero(np.isin(folds, SEARCH_FOLDS) & np.isfinite(target))
    rows = all_rows
    if len(rows) > config.row_subsample:
        rows = np.sort(rng.choice(rows, config.row_subsample, replace=False))
    # Every fit runs with one BLAS thread, here and in workers, so the arithmetic does not depend on n_jobs or on
    # OMP_NUM_THREADS (multithreaded reductions round differently, which can reorder near-ties).
    with threadpool_limits(1):
        data = _FitData.on_rows(frame, target, folds, controls, rows, config.seed)
        with _fit_pool(config.n_jobs, data, vocab, columns, families) as pool:
            res, kept = _evolve(data, pool, rng, vocab, gate, config, columns, families, progress)
        if config.rescore_top == 0:
            return res
        full = _FitData.on_rows(frame, target, folds, controls, all_rows, config.seed)
        return _rescore(res, kept, full, vocab, config, columns, families)


def _rescore(res: SearchResult, kept: list[Candidate], full: _FitData, vocab: Vocabulary, config: GAConfig,
             columns: list[str], families: list[str]) -> SearchResult:
    """Refit the best `config.rescore_top` of `kept` (by subsample score) on `full`, every search row, and rebuild
    the frontier and best from those scores (same genomes, expressions and p_bind; history and n_evaluated kept)."""
    top = sorted(kept, key=lambda c: -c.r2_cv)[: config.rescore_top]  # stable: ties stay in the cache's order
    if not top:  # nothing kept, nothing to rescore
        return res
    trees = [genome_to_expr(c.genome, vocab) for c in top]
    with _fit_pool(config.n_jobs, full, vocab, columns, families) as pool:
        fits = [full.fit(e) for e in trees] if pool is None else list(pool.map(_fit_in_worker, trees))
    rescored = [replace(c, r2_cv=score, params=params) for c, (params, score) in zip(top, fits)]
    frontier = pareto([c for c in rescored if np.isfinite(c.r2_cv)])  # as without rescoring: finite scores only
    return SearchResult(frontier, max(rescored, key=lambda c: c.r2_cv), res.history, n_evaluated=res.n_evaluated)


def _evolve(data: _FitData, pool: ProcessPoolExecutor | None, rng: np.random.Generator, vocab: Vocabulary,
            gate: BindabilityGate, config: GAConfig, columns: list[str], families: list[str],
            progress: Progress | None = None) -> tuple[SearchResult, list[Candidate]]:
    """The GA on `data`'s rows. Returns its result and every kept candidate with a finite score, one per distinct
    expression (the frontier's input)."""
    cache: dict[str, Candidate | _Pending] = {}
    pending: list[_Pending] = []  # this batch's distinct new kept expressions, in first-seen order

    def evaluate(g: Genome) -> Candidate | _Pending:
        try:
            e = genome_to_expr(g, vocab)
        except (ExprSyntaxError, ValueError):
            return Candidate(g, "", -np.inf, 0.0, {})
        key = e.render()
        if key in cache:
            return cache[key]
        p = gate.p_bind(g, vocab)
        if p < KEEP:
            cand = Candidate(g, key, -np.inf, p, {}, e.nodes)
        elif pool is None:
            params, score = data.fit(e)
            cand = Candidate(g, key, score, p, params, e.nodes)
        else:  # fitted in resolve(); the key takes its place in the cache's order now, as it would serially
            cand = _Pending(g, key, p, e)
            pending.append(cand)
        cache[key] = cand
        return cand

    def resolve(handles: list) -> list[Candidate]:
        """Fit the batch's pending expressions in the workers (each once) and swap in the final candidates."""
        if pending:
            for h, (params, score) in zip(pending, pool.map(_fit_in_worker, [h.tree for h in pending])):
                h.cand = cache[h.key] = Candidate(h.genome, h.key, score, h.p_bind, params, h.tree.nodes)
            pending.clear()
        return [h.cand if isinstance(h, _Pending) else h for h in handles]

    def feasible(make) -> Candidate | _Pending:
        for _ in range(20):
            c = evaluate(make())
            if c.p_bind >= KEEP:
                return c
        return c

    def immigrant() -> Candidate | _Pending:
        return feasible(lambda: random_genome(rng, vocab, columns=columns, families=families))

    def ranked(cands) -> list[Candidate]:
        """Kept candidates, one per distinct expression, best first."""
        return sorted({c.expr: c for c in cands if c.p_bind >= KEEP}.values(), key=lambda c: -c.r2_cv)

    pop = resolve([immigrant() for _ in range(config.pop_size)])
    history: list[float] = []
    best = max(pop, key=lambda c: c.r2_cv)
    polished: set[str] = set()
    for gen in range(1, config.n_generations + 1):
        kept = ranked(pop)
        found = []
        for top in [c for c in kept if c.expr not in polished][: config.local_search_top]:
            polished.add(top.expr)
            found.extend(evaluate(nb) for nb in neighbors(top.genome, columns, families,
                                                         config.local_search_max, rng))
        kept = ranked(kept + resolve(found))  # children's parents include the local-search results
        elites = kept[: config.elite] or pop[: config.elite]
        children = []
        while len(children) < config.pop_size - len(elites) - config.n_immigrants:
            a = elites[int(rng.integers(len(elites)))]
            mates = [c for c in elites if c.genome.spine == a.genome.spine and c is not a]
            if mates and rng.random() < config.p_crossover:
                b = mates[int(rng.integers(len(mates)))]
                children.append(feasible(lambda: crossover(a.genome, b.genome, rng)))
            else:
                children.append(feasible(lambda: mutate(a.genome, rng, vocab, columns, families,
                                                         config.max_unary)))
        immigrants = [immigrant() for _ in range(config.n_immigrants)]
        pop = elites + resolve(children + immigrants)
        gen_best = max(pop, key=lambda c: c.r2_cv)
        if gen_best.r2_cv > best.r2_cv:
            best = gen_best
        history.append(best.r2_cv)
        if progress is not None and config.progress_every > 0 and gen % config.progress_every == 0:
            progress({"generation": gen, "best_r2": float(best.r2_cv), "best_expr": best.expr,
                      "best_p_bind": float(best.p_bind), "n_evaluated": len(cache)})

    kept_all = [c for c in cache.values() if c.p_bind >= KEEP and np.isfinite(c.r2_cv)]
    return SearchResult(pareto(kept_all), best, history, n_evaluated=len(cache)), kept_all


def run_search_restarts(frame: Frame, target: np.ndarray, folds: np.ndarray, vocab: Vocabulary,
                        gate: BindabilityGate, config: GAConfig, seeds: Sequence[int],
                        progress: Progress | None = None, **kwargs) -> SearchResult:
    """Rerun the search under several seeds and combine (paper fn 26): best overall, Pareto of the union.
    `progress` gets each search's reports with its `"seed"` added."""
    def tagged(s: int) -> Progress | None:
        return None if progress is None else lambda p: progress({**p, "seed": s})

    runs = [run_search(frame, target, folds, vocab, gate, replace(config, seed=s), progress=tagged(s), **kwargs)
            for s in seeds]
    best = max((r.best for r in runs), key=lambda c: c.r2_cv)
    history = [max(h) for h in zip(*(r.history for r in runs))]
    frontier = pareto({c.expr: c for r in runs for c in r.frontier}.values())
    return SearchResult(frontier, best, history, n_evaluated=sum(r.n_evaluated for r in runs))
