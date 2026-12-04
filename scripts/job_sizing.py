"""Cores, time limit and memory for Sherlock jobs from a measured model, and the model's refit from finished runs.

Spec: docs/superpowers/specs/2026-12-04-job-sizing-design.md; plan (exact model, line protocol, rulings):
docs/superpowers/plans/2026-12-04-job-sizing.md. Standard library only: scripts/sherlock runs it with
${SHERLOCK_PYTHON:-.venv/bin/python}, on the model in jobs/sizing.json (or $SHERLOCK_SIZING).
    python scripts/job_sizing.py plan [--model PATH] [--format text|submit] [--array SPEC] [--cpus N] [--time T]
                                      [--mem M] [--free N] -- JOB [ARGS...]
    python scripts/job_sizing.py calibrate [--model PATH] [--today YYYY-MM-DD] < bundle

Model, for a synthetic run of R rounds x G generations x K restarts at population P: work U = R K (G + 1) P / 60;
on c cores w = c workers (c - 1 from 16 cores: there workers wait for a core), T(c) = fixed_s +
seconds_per_generation x U / speedup(w), efficiency E(c) = T(1) / (c T(c)). One run gets the most cores with E at or
above the floor; an array the cores that finish it soonest on the free cores. Time limit 1.5 T + 10 min up to the
minute (over 7 days is an error, never a cap); memory 1.3 x (1.5 GB + 0.35 GB per worker). The numbers are the
policy in jobs/sizing.json. Only synthetic has a model; other jobs keep their #SBATCH defaults.

plan --format submit prints the text as SAY lines, then OPT <sbatch option> per computed option (--cpus, --time and
--mem say the caller gave that one: it is kept, not computed), ARG <job arg> per added job arg, and META <json|null>.
Exit 0 (with or without a model), 2 when the job cannot be sized (SizingError, message on stderr).

calibrate reads RUN <run id> / META <meta.json> / SACCT <JobID|State|ElapsedRaw|AllocCPUS> lines (from
scripts/sherlock calibrate) and refits fixed_s and seconds_per_generation per vocabulary from COMPLETED rows by
weighted least squares (weights 1/T^2: relative error). It rewrites the model file only if a value changed.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = REPO / "jobs" / "sizing.json"


class SizingError(ValueError):
    """The job cannot be sized: unreadable options or job args, or an estimate over the time cap."""


@dataclass(frozen=True)
class Shape:
    rounds: int
    generations: int
    restarts: int
    pop: int
    vocab: str


@dataclass(frozen=True)
class Plan:
    cpus: int
    workers: int
    tasks: int
    estimate_s: float
    efficiency: float
    time: str  # sbatch --time
    mem: str  # sbatch --mem
    job_args: tuple[str, ...]  # added to the job's ARGS (--jobs N when workers != cores)
    rule: str


# scripts/run_synthetic_experiment.py's long options (without --help) and ExperimentConfig()'s defaults, copied here
# because this script imports nothing from the project; tests/test_job_sizing.py checks both against the originals.
SYNTHETIC_OPTIONS: tuple[str, ...] = ("--firms", "--quarters", "--rounds", "--generations", "--pop", "--ret-beta",
                                      "--vocab", "--seed", "--restarts", "--jobs", "--out")
SYNTHETIC_DEFAULTS = Shape(rounds=2, generations=30, restarts=1, pop=60, vocab="restricted")
_INT_OPTIONS = {"--firms", "--quarters", "--rounds", "--generations", "--pop", "--seed", "--restarts", "--jobs"}


class _Parser(argparse.ArgumentParser):
    """argparse that raises SizingError instead of printing usage and exiting."""

    def error(self, message):
        raise SizingError(f"{self.prog}: {message}")


def _parse_synthetic(args) -> tuple[Shape, int | None]:
    """Shape and --jobs value (None if absent) of run_synthetic_experiment.py ARGS. The parser declares every option
    the script has, so abbreviations resolve as they do there (--gen 500 is --generations 500)."""
    ap = _Parser(prog="synthetic job args", add_help=False)
    for opt in SYNTHETIC_OPTIONS:
        if opt == "--vocab":
            ap.add_argument(opt, choices=["restricted", "full"])
        else:
            ap.add_argument(opt, type=int if opt in _INT_OPTIONS else float if opt == "--ret-beta" else str)
    ns = ap.parse_args(list(args))
    d = SYNTHETIC_DEFAULTS
    shape = Shape(d.rounds if ns.rounds is None else ns.rounds,
                  d.generations if ns.generations is None else ns.generations,
                  d.restarts if ns.restarts is None else ns.restarts,
                  d.pop if ns.pop is None else ns.pop,
                  d.vocab if ns.vocab is None else ns.vocab)
    if min(shape.rounds, shape.generations, shape.restarts) < 0 or shape.pop < 1:
        raise SizingError(f"synthetic job args: negative rounds, generations or restarts, or pop < 1: {shape}")
    return shape, ns.jobs


_JOB_PARSERS = {"synthetic": _parse_synthetic}  # jobs whose ARGS this script can read


def parse_job_args(job: str, args: list[str], *, allow_jobs: bool = False) -> Shape | None:
    """The run's shape from JOB's ARGS; None for a job without a model. --jobs is refused (the plan sets the worker
    count) unless allow_jobs, which calibrate uses to read finished runs."""
    parse = _JOB_PARSERS.get(job)
    if parse is None:
        return None
    shape, jobs = parse(args)
    if jobs is not None and not allow_jobs:
        raise SizingError(f"--jobs {jobs} in the {job} args: the plan sets the worker count; "
                          "drop it, or give -c/--cpus-per-task to choose the cores")
    return shape


_ARRAY_ITEM = re.compile(r"([0-9]+)(?:-([0-9]+)(?::([0-9]+))?)?")


def parse_array(spec: str) -> tuple[int, int | None]:
    """(tasks, throttle) of an sbatch --array spec: comma-separated N or A-B[:STEP], then an optional %MAX_RUNNING."""
    body, pct, limit = spec.partition("%")
    throttle = None
    if pct:
        if not re.fullmatch(r"[0-9]+", limit) or int(limit) < 1:
            raise SizingError(f"--array {spec!r}: %{limit} is not a positive number of tasks at once")
        throttle = int(limit)
    indices: set[int] = set()
    for item in body.split(","):
        m = _ARRAY_ITEM.fullmatch(item)
        if not m:
            raise SizingError(f"--array {spec!r}: {item!r} is not N, A-B or A-B:STEP")
        lo, hi, step = int(m[1]), int(m[2] or m[1]), int(m[3] or 1)
        if hi < lo or step < 1:
            raise SizingError(f"--array {spec!r}: {item!r} is an empty range")
        indices.update(range(lo, hi + 1, step))
    return len(indices), throttle


def load_model(path=DEFAULT_MODEL) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise SizingError(f"cannot read the sizing model {path}: {e}") from None


def workers(cpus: int) -> int:
    """Search workers on `cpus` cores: one fewer from 16 cores (measured: 16 workers on 16 cores wait for a core)."""
    return cpus - 1 if cpus >= 16 else cpus


def work_units(shape: Shape) -> float:
    """Generations of search, scaled to population 60 (our inference: new candidates per generation grow with pop)."""
    return shape.rounds * shape.restarts * (shape.generations + 1) * shape.pop / 60


def _speedup(model: dict, job: str, w: int) -> float:
    """The speedup table's value at its largest key <= w (between measured points: the slower one, a safe limit)."""
    table = {int(k): float(v) for k, v in model["jobs"][job]["speedup"].items()}
    below = [k for k in table if k <= w]
    if not below:
        raise SizingError(f"the {job} model has no speedup measured at or below {w} workers")
    return table[max(below)]


def _vocab_entry(model: dict, job: str, vocab: str) -> dict:
    try:
        return model["jobs"][job]["vocab"][vocab]
    except KeyError:
        raise SizingError(f"no sizing model for {job} with --vocab {vocab}") from None


def estimate_s(model: dict, job: str, shape: Shape, cpus: int) -> float:
    e = _vocab_entry(model, job, shape.vocab)
    return e["fixed_s"] + e["seconds_per_generation"] * work_units(shape) / _speedup(model, job, workers(cpus))


def mem_gb(model: dict, job: str, cpus: int) -> int:
    m, factor = model["jobs"][job]["mem_gb"], model["policy"]["mem_factor"]
    return math.ceil(factor * (m["base"] + m["per_worker"] * workers(cpus)))


def _slurm_time(seconds: int) -> str:
    h, m = divmod(seconds // 60, 60)
    d, h = divmod(h, 24)
    return f"{d}-{h:02d}:{m:02d}:00" if d else f"{h:02d}:{m:02d}:00"


def _slurm_seconds(t: str) -> float | None:
    """Seconds in an sbatch --time value (MM, MM:SS, HH:MM:SS, D-HH, D-HH:MM, D-HH:MM:SS); None if unreadable."""
    t = t.strip()
    if t.lower() in ("infinite", "unlimited"):
        return math.inf
    m = re.fullmatch(r"(?:([0-9]+)-)?([0-9]+)(?::([0-9]+))?(?::([0-9]+))?", t)
    if not m:
        return None
    d, a, b, c = (None if g is None else int(g) for g in m.groups())
    if d is not None:
        return ((d * 24 + a) * 60 + (b or 0)) * 60 + (c or 0)
    if c is not None:
        return (a * 60 + b) * 60 + c
    return a * 60 + (b or 0)  # MM or MM:SS


def _dur(s: float) -> str:
    s = int(round(s))
    d, r = divmod(s, 86400)
    h, r = divmod(r, 3600)
    m, sec = divmod(r, 60)
    if d:
        return f"{d}d{h:02d}h{m:02d}m"
    if h:
        return f"{h}h{m:02d}m{sec:02d}s"
    return f"{m}m{sec:02d}s" if m else f"{sec}s"


def time_limit(model: dict, estimate: float) -> str:
    """time_factor x estimate + time_pad_s, up to the minute; over max_time_s is a SizingError, never a cap."""
    p = model["policy"]
    limit = math.ceil((p["time_factor"] * estimate + p["time_pad_s"]) / 60) * 60
    if limit > p["max_time_s"]:
        raise SizingError(f"an estimate of {_dur(estimate)} needs a time limit of {_slurm_time(limit)}, over the "
                          f"{p['max_time_s'] / 86400:g} days maximum: shrink the run (generations, restarts, rounds) "
                          "or split it")
    return _slurm_time(limit)


def candidates(model: dict, job: str) -> list[int]:
    """Core counts at the measured worker counts: k workers on k cores, or on k + 1 from 15 workers."""
    cap = model["policy"]["max_cpus"]
    keys = (int(k) for k in model["jobs"][job]["speedup"])
    return sorted({c for c in (k + 1 if k >= 15 else k for k in keys) if 1 <= c <= cap})


@dataclass(frozen=True)
class _Row:
    cpus: int
    workers: int
    speedup: float
    estimate_s: float
    efficiency: float
    per_wave: int  # tasks running at once on the free cores; 0: one task does not fit
    waves: int | None
    finish_s: float | None


def _rows(model, job, shape, cores, tasks, throttle, free) -> list[_Row]:
    t1 = estimate_s(model, job, shape, 1)
    rows = []
    for c in cores:
        t = estimate_s(model, job, shape, c)
        per = min(throttle or tasks, free // c)
        waves = math.ceil(tasks / per) if per else None
        rows.append(_Row(c, workers(c), _speedup(model, job, workers(c)), t, t1 / (c * t), per, waves,
                         waves * t if waves else None))
    return rows


def choose(model: dict, job: str, shape: Shape | None, *, tasks: int = 1, throttle: int | None = None,
           free: int | None = None, cpus: int | None = None) -> Plan | None:
    """The plan for `tasks` runs of `shape` (an array if tasks > 1), on `cpus` cores if given; None without a model
    for the job or its vocabulary."""
    jm = model.get("jobs", {}).get(job)
    if shape is None or jm is None or shape.vocab not in jm.get("vocab", {}):
        return None
    policy = model["policy"]
    free = policy["free_cpus"] if free is None else free
    if tasks < 1 or free < 1 or (throttle is not None and throttle < 1) or (cpus is not None and cpus < 1):
        raise SizingError(f"need at least one task, free core, task at once and core "
                          f"(tasks {tasks}, free {free}, throttle {throttle}, cpus {cpus})")
    if cpus is not None:
        row, = _rows(model, job, shape, [cpus], tasks, throttle, free)
        rule = "cores given"
    else:
        rows = _rows(model, job, shape, candidates(model, job), tasks, throttle, free)
        if not rows:
            raise SizingError(f"the {job} model has no candidate core counts up to max_cpus")
        if tasks == 1:  # an array of one task is one run
            floor = policy["efficiency_floor"]
            row = ([r for r in rows if r.efficiency >= floor] or rows[:1])[-1]
            rule = f"the most cores with efficiency >= {floor:g}"
        else:
            fit = [r for r in rows if r.per_wave]
            if not fit:
                raise SizingError(f"not even {rows[0].cpus} core(s) per task fit on {free} free cores")
            row = min(fit, key=lambda r: (r.finish_s, r.cpus))
            at_once = f", at most {throttle} at once" if throttle else ""
            rule = f"the shortest finish for {tasks} tasks{at_once} on {free} free cores"
    w = row.workers
    return Plan(row.cpus, w, tasks, row.estimate_s, row.efficiency, time_limit(model, row.estimate_s),
                f"{mem_gb(model, job, row.cpus)}G", ("--jobs", str(w)) if w != row.cpus else (), rule)


def _shown(path) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def _number(x: float):
    return int(x) if x == int(x) else round(x, 3)


def _plan_lines(model, model_path, job, shape, plan, *, tasks, throttle, free, given) -> list[str]:
    """The human-readable plan: shape, model, a row per candidate, the choice, its limits, notes on given options."""
    pol, jm = model["policy"], model["jobs"][job]
    e, mem = jm["vocab"][shape.vocab], jm["mem_gb"]
    free_cores = pol["free_cpus"] if free is None else free
    array = tasks > 1
    head = (f"{job}, vocab {shape.vocab}: {shape.rounds} rounds x {shape.generations} generations x "
            f"{shape.restarts} restarts, pop {shape.pop} = {_number(work_units(shape))} work units")
    if array:
        head += f"; {tasks} array tasks" + (f", {throttle} at once" if throttle else "") + f", {free_cores} free cores"
    out = [head,
           f"model {_shown(model_path)}: {e['fixed_s']} s + {e['seconds_per_generation']} s x work units / "
           f"speedup(workers), calibrated {e.get('calibrated') or 'never'} from {e.get('runs', 0)} runs"]
    cols = f"{'cores':>5}  {'workers':>7}  {'speedup':>7}  {'estimate':>9}  {'efficiency':>10}"
    out.append(cols + (f"  {'at once':>7}  {'waves':>5}  {'finish':>9}" if array else ""))
    rows = _rows(model, job, shape, sorted(set(candidates(model, job)) | {plan.cpus}), tasks, throttle, free_cores)
    for r in rows:
        line = f"{r.cpus:>5}  {r.workers:>7}  {r.speedup:>7.2f}  {_dur(r.estimate_s):>9}  {r.efficiency:>10.3f}"
        if array:
            line += f"  {r.per_wave:>7}  {r.waves or '-':>5}  {_dur(r.finish_s) if r.waves else 'no fit':>9}"
        out.append(line + ("  <- chosen" if r.cpus == plan.cpus else ""))
    chosen = next(r for r in rows if r.cpus == plan.cpus)
    finish = f", {chosen.waves} waves, finish {_dur(chosen.finish_s)}" if array and chosen.waves else ""
    out.append(f"chosen: {plan.cpus} cores, {plan.workers} workers, estimate {_dur(plan.estimate_s)}, "
               f"efficiency {plan.efficiency:.3f}{finish} ({plan.rule})")
    out.append(f"limits: time {plan.time} = {pol['time_factor']:g} x estimate + {pol['time_pad_s'] / 60:g} min, up to "
               f"the minute; memory {plan.mem} = {pol['mem_factor']:g} x ({mem['base']:g} GB + {mem['per_worker']:g} "
               f"GB x {plan.workers} workers), rounded up")
    if plan.job_args:
        out.append(f"job args: + {' '.join(plan.job_args)} (from 16 cores one worker fewer: workers wait for a core)")
    if array and not chosen.waves:
        out.append(f"warning: {plan.cpus} cores per task do not fit on {free_cores} free cores")
    if given["time"] is not None:
        t, got, limit = given["time"], _slurm_seconds(given["time"]), _slurm_seconds(plan.time)
        if got is None:
            out.append(f"time given ({t}): kept, not compared (not a Slurm time)")
        elif got < limit:
            under = f" and the estimate {_dur(plan.estimate_s)}" if got < plan.estimate_s else ""
            out.append(f"warning: time given ({t}) is below the computed {plan.time}{under}: kept, but Slurm may stop "
                       "the job before it finishes")
        else:
            out.append(f"time given ({t}): kept (computed {plan.time})")
    if given["mem"] is not None:
        out.append(f"memory given ({given['mem']}): kept (computed {plan.mem})")
    if free is not None and not array and given["cpus"] is None:
        out.append(f"--free {free} applies to arrays; one run gets the most cores at or above the efficiency floor")
    return out


def _cmd_plan(a, job: str, job_args: list[str]) -> int:
    for name in ("cpus", "free"):
        if getattr(a, name) is not None and getattr(a, name) < 1:
            raise SizingError(f"--{name} must be at least 1, got {getattr(a, name)}")
    model = load_model(a.model)
    tasks, throttle = parse_array(a.array) if a.array is not None else (1, None)
    shape = parse_job_args(job, job_args)
    plan = choose(model, job, shape, tasks=tasks, throttle=throttle, free=a.free, cpus=a.cpus)
    given = {"cpus": a.cpus, "time": a.time, "mem": a.mem}
    opts, meta = [], None
    if plan is None:
        what = f"{job} with --vocab {shape.vocab}" if shape and job in model.get("jobs", {}) else f"job {job}"
        say = [f"no sizing model for {what}: sbatch gets the #SBATCH defaults in jobs/{job}.sbatch"]
    else:
        say = _plan_lines(model, a.model, job, shape, plan, tasks=tasks, throttle=throttle, free=a.free, given=given)
        for flag, key, value in (("--cpus-per-task", "cpus", plan.cpus), ("--time", "time", plan.time),
                                 ("--mem", "mem", plan.mem)):
            if given[key] is None:
                opts.append(f"{flag}={value}")
        e = model["jobs"][job]["vocab"][shape.vocab]
        meta = {"cpus": plan.cpus, "workers": plan.workers, "tasks": plan.tasks, "estimate_s": round(plan.estimate_s),
                "efficiency": round(plan.efficiency, 3), "time": plan.time, "mem": plan.mem, "rule": plan.rule,
                "model": {"file": _shown(a.model), "vocab": shape.vocab, "fixed_s": e["fixed_s"],
                          "seconds_per_generation": e["seconds_per_generation"],
                          "speedup": _speedup(model, job, plan.workers), "work_units": _number(work_units(shape)),
                          "calibrated": e.get("calibrated")}}
        say.append("sbatch: " + (" ".join(opts) if opts else "nothing to add (cores, time and memory given)"))
    if a.format == "text":
        print("\n".join(say))
        return 0
    lines = [f"SAY {s}" for s in say] + [f"OPT {o}" for o in opts]
    lines += [f"ARG {x}" for x in (plan.job_args if plan else ())] + ["META " + json.dumps(meta)]
    print("\n".join(lines))
    return 0


# ---- calibrate ----

def _fit(points: list[tuple[float, float]]) -> tuple[float, float] | None:
    """(fixed_s, seconds_per_generation) minimizing sum(((T - S - g x) / T)^2) over (x, T) points, in closed form,
    with S >= 0 (a negative S is clamped to 0 and g refitted through the origin); None if the system is singular."""
    a = [1 / t for _, t in points]
    b = [x / t for x, t in points]
    saa, sbb, sab = sum(v * v for v in a), sum(v * v for v in b), sum(p * q for p, q in zip(a, b))
    sa, sb = sum(a), sum(b)
    det = saa * sbb - sab * sab  # > 0 unless every x is the same
    if not det > 0:
        return None
    s, g = (sa * sbb - sb * sab) / det, (saa * sb - sab * sa) / det
    if s < 0:
        s, g = 0.0, sb / sbb
    return s, g


def _entry_text(e: dict | None) -> str:
    if not e:
        return "no entry"
    return (f"fixed_s {e.get('fixed_s')}, seconds_per_generation {e.get('seconds_per_generation')} "
            f"({e.get('runs')} runs, calibrated {e.get('calibrated') or 'never'})")


def calibrate(model: dict, bundle: str, today: str) -> tuple[dict, list[str]]:
    """A new model with fixed_s and seconds_per_generation refitted from the bundle's COMPLETED rows, and the report.

    A row belongs to the run whose job_id is its JobID or the part before `_` (array tasks); only runs of jobs with a
    model count. Workers are the run's --jobs if its args have one, else AllocCPUS. A vocabulary needs rows at two
    distinct U / speedup values; otherwise its entry is kept exactly as it was (or not created)."""
    new, report = copy.deepcopy(model), []
    metas: dict[str, dict] = {}
    rows: list[list[str]] = []
    run = None
    for line in bundle.splitlines():
        tag, _, rest = line.partition(" ")
        if tag == "RUN":
            run = rest.strip()
        elif tag == "META" and run:
            try:
                meta = json.loads(rest)
            except ValueError:
                report.append(f"{run}: meta.json unreadable, skipped")
                continue
            if isinstance(meta, dict):
                metas[run] = meta
        elif tag == "SACCT":
            fields = rest.split("|")
            if len(fields) >= 4:
                rows.append(fields[:4])

    by_job_id = {str(m["job_id"]): rid for rid, m in metas.items() if m.get("job_id") not in (None, "")}
    done: dict[str, list[tuple[float, int]]] = {}  # run id -> (elapsed s, AllocCPUS) per COMPLETED row
    for job_id, state, elapsed, alloc in rows:
        rid = by_job_id.get(job_id) or by_job_id.get(job_id.split("_", 1)[0])
        if rid is None or state.strip() != "COMPLETED":
            continue
        try:
            t, n = float(elapsed), int(alloc)
        except ValueError:
            continue
        if t > 0 and n > 0:
            done.setdefault(rid, []).append((t, n))

    estimates = []
    for rid, meta in metas.items():
        sizing = meta.get("sizing")
        est = sizing.get("estimate_s") if isinstance(sizing, dict) else None
        if isinstance(est, (int, float)) and est > 0 and rid in done:
            ts = [t for t, _ in done[rid]]
            actual = sum(ts) / len(ts)
            mean = f" (mean of {len(ts)} tasks)" if len(ts) > 1 else ""
            estimates.append(f"{rid}: estimate {est:.0f} s, actual {actual:.0f} s{mean}, ratio {actual / est:.2f}")

    points: dict[tuple[str, str], list[tuple[float, float]]] = {}  # (job, vocab) -> (U / s(w), T)
    for rid, meta in metas.items():
        job = meta.get("job")
        if rid not in done or job not in new.get("jobs", {}) or job not in _JOB_PARSERS:
            continue
        try:
            shape, jobs = _JOB_PARSERS[job](meta.get("args") or [])
            for t, alloc in done[rid]:
                w = jobs if jobs is not None else alloc
                points.setdefault((job, shape.vocab), []).append((work_units(shape) / _speedup(model, job, w), t))
        except SizingError as e:
            report.append(f"{rid}: skipped ({e})")

    used = sum(len(p) for p in points.values())
    report.insert(0, f"{len(metas)} runs with meta.json; {used} COMPLETED tasks of runs with a sizing model")
    report += estimates
    for job, jm in new.get("jobs", {}).items():
        if job not in _JOB_PARSERS:
            continue
        known = jm.setdefault("vocab", {})
        for vocab in list(known) + sorted({v for j, v in points if j == job} - set(known)):
            pts, old, label = points.get((job, vocab), []), known.get(vocab), f"{job}/{vocab}"
            keep = f"kept {_entry_text(old)}" if old else "no entry created"
            if len({x for x, _ in pts}) < 2:
                why = (f"{len(pts)} COMPLETED tasks, all at one work / speedup value; a fit needs two" if pts
                       else "no COMPLETED tasks")
                report.append(f"{label}: {why}; {keep}")
                continue
            fit = _fit(pts)
            if fit is None or fit[1] <= 0:
                report.append(f"{label}: the fit over {len(pts)} tasks gives no positive seconds_per_generation; {keep}")
                continue
            fixed, spg = round(fit[0], 1) or 0.0, round(fit[1], 4)  # `or 0.0`: no -0.0 in the file
            if old and (old.get("fixed_s"), old.get("seconds_per_generation"), old.get("runs")) == (fixed, spg, len(pts)):
                report.append(f"{label}: unchanged, {_entry_text(old)}")
                continue
            entry = dict(old or {})
            entry.update(fixed_s=fixed, seconds_per_generation=spg, runs=len(pts), calibrated=today)
            known[vocab] = entry
            report.append(f"{label}: {_entry_text(old)} -> fixed_s {fixed}, seconds_per_generation {spg} "
                          f"(from {len(pts)} COMPLETED tasks)")
    return new, report


def _write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")  # same dir, so the rename is atomic
    try:
        tmp.write_text(json.dumps(obj, indent=2) + "\n")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _cmd_calibrate(a) -> int:
    try:
        today = date.fromisoformat(a.today).isoformat() if a.today else date.today().isoformat()
    except ValueError:
        raise SizingError(f"--today {a.today!r} is not YYYY-MM-DD") from None
    model = load_model(a.model)
    new, report = calibrate(model, sys.stdin.read(), today)
    for line in report:
        print(line)
    if new == model:
        print(f"unchanged {a.model}")
        return 0
    _write_json_atomic(Path(a.model), new)
    print(f"updated {a.model}: review and commit it")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # JOB and its ARGS follow `--`; split them off first so argparse never reads the job's options as ours.
    head, tail = (argv[:argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, None)
    ap = _Parser(prog="job_sizing.py", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="cores, time and memory for -- JOB [ARGS...]")
    p.add_argument("--model", default=str(DEFAULT_MODEL), help="sizing model (default jobs/sizing.json)")
    p.add_argument("--format", choices=["text", "submit"], default="text",
                   help="text: for people; submit: SAY/OPT/ARG/META lines for scripts/sherlock submit --auto")
    p.add_argument("--array", help="sbatch --array spec: size an array of its tasks")
    p.add_argument("--cpus", type=int, help="cores given by the caller (estimated at, not chosen)")
    p.add_argument("--time", help="time limit given by the caller (kept; a warning if below the computed one)")
    p.add_argument("--mem", help="--mem or --mem-per-cpu given by the caller (kept)")
    p.add_argument("--free", type=int, help="free cores an array shares (default: the model's free_cpus)")
    c = sub.add_parser("calibrate", help="refit the model from a RUN/META/SACCT bundle on stdin")
    c.add_argument("--model", default=str(DEFAULT_MODEL), help="sizing model to refit (default jobs/sizing.json)")
    c.add_argument("--today", help="date recorded as `calibrated` (default today)")
    try:
        a = ap.parse_args(head)
        if a.cmd == "plan":
            if not tail:
                raise SizingError("plan needs -- JOB [ARGS...]")
            return _cmd_plan(a, tail[0], tail[1:])
        if tail is not None:
            raise SizingError("calibrate takes no -- JOB")
        return _cmd_calibrate(a)
    except SizingError as e:
        print(f"job_sizing: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
