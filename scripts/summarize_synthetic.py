"""Per-seed table and the pre-registered adoption verdict for fetched synthetic search runs.

Scoring rules are fixed in docs/replication/decisions.md ("Search-budget experiment"), set before any arm was read.

Example:
    uv run python scripts/summarize_synthetic.py results/sherlock/20261203-222000-synthetic-wguHXj
    uv run python scripts/summarize_synthetic.py results/sherlock/<run-a> results/sherlock/<run-b>
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

GAP_MIN = 0.95  # (1) every seed closes at least this share of the gap on fold 5
STICKY_SHARE = (7, 8)  # (3) at least 7/8 of the seeds present find sticky-with-switch as its own round
RETURN_TERM = "agg_min(WALK__ret_t"
STICKY = ("WALK__theory_sticky_q", "theory_sticky_q_b")
SURPRISE = re.compile(r"(?:fe_q|theory_adaptive_q)_b\d+qtr")  # last-surprise columns
GATE_CALL = re.compile(r"\bs?gate\(")
TASK_DIR = re.compile(r"task-(\d+)")
EXPR_WIDTH = 60  # round formulas are truncated to this many characters in the table


def _call_args(s: str, start: int) -> tuple[list[str], int]:
    """Top-level arguments of the call whose '(' ends just before s[start], and the index of its ')'."""
    args, depth, begin = [], 0, start
    for i in range(start, len(s)):
        ch = s[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth == 0:
                args.append(s[begin:i].strip())
                return args, i
            depth -= 1
        elif ch == "," and depth == 0:
            args.append(s[begin:i].strip())
            begin = i + 1
    raise ValueError(f"unbalanced parentheses in {s!r}")


def _switched_by_surprise(expr: str) -> bool:
    """A gate(/sgate( whose first argument is a last-surprise column, optionally wrapped in dead(."""
    for m in GATE_CALL.finditer(expr):
        first = _call_args(expr, m.end())[0][0]
        if first.startswith("dead("):
            inner, close = _call_args(first, len("dead("))
            if close == len(first) - 1:
                first = inner[0]
        if SURPRISE.fullmatch(first):
            return True
    return False


def classify(expr: str) -> dict[str, bool]:
    """The two scored terms in one round's formula."""
    has_return = RETURN_TERM in expr
    sticky = not has_return and any(s in expr for s in STICKY) and _switched_by_surprise(expr)
    return {"return_term": has_return, "sticky_bad_news": sticky}


def _array_spec(meta: dict) -> str | None:
    """The --array value among meta.json's sbatch options, if any."""
    opts = meta.get("sbatch_opts") or []
    for i, o in enumerate(opts):
        if o in ("--array", "-a") and i + 1 < len(opts):
            return opts[i + 1]
        if o.startswith("--array="):
            return o.split("=", 1)[1]
        if o.startswith("-a") and not o.startswith("--") and len(o) > 2:
            return o[2:]
    return None


def _array_tasks(spec: str) -> list[int]:
    """Task ids of a Slurm --array spec ('0-7', '0,2,5', '1-9:2', each optionally ending in a '%N' limit)."""
    tasks = set()
    for part in spec.split("%")[0].split(","):
        span, _, step = part.partition(":")
        lo, _, hi = span.partition("-")
        tasks.update(range(int(lo), int(hi or lo) + 1, int(step or 1)))
    return sorted(tasks)


def _load_reports(run_dir: Path) -> tuple[dict, list, dict]:
    """Reports by task id, the expected task ids, and meta.json. A single (non-array) run has task id None."""
    out = run_dir / "out"
    meta_path = run_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    spec = _array_spec(meta)
    found = sorted(int(m.group(1)) for p in out.glob("task-*") if p.is_dir() and (m := TASK_DIR.fullmatch(p.name)))
    if spec is None and not found:
        single = out / "report.json"
        return ({None: json.loads(single.read_text())} if single.exists() else {}), [None], meta
    # Without meta.json, gaps between the task numbers found count as missing tasks too.
    expected = _array_tasks(spec) if spec else list(range(found[0], found[-1] + 1))
    reports = {t: json.loads(p.read_text()) for t in found if (p := out / f"task-{t}" / "report.json").exists()}
    return reports, expected, meta


def summarize(run_dir: Path | str) -> dict:
    """Per-seed rows, criterion counts, and the verdict (adopt: True / False, or None when a task is missing)."""
    run_dir = Path(run_dir)
    reports, expected, meta = _load_reports(run_dir)
    rows = []
    for task, rep in reports.items():
        cfg, fold5 = rep.get("config", {}), rep.get("fold5", {})
        exprs = [r["expr"] for r in rep.get("rounds", [])]
        flags = [classify(e) for e in exprs]
        rows.append({
            "seed": cfg.get("seed", task), "task": task,
            "gap_closed": fold5.get("gap_closed"), "induced_joint": fold5.get("induced_joint"),
            "true_signal": fold5.get("true_signal"),
            "return_term": any(f["return_term"] for f in flags),
            "sticky_bad_news": any(f["sticky_bad_news"] for f in flags),
            "exprs": exprs, "generations": cfg.get("ga", {}).get("n_generations"), "restarts": cfg.get("restarts"),
        })
    rows.sort(key=lambda r: r["seed"])
    n = len(rows)
    counts = {
        "gap_closed": sum(r["gap_closed"] is not None and r["gap_closed"] >= GAP_MIN for r in rows),
        "return_term": sum(r["return_term"] for r in rows),
        "sticky_bad_news": sum(r["sticky_bad_news"] for r in rows),
        "seeds": n,
    }
    criteria = {
        "gap_closed": counts["gap_closed"] == n,
        "return_term": counts["return_term"] == n,
        "sticky_bad_news": STICKY_SHARE[1] * counts["sticky_bad_news"] >= STICKY_SHARE[0] * n,
    }
    missing = [t for t in expected if t not in reports]
    return {
        "run": meta.get("run_id") or run_dir.resolve().name, "rows": rows, "criteria": criteria, "counts": counts,
        "missing": missing, "budgets": sorted({(r["generations"], r["restarts"]) for r in rows}, key=str),
        "adopt": None if missing or not rows else all(criteria.values()),
    }


def _num(v) -> str:
    return "-" if v is None else f"{v:.3f}"


def _short(expr: str) -> str:
    return expr if len(expr) <= EXPR_WIDTH else expr[:EXPR_WIDTH - 3] + "..."


def print_summary(s: dict) -> None:
    budget = ", ".join(f"{g} generations x {r} restart{'s' * (r != 1)}" for g, r in s["budgets"]) or "no reports"
    print(f"{s['run']}: {budget}, {s['counts']['seeds']} seeds")
    print(f"{'seed':>4}  {'gap_closed':>10}  {'induced_joint':>13}  {'true_signal':>11}  {'return?':>7}  {'sticky?':>7}"
          "  rounds")
    for r in s["rows"]:
        rounds = " | ".join(f"{i}: {_short(e)}" for i, e in enumerate(r["exprs"], 1))
        print(f"{r['seed']:>4}  {_num(r['gap_closed']):>10}  {_num(r['induced_joint']):>13}  "
              f"{_num(r['true_signal']):>11}  {'yes' if r['return_term'] else 'no':>7}  "
              f"{'yes' if r['sticky_bad_news'] else 'no':>7}  {rounds}")
    c, n = s["counts"], s["counts"]["seeds"]
    detail = (f"gap_closed >= {GAP_MIN}: {c['gap_closed']}/{n}, return term: {c['return_term']}/{n}, "
              f"sticky with bad-news switch: {c['sticky_bad_news']}/{n} (need {STICKY_SHARE[0]}/{STICKY_SHARE[1]})")
    if s["missing"]:
        names = ", ".join("out/report.json" if t is None else f"task-{t}" for t in s["missing"])
        detail = f"missing {names}; {detail}"
    verdict = {True: "yes", False: "no", None: "incomplete"}[s["adopt"]]
    print(f"adopt: {verdict} ({detail})")


def main(argv: list[str] | None = None) -> list[dict]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dirs", nargs="+", type=Path, metavar="RUN_DIR",
                    help="a fetched run, e.g. results/sherlock/<run-id>")
    args = ap.parse_args(argv)
    for d in args.run_dirs:
        if not d.is_dir():
            ap.error(f"not a directory: {d}")
    summaries = []
    for i, d in enumerate(args.run_dirs):
        if i:
            print()
        summaries.append(summarize(d))
        print_summary(summaries[-1])
    return summaries


if __name__ == "__main__":
    main()
