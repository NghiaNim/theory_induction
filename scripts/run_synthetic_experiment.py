"""Run multi-round theory search on a planted synthetic panel and report fold-5 R^2.

Example:
    uv run python scripts/run_synthetic_experiment.py --firms 2000 --quarters 40 --rounds 2 --generations 30
    uv run python scripts/run_synthetic_experiment.py --rounds 2 --generations 30 --jobs 4  # fits in 4 workers
"""
from __future__ import annotations

import argparse
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from threadpoolctl import threadpool_limits

from theory_induction.experiment import ExperimentConfig, run_experiment


def main(argv: list[str] | None = None) -> dict:
    d = ExperimentConfig()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--firms", type=int, default=d.n_firms)
    ap.add_argument("--quarters", type=int, default=d.n_quarters)
    ap.add_argument("--rounds", type=int, default=d.rounds)
    ap.add_argument("--generations", type=int, default=d.ga.n_generations)
    ap.add_argument("--pop", type=int, default=d.ga.pop_size)
    ap.add_argument("--ret-beta", type=float, default=d.ret_beta)
    ap.add_argument("--vocab", choices=["restricted", "full"], default=d.vocab)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--restarts", type=int, default=d.restarts)
    ap.add_argument("--jobs", type=int, default=d.ga.n_jobs,
                    help="worker processes for candidate fits (speed only: results do not depend on it)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    ga = d.ga if args.pop == d.ga.pop_size else replace(
        d.ga, pop_size=args.pop, elite=max(4, args.pop // 3), n_immigrants=max(2, args.pop // 8))
    ga = replace(ga, n_generations=args.generations, n_jobs=args.jobs)
    cfg = replace(d, n_firms=args.firms, n_quarters=args.quarters, ret_beta=args.ret_beta, rounds=args.rounds,
                  seed=args.seed, vocab=args.vocab, restarts=args.restarts, ga=ga)
    out = args.out or Path("results/synthetic") / datetime.now().strftime("%Y%m%d-%H%M%S")
    t0 = time.time()
    # One BLAS thread for the whole run (panel, every search round, final fold-5 scoring), not just inside
    # run_search, whose own limit restores the startup count on exit: results then match across core counts and no
    # idle BLAS threads spin (Sherlock -c 16: CPU/wall 14.5 without this, 1.0 with it, same results and wall time).
    with threadpool_limits(limits=1):
        report = run_experiment(cfg, out)
    print(f"\nfinished in {time.time() - t0:.0f}s; report: {out / 'report.json'}\n")
    for r in report["rounds"]:
        print(f"round {r['round']}: marginal R2_cv {r['r2_cv_marginal']:.4f}  ({r['n_evaluated']} evaluated)")
        print(f"    {r['expr']}")
    print("\nfold-5 R2 vs forecast revision:")
    for k, val in report["fold5"].items():
        print(f"  {k:34s} {val:.4f}")
    return report


if __name__ == "__main__":
    main()
