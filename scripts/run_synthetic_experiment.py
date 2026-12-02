"""Run multi-round theory search on a planted synthetic panel and report fold-5 R^2.

Example:
    uv run python scripts/run_synthetic_experiment.py --firms 2000 --quarters 40 --rounds 2 --generations 30
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

from theory_induction.experiment import ExperimentConfig, run_experiment
from theory_induction.search import GAConfig


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--firms", type=int, default=2000)
    ap.add_argument("--quarters", type=int, default=40)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--generations", type=int, default=30)
    ap.add_argument("--pop", type=int, default=60)
    ap.add_argument("--ret-beta", type=float, default=0.52)
    ap.add_argument("--vocab", choices=["restricted", "full"], default="restricted")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--restarts", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    ga = GAConfig(pop_size=args.pop, n_generations=args.generations, elite=max(4, args.pop // 3),
                  n_immigrants=max(2, args.pop // 8), row_subsample=8000, seed=args.seed)
    cfg = ExperimentConfig(n_firms=args.firms, n_quarters=args.quarters, ret_beta=args.ret_beta,
                           rounds=args.rounds, seed=args.seed, vocab=args.vocab, restarts=args.restarts, ga=ga)
    out = args.out or Path("results/synthetic") / datetime.now().strftime("%Y%m%d-%H%M%S")
    t0 = time.time()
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
