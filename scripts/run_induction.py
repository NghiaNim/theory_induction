"""Induction rounds on the real panel: search under the gate, LLM projection, selection (pipeline stage 6).

Searches on folds 1-4 against the black box `mhat` (rows: in_panel, folds 1-5, finite mhat; fold 0 is never read),
with the vocabulary restricted to the columns non-missing on at least half of those rows and the rest zero-filled
(Table A4). Writes round_<r>.json, search_<r>.json and theories.json to --out (`scripts/figure11.py --theories`
reads the last) and caches every LLM completion under --out/llm_cache; rerun the same command to resume after a
time-out or a budget stop (finished rounds and searches are loaded, cached completions are free). Each search prints
a timestamped progress line every 25 generations (`GAConfig.progress_every`): round, seed, generation, best R^2 so
far (marginal over the earlier rounds' theories), its p_bind, expressions evaluated so far, the best expression.

Example:
    .venv/bin/python scripts/run_induction.py --panel PANEL.parquet --gate gate.pkl --prompts data/prompts \\
        --out results/induction/run1 --jobs 8
    .venv/bin/python scripts/run_induction.py ... --gate units   # units-only gate in place of the RF gate
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from theory_induction.binding import load_prompts
from theory_induction.fit import SCORE_FOLD, SEARCH_FOLDS
from theory_induction.frame import Frame
from theory_induction.gate import UnitsGate
from theory_induction.induction import InductionConfig, run_induction
from theory_induction.llm import BudgetExceeded, LLMClient, LLMConfig, load_api_key
from theory_induction.vocab import Vocabulary, admitted_columns, quarterly_vocabulary


def load_search_panel(path: Path, vocab: Vocabulary) -> tuple[pd.DataFrame, Vocabulary]:
    """The rows every search and refit uses (in_panel, folds 1-5, finite mhat) and the admitted vocabulary."""
    names = set(pq.read_schema(path).names)
    missing = [c for c in ("fold", "mhat") if c not in names]
    if missing:
        raise SystemExit(f"{path}: missing {missing}")
    keys = ["fold", "mhat"] + (["in_panel"] if "in_panel" in names else [])
    if "in_panel" not in names:
        print(f"note: {path} has no in_panel column; every row with folds 1-5 and finite mhat is used")
    cols = [c for c in vocab.columns if c in names]
    df = pd.read_parquet(path, columns=keys + cols, filters=[("fold", "in", [*SEARCH_FOLDS, SCORE_FOLD])])
    keep = np.isfinite(df["mhat"].to_numpy(dtype=float, na_value=np.nan))
    if "in_panel" in df:
        keep &= df["in_panel"].fillna(False).to_numpy(dtype=bool)
    df = df[keep].reset_index(drop=True)
    restricted = vocab.restrict(admitted_columns(df, vocab))
    return df[["fold", "mhat", *restricted.columns]], restricted


def load_gate(spec: str):
    if spec == "units":
        return UnitsGate()
    from theory_induction.rf_gate import RFGate
    return RFGate.load(spec)


EXPR_WIDTH = 120  # characters of the best expression a progress line keeps


def progress_printer(t0: float, n_generations: int):
    """A `run_induction` progress callback that prints one flushed line per report, e.g.
    `[  123s] round 1 seed 100 gen 25/500 best R2 0.3100 p_bind 0.68 evaluated 4210 | <best expression>`."""
    def report(p: dict) -> None:
        expr = p["best_expr"]
        if len(expr) > EXPR_WIDTH:
            expr = expr[:EXPR_WIDTH - 3] + "..."
        print(f"[{time.time() - t0:5.0f}s] round {p['round']} seed {p['seed']} gen {p['generation']}/{n_generations} "
              f"best R2 {p['best_r2']:.4f} p_bind {p['best_p_bind']:.2f} evaluated {p['n_evaluated']} | {expr}",
              flush=True)

    return report


def summarize(out: Path, cfg: InductionConfig) -> None:
    """One block per finished round, as run_induction reads them: the selection, its marginal R^2, the LLM spend
    (of the run that made the round), and why the rounds stopped."""
    for r in range(1, cfg.rounds + 1):
        path = out / f"round_{r}.json"
        if not path.exists():
            break
        rec = json.loads(path.read_text())
        llm = rec.get("llm")
        spend = f"${llm['spent_usd']:.3f} ({llm['calls']} calls, {llm['cache_hits']} cached)" if llm else "n/a"
        sel = rec["selection"]
        print(f"round {r}: frontier {len(rec['frontier'])}, {len(rec['pairs'])} bound pairs, LLM {spend}")
        if sel is None:
            print("    nothing bound: stopped")
            break
        print(f"    {sel['theory_id']}: {sel['description']}")
        print(f"    {sel['expr_text']}  params {sel['params']}")
        print(f"    marginal R2 {sel['r2_marginal']:.4f}, {sel['nodes']} nodes, in its candidate's class: "
              f"{sel['match']}; from {sel['source_expr']}")
        if sel["r2_marginal"] < cfg.min_gain:
            print(f"    gain below {cfg.min_gain}: not kept, stopped")
            break


def main(argv: list[str] | None = None) -> list:
    d = InductionConfig()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--panel", type=Path, required=True, help="panel parquet with mhat (stage 4 output)")
    ap.add_argument("--gate", required=True, help="RF gate pickle (stage 5b), or 'units' for the units-only gate")
    ap.add_argument("--prompts", type=Path, required=True, help="dir with {binder,proposer}_core.txt, context_*.txt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=d.rounds)
    ap.add_argument("--budget", type=float, default=25.0,
                    help="USD cap on new LLM spend in this run (cache hits are free)")
    ap.add_argument("--jobs", type=int, default=d.ga.n_jobs,
                    help="worker processes for candidate fits (speed only: results do not depend on it)")
    ap.add_argument("--model", default=LLMConfig().model)
    ap.add_argument("--generations", type=int, default=d.ga.n_generations)
    ap.add_argument("--restarts", type=int, default=d.restarts)
    ap.add_argument("--seed", type=int, default=d.seed)
    args = ap.parse_args(argv)

    cfg = replace(d, rounds=args.rounds, restarts=args.restarts, seed=args.seed,
                  ga=replace(d.ga, n_generations=args.generations, n_jobs=args.jobs))
    df, vocab = load_search_panel(args.panel, quarterly_vocabulary())
    print(f"{len(df)} rows (folds 1-5, finite mhat); {len(vocab.columns)} admitted columns, "
          f"{len(vocab.families)} families", flush=True)
    frame = Frame(df, vocab, fill_missing=0.0)
    gate = load_gate(args.gate)
    client = LLMClient(replace(LLMConfig(), model=args.model, budget_usd=args.budget), load_api_key(),
                       args.out / "llm_cache")
    prompts = load_prompts(args.prompts)

    t0 = time.time()
    # One BLAS thread for the whole run, as in run_synthetic_experiment.py: the cores go to the search's workers.
    with threadpool_limits(limits=1):
        try:
            found = run_induction(cfg, frame, df["mhat"].to_numpy(dtype=float), df["fold"].to_numpy(), vocab, gate,
                                  client, prompts, args.out, progress=progress_printer(t0, cfg.ga.n_generations))
        except BudgetExceeded as e:
            found = None
            print(f"\nLLM budget reached ({e}); finished rounds and searches are kept: rerun with a larger --budget "
                  "to resume", file=sys.stderr)
    done = "stopped by the LLM budget" if found is None else f"{len(found)} theories"
    print(f"\n{done} after {time.time() - t0:.0f}s; LLM ${client.spent_usd:.3f} this run ({client.calls} calls, "
          f"{client.cache_hits} cached); {args.out / 'theories.json'}\n")
    summarize(args.out, cfg)
    if found is None:
        sys.exit(3)
    return found


if __name__ == "__main__":
    main()
