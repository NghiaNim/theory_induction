"""Label sampled spine fills for the bindability proxy (stage 5b; paper Appendix C.3, Table A8).

Reads the completed panel (with `mhat`), restricts the vocabulary to the admitted columns (Table A4: non-missing on at
least half of the in-panel fold 1-5 rows with a finite m-hat), samples N fills uniformly over the 72 spines and labels
each with `labels.label_genome` in a thread pool (the LLM calls are I/O-bound). A fill's constants are fit against
m-hat on a fold 1-4 row subsample (search mode, as the search does; missing inputs zero-filled) and the proposer reads
the coefficient on f from the OLS of m-hat on [1, f]. Each fill's examples are appended to --out (JSONL) as it
finishes; a rerun skips the fills already there, and the LLM disk cache (llm_cache/ beside --out) makes repeated
calls free. At --budget the run stops cleanly: fills in flight are dropped and redone (from the cache) next time.
Every --progress-every labeled fills it prints a progress line (fills, calls, spend, examples by source, errors).
The admitted columns go to <out>.vocab.json, which scripts/train_gate.py reads.

Example (the key comes from $OPEN_ROUTER_KEY or the repo's .env; it is never printed):
    .venv/bin/python scripts/label_fills.py --panel PANEL.parquet --prompts data/prompts \
        --out results/labels/labels.jsonl --n 200 --budget 2
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from theory_induction.binding import load_prompts
from theory_induction.fit import SCORE_FOLD, SEARCH_FOLDS, fit_inner
from theory_induction.frame import Frame
from theory_induction.labels import LabeledExample, genome_to_json, label_genome, progress_line, sample_genomes
from theory_induction.llm import BudgetExceeded, LLMClient, LLMConfig, load_api_key
from theory_induction.search import GAConfig
from theory_induction.spines import render_genome
from theory_induction.vocab import Vocabulary, admitted_columns, quarterly_vocabulary

ROOT = Path(__file__).resolve().parents[1]
MAX_ERRORS = 20  # unexpected failures (not the budget) before the run gives up


def load_panel(path: Path, vocab: Vocabulary) -> tuple[pd.DataFrame, Vocabulary]:
    """In-panel fold 1-5 rows with a finite m-hat (vocabulary columns, fold, mhat) and the admitted vocabulary."""
    names = set(pq.read_schema(path).names)
    missing = [c for c in ("fold", "mhat") if c not in names]
    if missing:
        raise SystemExit(f"{path}: missing columns {missing}")
    keys = ["fold", "mhat"] + (["in_panel"] if "in_panel" in names else [])
    cols = [c for c in vocab.columns if c in names]
    df = pd.read_parquet(path, columns=keys + cols, filters=[("fold", "in", [*SEARCH_FOLDS, SCORE_FOLD])])
    keep = np.isfinite(df["mhat"].to_numpy(dtype=float, na_value=np.nan))
    if "in_panel" in df:
        keep &= df["in_panel"].fillna(False).to_numpy(dtype=bool)
    df = df[keep].reset_index(drop=True)
    return df, vocab.restrict(admitted_columns(df, vocab))


def make_fit_fn(df: pd.DataFrame, vocab: Vocabulary, n_rows: int, seed: int):
    """fit_fn(expr) -> (params, coefficient on f): constants fit against m-hat on a fold 1-4 subsample."""
    rows = np.flatnonzero(np.isin(df["fold"].to_numpy(), SEARCH_FOLDS))
    if len(rows) > n_rows:
        rows = np.sort(np.random.default_rng(seed).choice(rows, n_rows, replace=False))
    sub = df.iloc[rows][list(vocab.columns) + ["mhat"]].reset_index(drop=True)
    frame = Frame(sub, vocab, fill_missing=0.0)
    y = sub["mhat"].to_numpy(dtype=float)
    every = np.arange(len(y))

    def fit_fn(expr):
        res = fit_inner([expr], frame, y, every, mode="search", seed=seed)
        return res.params, float(res.coefs[0])

    return fit_fn, len(rows)


def record(e: LabeledExample) -> dict:
    return {"genome": genome_to_json(e.genome), "label": e.label, "source": e.source,
            "description": e.description, "expr_text": e.expr_text}


def genome_key(genome_json: dict) -> str:
    return json.dumps(genome_json, sort_keys=True)


def done_fills(path: Path) -> set[str]:
    """Keys of the fills already labeled in `path` (their sampled or single-slot example is there)."""
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r["source"] in ("sampled", "single_slot"):
                done.add(genome_key(r["genome"]))
    return done


def main(argv: list[str] | None = None, transport=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--panel", type=Path, required=True, help="completed panel parquet with an mhat column")
    ap.add_argument("--prompts", type=Path, required=True, help="dir with binder_core, proposer_core, context_*.txt")
    ap.add_argument("--out", type=Path, required=True, help="labels JSONL (appended to)")
    ap.add_argument("--n", type=int, required=True, help="fills to sample (a rerun with the same seed resumes)")
    ap.add_argument("--budget", type=float, default=LLMConfig.budget_usd, help="USD for this run's API calls")
    ap.add_argument("--threads", type=int, default=8, help="fills labeled concurrently")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=LLMConfig.model, help="OpenRouter model id")
    ap.add_argument("--rows", type=int, default=GAConfig.row_subsample, help="fold 1-4 rows for the constant fit")
    ap.add_argument("--progress-every", type=int, default=25, help="labeled fills between progress lines (0: none)")
    args = ap.parse_args(argv)

    t0 = time.time()
    df, vocab = load_panel(args.panel, quarterly_vocabulary())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    vocab_file = args.out.with_suffix(".vocab.json")
    vocab_file.write_text(json.dumps({"panel": str(args.panel), "admitted": list(vocab.columns)}, indent=1))
    fit_fn, n_fit = make_fit_fn(df, vocab, args.rows, args.seed)
    del df
    prompts = load_prompts(args.prompts)
    client = LLMClient(LLMConfig(model=args.model, budget_usd=args.budget), load_api_key(ROOT / ".env"),
                       cache_dir=args.out.parent / "llm_cache", transport=transport)

    done = done_fills(args.out)
    todo, seen = [], set(done)
    for g in sample_genomes(np.random.default_rng(args.seed), vocab, args.n):
        key = genome_key(genome_to_json(g))
        if key not in seen:
            seen.add(key)
            todo.append(g)
    print(f"{len(vocab.columns)} admitted columns, {len(vocab.families)} families; constants fit on {n_fit} rows; "
          f"{len(todo)} fills to label ({len(done)} already in {args.out}), {args.threads} threads", flush=True)

    stop = threading.Event()

    def work(g):
        return None if stop.is_set() else label_genome(g, client, prompts, vocab, fit_fn)

    labeled, sources, errors, budget_hit = 0, Counter(), 0, False
    with threadpool_limits(1), ThreadPoolExecutor(max_workers=args.threads) as pool, args.out.open("a") as fh:
        futures = {pool.submit(work, g): g for g in todo}
        for fut in as_completed(futures):
            try:
                examples = fut.result()
            except BudgetExceeded:
                budget_hit = True
                stop.set()
                continue
            except Exception as e:  # a failed fill is not recorded, so a rerun retries it
                errors += 1
                print(f"error on {render_genome(futures[fut])}: {type(e).__name__}: {str(e)[:300]}")
                if errors >= MAX_ERRORS:
                    stop.set()
                continue
            if examples is None:
                continue
            for e in examples:
                fh.write(json.dumps(record(e)) + "\n")
                sources[e.source] += 1
            fh.flush()
            labeled += 1
            if args.progress_every > 0 and labeled % args.progress_every == 0:
                line = progress_line(labeled, len(todo), client.calls, client.spent_usd, sources, errors)
                print(f"[{time.time() - t0:5.0f}s] {line}", flush=True)

    summary = {"labeled": labeled, "remaining": len(todo) - labeled, "examples": dict(sources), "errors": errors,
               "budget_reached": budget_hit, "calls": client.calls, "cache_hits": client.cache_hits,
               "spent_usd": client.spent_usd, "budget_usd": args.budget, "seconds": time.time() - t0}
    if budget_hit:
        print(f"budget of ${args.budget:.2f} reached; stopped cleanly (rerun with a larger --budget to continue)")
    if errors >= MAX_ERRORS:
        print(f"stopped after {errors} errors")
    print(f"labeled {labeled} fills ({summary['remaining']} remaining) -> {args.out}: "
          + (", ".join(f"{k} {v}" for k, v in sorted(sources.items())) or "no examples"))
    print(f"LLM: {client.calls} calls, {client.cache_hits} cache hits, ${client.spent_usd:.4f} spent; "
          f"{summary['seconds']:.0f}s")
    return summary


if __name__ == "__main__":
    s = main()
    raise SystemExit(1 if s["errors"] else 0)
