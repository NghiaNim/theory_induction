"""Build the firm-quarter panel (stage 1) from the raw WRDS parquet and write it with its summary.

Spec: docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md, "Stage 1: the panel build".
    uv run python scripts/build_panel.py --raw data/raw --out results/panel/panel.parquet
On Sherlock: scripts/sherlock submit panel (jobs/panel.sbatch).

Writes FILE and FILE's directory/summary.json: panel_summary (D1-D4 of evals/paper_targets.yaml, on in-panel rows)
plus row and firm counts, firms per fold, seconds and peak memory.
"""
from __future__ import annotations

import argparse
import json
import logging
import resource
import sys
import time
from dataclasses import asdict
from pathlib import Path

from theory_induction.panel import RAW_COLUMNS, PanelConfig, build_panel, panel_summary, read_raw


def main(argv: list[str] | None = None) -> dict:
    d = PanelConfig()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, required=True, help="directory with <table>/*.parquet as pulled")
    ap.add_argument("--out", type=Path, required=True, help="panel parquet to write")
    ap.add_argument("--start", default=d.start)
    ap.add_argument("--end", default=d.end)
    ap.add_argument("--fold-seed", type=int, default=d.fold_seed)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stderr)

    t0 = time.time()
    cfg = PanelConfig(start=args.start, end=args.end, fold_seed=args.fold_seed)
    raw = read_raw(args.raw, columns=RAW_COLUMNS)
    logging.info("read %s", ", ".join(f"{t} {len(df)}" for t, df in raw.items()))
    panel = build_panel(raw, cfg)
    del raw
    args.out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(args.out, index=False)

    in_panel = panel[panel["in_panel"]]
    summary = panel_summary(panel) | {
        "rows": len(panel),
        "rows_in_panel": len(in_panel),
        "tickers": int(panel["ticker"].nunique()),
        "firms_per_fold": {str(k): int(v) for k, v in in_panel.groupby("fold")["ticker"].nunique().items()},
        "config": asdict(cfg),
        "seconds": round(time.time() - t0, 1),
        "max_rss_gb": round(_max_rss_gb(), 2),
    }
    (args.out.parent / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logging.info("wrote %s (%d rows, %d in panel) and summary.json", args.out, len(panel), len(in_panel))
    return summary


def _max_rss_gb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**30 if sys.platform == "darwin" else rss / 2**20  # bytes on macOS, KiB on Linux


if __name__ == "__main__":
    main()
