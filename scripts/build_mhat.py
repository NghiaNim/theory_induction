"""Fit the black box m-hat on the completed panel and add it as a column (pipeline stage 4).

Spec: docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md, "Stage 4".
    .venv/bin/python scripts/build_mhat.py --panel results/theories/panel_full.parquet \
        --out results/mhat/panel_mhat.parquet
On Sherlock (jobs/mhat.sbatch): scripts/sherlock submit mhat --panel PANEL.parquet --out out/panel_mhat.parquet

Reads the completed panel (scripts/build_theories.py). Three boosting models are fit out of fold over the in-panel
rows of folds 1-5 with a finite ΔF and stacked by NNLS; every other row (the holdout fold 0 among them) never enters
a fit and gets a NaN m-hat. Writes OUT (the panel unchanged plus `mhat`) and mhat_report.json next to it: K3, K4 and
S1 with their targets.check verdicts, each base model's R^2 on ΔF, the stack weights (null where an R^2 can't be
computed).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import pandas as pd

from theory_induction.mhat import TARGET_IDS, fit_mhat, mhat_feature_columns, mhat_report
from theory_induction.targets import load_targets


def _jsonable(v):
    """NaN and infinities as null, recursively."""
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--panel", type=Path, required=True, help="completed panel parquet (stage 2 output)")
    ap.add_argument("--out", type=Path, required=True, help="panel with `mhat` (mhat_report.json goes next to it)")
    ap.add_argument("--seed", type=int, default=0, help="random_state of the boosting models")
    args = ap.parse_args(argv)
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)

    panel = pd.read_parquet(args.panel)
    log(f"panel: {len(panel)} rows x {panel.shape[1]} columns")
    panel = panel.drop(columns=["mhat"], errors="ignore")
    features = mhat_feature_columns(panel.columns)
    log(f"m-hat features: {len(features)}")
    mhat, base = fit_mhat(panel, features, seed=args.seed, log=log)
    report = mhat_report(panel, mhat, base)
    log(f"m-hat: {report['rows']} rows, stack weights {report['stack_weights']}")

    panel["mhat"] = mhat
    args.out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(args.out, index=False)
    out = _jsonable(report | {"features": len(features), "seed": args.seed, "seconds": round(time.time() - t0)})
    (args.out.parent / "mhat_report.json").write_text(json.dumps(out, indent=2) + "\n")
    log(f"wrote {args.out} ({panel.shape[1]} columns) and mhat_report.json")

    targets = load_targets()
    for tid in TARGET_IDS:
        t = targets[tid]
        print(f"  {tid:20s} {out[tid]}  paper {t.value} ± {t.tol}  {'pass' if out['checks'][tid] else 'FAIL'}")
    for name, r2 in out["base_models"].items():
        print(f"  base {name:15s} R^2 on ΔF {r2}  weight {out['stack_weights'][name]}")
    return out


if __name__ == "__main__":
    main()
