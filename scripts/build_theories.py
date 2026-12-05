"""Complete the stage-1 panel: fundamentals, lag windows, Ê out of fold, the yhat and theory columns, known-theory R^2.

Spec: docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md, "Stage 2" and "Stage 2b" (Table A1 windows).
    uv run python scripts/build_theories.py --panel results/panel/panel.parquet --raw data/raw \
        --out results/theories/panel_full.parquet
On Sherlock (jobs/theories.sbatch): scripts/sherlock submit theories --panel P --raw "$WORK/raw" --out OUT

Reads the panel parquet (scripts/build_panel.py), <raw>/wrdsapps_finratio.firm_ratio/*.parquet and the annual
`pends` of <raw>/ibes.actu_epsus (fiscal year ends, for `fqtr`). Writes OUT (the panel plus `fr_*`, `fqtr`, the
`win_*` lag windows of EPS and fundamentals, `yhat_q_*` and `theory_*` columns) and known.json next to it: each
known theory and all five, pooled 5-fold CV and fold-5 R^2 on ΔF over in-panel rows (null where it can't be
computed), with the K1/K2 verdicts.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from theory_induction.fundamentals import build_fundamentals
from theory_induction.known import known_theory_report
from theory_induction.targets import check, load_targets
from theory_induction.windows import eps_windows, fundamental_windows
from theory_induction.yhat import (HORIZONS, TARGETS, default_model, ehat_feature_columns, ehat_frame, fiscal_quarter,
                                   theory_columns, yhat_columns)

FIRM_RATIO = "wrdsapps_finratio.firm_ratio"
ACTUALS = "ibes.actu_epsus"
TARGET_IDS = {"sticky": "K1_sticky", "all_five": "K2_all_five"}


def read_table(raw: Path, table: str, columns: list[str] | None = None) -> pd.DataFrame | None:
    """Concatenate <raw>/<table>/*.parquet as stored (only `columns` that exist, if given); None if absent."""
    files = sorted((raw / table).glob("*.parquet"))
    if not files:
        return None
    parts = []
    for f in files:
        cols = None if columns is None else [c for c in columns if c in pq.read_schema(f).names]
        parts.append(pd.read_parquet(f, columns=cols))
    return pd.concat(parts, ignore_index=True)


def annual_period_ends(raw: Path) -> pd.DataFrame | None:
    act = read_table(raw, ACTUALS, ["ticker", "pends", "pdicity", "measure"])
    if act is None or "pdicity" not in act:
        return None
    keep = act["pdicity"] == "ANN"
    if "measure" in act:
        keep &= act["measure"] == "EPS"
    return act.loc[keep, ["ticker", "pends"]]


def _num(x: float) -> float | None:
    return None if x is None or not math.isfinite(x) else float(x)


def known_json(panel: pd.DataFrame, n_features: int) -> dict:
    rows = panel["in_panel"].astype(bool).to_numpy() if "in_panel" in panel else np.ones(len(panel), bool)
    sample = panel.loc[rows]
    report = known_theory_report(sample, sample["dF"], sample["fold"])
    targets = load_targets()
    out: dict = {}
    for name, r2s in report.items():
        out[name] = {k: _num(v) for k, v in r2s.items()}
        if name in TARGET_IDS:
            tid, obs = TARGET_IDS[name], out[name]["pooled_cv"]
            out[name]["targets"] = {tid: {"paper": targets[tid].value, "tol": targets[tid].tol,
                                          "pass": None if obs is None else check(tid, obs)}}
    trained = sample["fold"].between(1, 5).to_numpy()
    for j, target in zip(HORIZONS, TARGETS):
        y, p = sample[target].to_numpy(float), sample[f"yhat_q_h{j}_b0qtr"].to_numpy(float)
        ok = trained & np.isfinite(y) & np.isfinite(p)
        sst = float(np.sum((y[ok] - y[ok].mean()) ** 2)) if ok.any() else 0.0
        out[f"ehat_r2_h{j}"] = _num(1 - float(np.sum((y[ok] - p[ok]) ** 2)) / sst) if sst > 0 else None
    out["rows"] = int(rows.sum())
    out["features"] = n_features
    return out


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--panel", type=Path, required=True, help="stage-1 panel parquet")
    ap.add_argument("--raw", type=Path, required=True, help="raw WRDS parquet directory")
    ap.add_argument("--out", type=Path, required=True, help="completed panel parquet (known.json goes next to it)")
    ap.add_argument("--seed", type=int, default=0, help="random_state of the boosting models")
    args = ap.parse_args(argv)
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)

    panel = pd.read_parquet(args.panel)
    log(f"panel: {len(panel)} rows x {panel.shape[1]} columns")
    fr = read_table(args.raw, FIRM_RATIO)
    if fr is None:
        raise SystemExit(f"no parquet under {args.raw / FIRM_RATIO}")
    fund = build_fundamentals(fr, panel[["permno", "stmt"]])
    del fr
    log(f"fundamentals: {fund.shape[1]} columns")
    annual = annual_period_ends(args.raw)
    if annual is None:
        log(f"no annual actuals under {args.raw / ACTUALS}: fqtr is the calendar quarter of pends")
    fund["fqtr"] = fiscal_quarter(panel, annual).astype(np.float32)
    windows = [eps_windows(panel), fundamental_windows(fund)]  # Table A1: trend and volatility over every lag window
    log(f"lag windows: {windows[0].shape[1]} EPS, {windows[1].shape[1]} fundamentals")
    added = [fund, *windows]
    panel = pd.concat([panel.drop(columns=[c for a in added for c in a.columns if c in panel.columns]), *added], axis=1)
    del fund, windows, added

    features = ehat_feature_columns(panel.columns)
    log(f"Ê features: {len(features)}")
    yhat = ehat_frame(panel, features, lambda: default_model(seed=args.seed), log=log)
    new = pd.concat([yhat_columns(panel, yhat), theory_columns(panel, yhat)], axis=1)
    panel = pd.concat([panel.drop(columns=[c for c in new.columns if c in panel.columns]), new], axis=1)
    log(f"yhat and theory columns: {new.shape[1]}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(args.out, index=False)
    known = known_json(panel, len(features))
    (args.out.parent / "known.json").write_text(json.dumps(known, indent=2) + "\n")
    log(f"wrote {args.out} ({panel.shape[1]} columns) and known.json")
    for name, v in known.items():
        if isinstance(v, dict):
            print(f"  {name:14s} pooled CV {v['pooled_cv']}  fold 5 {v['fold5']}"
                  + "".join(f"  {t}: {'pass' if c['pass'] else 'FAIL' if c['pass'] is False else 'n/a'}"
                            for t, c in v.get("targets", {}).items()))
    return known


if __name__ == "__main__":
    main()
