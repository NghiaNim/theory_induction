"""Score theories on fold 5 of the completed panel and draw Figure 11 (pipeline stages 3 and 7).

Scores the five known theories (Table A3), their combination, and either the paper's ten induced theories
(--published: inner constants refit on folds 1-4 from the Table A16 values) or the induced theories in a JSON list
of {"name", "exprs", "init"} (--theories). Rows: in_panel, folds 1-5, finite dF; missing inputs zero-filled (Table
A4). Writes figure11.png/json and scores.json (R^2, CI and params of each theory, the paired test of the best
induced theory vs sticky, and targets.check verdicts where a fold-5 target exists) to --out.

Example:
    .venv/bin/python scripts/figure11.py --panel PANEL.parquet --out results/figures --published
    .venv/bin/python scripts/figure11.py --panel PANEL.parquet --out results/figures --theories induced.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from theory_induction.expr import parse
from theory_induction.figure import PairedResult, TheoryScore, paired_bootstrap, score_theories, write_figure11
from theory_induction.fit import SCORE_FOLD, SEARCH_FOLDS, joint_params
from theory_induction.frame import Frame
from theory_induction.paper_theories import ALL_FIVE, KNOWN, PUBLISHED, PUBLISHED_FOLD5
from theory_induction.targets import check, load_targets
from theory_induction.vocab import Vocabulary, quarterly_vocabulary

STICKY = "sticky"
BAD_NEWS = "sticky unless bad news"
COMBINED = "five known theories"
# Fold-5 targets by display name (evals/paper_targets.yaml: Figure 11, Table A14).
R2_TARGETS = {
    BAD_NEWS: "T1_bad_news_sticky",
    "hd sticky": "T2_hd_sticky",
    "hd rational": "T2_hd_rational",
    "rational update volatility": "T2_rational_update_volatility",
    "worst recent return": "T2_worst_recent_return",
    "stale forecast level": "T2_stale_forecast_level",
    "saturating error correction": "T2_saturating_error_correction",
    "fixed target revision momentum": "T2_fixed_target_momentum",
    "price trend": "T2_price_trend",
    "rolling target revision momentum": "T2_rolling_target_momentum",
}
GAIN_TARGET = "T1_gain_over_sticky"  # sticky unless bad news minus sticky


def display(key: str) -> str:
    return key.replace("_", " ")


def known_theories() -> dict[str, dict]:
    theories = {display(k): {"group": "known", "exprs": srcs} for k, srcs in KNOWN.items()}
    theories[COMBINED] = {"group": "combined", "exprs": ALL_FIVE}
    return theories


def published_theories() -> dict[str, dict]:
    return {display(k): {"group": "induced", "exprs": [src], "init": PUBLISHED_FOLD5[k]["params"]}
            for k, src in PUBLISHED.items()}


def induced_theories(path: Path) -> dict[str, dict]:
    """A JSON list of {"name", "exprs": [str, ...], "init"}; `init` is a joint parameter dict or one dict per expr."""
    theories = {}
    for t in json.loads(Path(path).read_text()):
        if t["name"] in theories:
            raise SystemExit(f"{path}: duplicate theory name {t['name']!r}")
        init = t.get("init")
        theories[t["name"]] = {"group": "induced", "exprs": list(t["exprs"]),
                               "init": joint_params(init) if isinstance(init, list) else init}
    if not theories:
        raise SystemExit(f"{path}: no theories")
    return theories


def load_panel(path: Path, firm_column: str, theories: dict[str, dict],
               vocab: Vocabulary) -> tuple[pd.DataFrame, Vocabulary]:
    """The scored rows (in_panel, folds 1-5, finite dF) with only the columns the theories read, and the vocabulary
    restricted to those columns (whole families, so window sizes and decays are unchanged). Fold 0 is not loaded."""
    exprs = [parse(s, vocab) for t in theories.values() for s in t["exprs"]]
    used = set().union(*(e.columns for e in exprs), *(vocab.families[f].members for e in exprs for f in e.families))
    names = set(pq.read_schema(path).names)
    keys = [firm_column, "fold", "dF"] + (["in_panel"] if "in_panel" in names else [])
    missing = [c for c in keys + sorted(used) if c not in names]
    if missing:
        raise SystemExit(f"{path}: {len(missing)} columns missing, e.g. {missing[:8]}")
    if "in_panel" not in names:
        print(f"note: {path} has no in_panel column; every row with folds 1-5 and finite dF is scored")
    df = pd.read_parquet(path, columns=keys + sorted(used), filters=[("fold", "in", [*SEARCH_FOLDS, SCORE_FOLD])])
    keep = np.isfinite(df["dF"].to_numpy(dtype=float, na_value=np.nan))
    if "in_panel" in df:
        keep &= df["in_panel"].fillna(False).to_numpy(dtype=bool)
    return df[keep].reset_index(drop=True), vocab.restrict(used)


def paired_json(theory: str, res: PairedResult) -> dict:
    return {"theory": theory, "vs": STICKY, "diff": res.diff, "ci": list(res.ci), "p": res.p,
            "n_draws": len(res.draws)}


def verdict(target_id: str, observed: float) -> dict:
    t = load_targets()[target_id]
    return {"observed": observed, "paper": t.value, "tol": t.tol, "pass": check(target_id, observed),
            "source": t.source}


def score_json(s: TheoryScore) -> dict:
    return {"name": s.name, "group": s.group, "r2": s.r2, "ci": list(s.ci), "params": s.params}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--panel", type=Path, required=True, help="completed panel parquet (stage 2 output)")
    ap.add_argument("--out", type=Path, required=True)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--published", action="store_true", help="the paper's ten induced theories (stage 3)")
    which.add_argument("--theories", type=Path, help="JSON list of induced theories (stage 7)")
    ap.add_argument("--firm-column", default="ticker", help="firm identifier for the bootstrap")
    ap.add_argument("--n-draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    theories = known_theories()
    induced = published_theories() if args.published else induced_theories(args.theories)
    if clash := theories.keys() & induced.keys():
        ap.error(f"induced theory names clash with the known theories: {sorted(clash)}")
    theories.update(induced)
    df, vocab = load_panel(args.panel, args.firm_column, theories, quarterly_vocabulary())
    frame = Frame(df, vocab, fill_missing=0.0)
    y, folds, firms = df["dF"].to_numpy(dtype=float), df["fold"].to_numpy(), df[args.firm_column].to_numpy()

    t0 = time.time()
    scores = score_theories(theories, frame, y, folds, firms, vocab, n_draws=args.n_draws, seed=args.seed)
    by_name = {s.name: s for s in scores}
    sticky = by_name[STICKY]
    best = max((s for s in scores if s.group == "induced"), key=lambda s: s.r2)
    paired = {"best_induced_vs_sticky": paired_json(
        best.name, paired_bootstrap(best, sticky, y, firms, n_draws=args.n_draws, seed=args.seed))}
    targets = {tid: verdict(tid, by_name[name].r2) for name, tid in R2_TARGETS.items() if name in by_name}
    if BAD_NEWS in by_name:
        gain = paired_bootstrap(by_name[BAD_NEWS], sticky, y, firms, n_draws=args.n_draws, seed=args.seed)
        paired["bad_news_sticky_vs_sticky"] = paired_json(BAD_NEWS, gain)
        targets[GAIN_TARGET] = verdict(GAIN_TARGET, gain.diff)

    args.out.mkdir(parents=True, exist_ok=True)
    write_figure11(scores, args.out / "figure11")
    te = sticky.test_rows
    report = {"panel": str(args.panel), "firm_column": args.firm_column, "n_rows": frame.n, "n_fold5": len(te),
              "n_fold5_firms": int(pd.unique(firms[te]).size), "n_draws": args.n_draws, "seed": args.seed,
              "theories": [score_json(s) for s in scores], "paired": paired, "targets": targets}
    text = json.dumps(report, indent=2, default=float)
    (args.out / "scores.json").write_text(text)

    print(f"{frame.n} rows, {len(te)} on fold 5 ({report['n_fold5_firms']} firms); scored in {time.time() - t0:.0f}s")
    print("\nfold-5 R2 vs forecast revision [95% firm-bootstrap CI]:")
    for s in sorted(scores, key=lambda s: s.r2, reverse=True):
        print(f"  {s.name:34s} {s.group:9s} {s.r2:7.4f}  [{s.ci[0]:7.4f}, {s.ci[1]:7.4f}]")
    for p in {p["theory"]: p for p in paired.values()}.values():
        print(f"\n{p['theory']} - sticky: {p['diff']:.4f} [{p['ci'][0]:.4f}, {p['ci'][1]:.4f}], p = {p['p']:.3g}")
    if targets:
        print("\ntargets (evals/paper_targets.yaml):")
        for tid, v in targets.items():
            print(f"  {tid:34s} ours {v['observed']:7.4f}  paper {v['paper']:.4f} ± {v['tol']:.4f}  "
                  f"{'pass' if v['pass'] else 'FAIL'}")
    print(f"\nwrote {args.out / 'figure11.png'}, figure11.json, scores.json")
    return json.loads(text)


if __name__ == "__main__":
    main()
