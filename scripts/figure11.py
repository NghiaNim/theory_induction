"""Score theories on fold 5 of the completed panel and draw Figures 11-14 (pipeline stages 3 and 7).

Scores the five known theories (Table A3), their combination, and either the paper's ten induced theories
(--published: inner constants refit on folds 1-4 from the Table A16 values) or the induced theories in a JSON list
of {"name", "exprs", "init"} (--theories). Rows: in_panel, folds 1-5, finite dF; missing inputs zero-filled (Table
A4). Writes figure11.png/json and scores.json (R^2, CI and params of each theory, the paired test of the best
induced theory vs sticky, and targets.check verdicts where a fold-5 target exists) to --out, then Figures 12-14
(figure12/13/14.png/json: marginal R^2 over the known theories, pairwise correlations of predictions, cumulative R^2
paths and the share of the known-to-m-hat gap closed, which needs an `mhat` column) and rewrites scores.json with
the T5-T7 and K5 verdicts. The greedy paths of Fig 14 refit n(n+1)/2 joint models each: the slow part.
--redraw DIR re-renders only DIR/figure11.png from DIR/figure11.json (and the paired test in DIR/scores.json), with
no panel: for finished runs after a change to the figure's look.

Example:
    .venv/bin/python scripts/figure11.py --panel PANEL.parquet --out results/figures --published
    .venv/bin/python scripts/figure11.py --panel PANEL.parquet --out results/figures --theories induced.json
    .venv/bin/python scripts/figure11.py --redraw results/figures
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
from theory_induction.figure import (PairedResult, TheoryScore, cumulative_path, figure11_figure, gap_closed,
                                     greedy_path, marginal_r2s, mhat_r2, paired_bootstrap, pairwise_correlations,
                                     score_theories, write_figure11, write_figure12, write_figure13, write_figure14)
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
# Fig 14's known line: adaptive, rational (FIRE), sticky, constant gain, diagnostic.
PUBLICATION_ORDER = ("adaptive", "fire", "sticky", "constant_gain", "diagnostic")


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
    """The scored rows (in_panel, folds 1-5, finite dF) with only the columns the theories read (plus `mhat` when the
    panel has it, for Fig 14's gap), and the vocabulary restricted to those columns (whole families, so window sizes
    and decays are unchanged). Fold 0 is not loaded."""
    exprs = [parse(s, vocab) for t in theories.values() for s in t["exprs"]]
    used = set().union(*(e.columns for e in exprs), *(vocab.families[f].members for e in exprs for f in e.families))
    names = set(pq.read_schema(path).names)
    keys = [firm_column, "fold", "dF"] + (["in_panel"] if "in_panel" in names else [])
    missing = [c for c in keys + sorted(used) if c not in names]
    if missing:
        raise SystemExit(f"{path}: {len(missing)} columns missing, e.g. {missing[:8]}")
    if "in_panel" not in names:
        print(f"note: {path} has no in_panel column; every row with folds 1-5 and finite dF is scored")
    if "mhat" in names:
        keys.append("mhat")
    else:
        print(f"note: {path} has no mhat column; Figure 14 is drawn without m-hat and the gap closed (T5) is skipped")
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
    ap.add_argument("--panel", type=Path, help="completed panel parquet (stage 2 output); required unless --redraw")
    ap.add_argument("--out", type=Path, help="required unless --redraw")
    which = ap.add_mutually_exclusive_group()  # one of them is required unless --redraw
    which.add_argument("--published", action="store_true", help="the paper's ten induced theories (stage 3)")
    which.add_argument("--theories", type=Path, help="JSON list of induced theories (stage 7)")
    ap.add_argument("--redraw", type=Path, metavar="DIR",
                    help="only re-render DIR/figure11.png from DIR/figure11.json (+ DIR/scores.json); no panel")
    ap.add_argument("--firm-column", default="ticker", help="firm identifier for the bootstrap")
    ap.add_argument("--n-draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.redraw is not None:
        return redraw(args.redraw)
    missing = [flag for flag, v in (("--panel", args.panel), ("--out", args.out)) if v is None]
    if not (args.published or args.theories):
        missing.append("one of --published/--theories")
    if missing:
        ap.error(f"required without --redraw: {', '.join(missing)}")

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
    write_figure11(scores, args.out / "figure11", paired=paired["best_induced_vs_sticky"])
    te = sticky.test_rows
    seconds = {"figure11": round(time.time() - t0, 1)}
    report = {"panel": str(args.panel), "firm_column": args.firm_column, "n_rows": frame.n, "n_fold5": len(te),
              "n_fold5_firms": int(pd.unique(firms[te]).size), "n_draws": args.n_draws, "seed": args.seed,
              "theories": [score_json(s) for s in scores], "paired": paired, "targets": targets, "seconds": seconds}
    write_report(args.out, report)  # Figure 11 survives if Figures 12-14 do not finish

    print(f"{frame.n} rows, {len(te)} on fold 5 ({report['n_fold5_firms']} firms); "
          f"scored in {seconds['figure11']:.0f}s")
    print("\nfold-5 R2 vs forecast revision [95% firm-bootstrap CI]:")
    for s in sorted(scores, key=lambda s: s.r2, reverse=True):
        print(f"  {s.name:34s} {s.group:9s} {s.r2:7.4f}  [{s.ci[0]:7.4f}, {s.ci[1]:7.4f}]")
    for p in {p["theory"]: p for p in paired.values()}.values():
        print(f"\n{p['theory']} - sticky: {p['diff']:.4f} [{p['ci'][0]:.4f}, {p['ci'][1]:.4f}], p = {p['p']:.3g}",
              flush=True)

    known = {n: t for n, t in theories.items() if t["group"] == "known"}
    targets.update(figures_12_to_14(args, known, induced, theories[COMBINED], by_name, df, frame, y, folds, firms,
                                    vocab, seconds))
    write_report(args.out, report)

    print("\ntargets (evals/paper_targets.yaml):")
    for tid, v in targets.items():
        print(f"  {tid:34s} ours {v['observed']:7.4f}  paper {v['paper']:.4f} ± {v['tol']:.4f}  "
              f"{'pass' if v['pass'] else 'FAIL'}")
    print(f"\nwrote figure11-14 .png/.json and scores.json to {args.out}")
    return json.loads((args.out / "scores.json").read_text())


def write_report(out: Path, report: dict) -> None:
    (out / "scores.json").write_text(json.dumps(report, indent=2, default=float))


def redraw(out: Path) -> dict:
    """Rewrite only `out`/figure11.png from `out`/figure11.json, with the best-induced-vs-sticky test from
    `out`/scores.json when that file has one (else the one figure11.json keeps). Returns the figure11.json spec."""
    spec = json.loads((out / "figure11.json").read_text())
    paired = spec.get("paired")
    if (out / "scores.json").exists():
        paired = json.loads((out / "scores.json").read_text()).get("paired", {}).get("best_induced_vs_sticky", paired)
    figure11_figure(spec["bars"], spec.get("five_known_combined"), paired).savefig(out / "figure11.png", dpi=200)
    print(f"redrew {out / 'figure11.png'} ({len(spec['bars'])} bars"
          + (f"; {paired['theory']} vs {paired['vs']}, p = {paired['p']:.3g}" if paired else "") + ")")
    return spec


def figures_12_to_14(args: argparse.Namespace, known: dict[str, dict], induced: dict[str, dict], combined: dict,
                     by_name: dict[str, TheoryScore], df: pd.DataFrame, frame: Frame, y: np.ndarray,
                     folds: np.ndarray, firms: np.ndarray, vocab: Vocabulary, seconds: dict) -> dict[str, dict]:
    """Figures 12-14 (section 5.1, Table A17) from the same panel; returns the T5-T7 and K5 verdicts. Fills `seconds`
    with each figure's wall time."""
    out, targets = args.out, {}

    t0 = time.time()
    marginal = marginal_r2s(known, induced, frame, y, folds, firms, vocab, n_draws=args.n_draws, seed=args.seed)
    fig12 = write_figure12(marginal, out / "figure12")
    seconds["figure12"] = round(time.time() - t0, 1)
    targets["T6_induced_positive_marginal"] = verdict("T6_induced_positive_marginal", fig12["induced_positive"])
    print(f"\nFigure 12, marginal fold-5 R2 (known over the other four, induced over the five known) "
          f"[95% paired CI], {seconds['figure12']:.0f}s:")
    for m in sorted(marginal, key=lambda m: m.diff, reverse=True):
        print(f"  {m.name:34s} {m.group:9s} {m.diff:7.4f}  [{m.ci[0]:7.4f}, {m.ci[1]:7.4f}]  p = {m.p:.3g}")
    print(f"  CI above 0: {fig12['induced_positive']} of {len(induced)} induced, "
          f"{fig12['known_positive']} of {len(known)} known", flush=True)

    fig13 = write_figure13({"known": pairwise_correlations([by_name[n] for n in known]),
                            "induced": pairwise_correlations([by_name[n] for n in induced])}, out / "figure13")
    print("\nFigure 13, correlation of fold-5 predictions within each group:")
    for g, tid in (("known", "T7_corr_known"), ("induced", "T7_corr_induced")):
        vals = [c for _, _, c in fig13[g]["pairs"] if c is not None]
        if fig13[g]["mean"] is None:
            print(f"  {g:9s} {len(fig13[g]['pairs'])} pairs, no finite correlation: {tid} skipped")
            continue
        targets[tid] = verdict(tid, fig13[g]["mean"])
        print(f"  {g:9s} {len(fig13[g]['pairs']):3d} pairs  mean {fig13[g]['mean']:7.4f}  "
              f"range [{min(vals):7.4f}, {max(vals):7.4f}]", flush=True)

    def say(line: str) -> None:  # greedy progress, flushed so a batch log shows it while the paths run
        print(f"  {line}", flush=True)

    t0 = time.time()
    print(f"\nFigure 14, cumulative fold-5 R2 (greedy paths: 2 x {len(induced) * (len(induced) + 1) // 2} joint "
          f"fits):", flush=True)
    paths = {"known_in_publication_order": cumulative_path({display(k): known[display(k)] for k in PUBLICATION_ORDER},
                                                           frame, y, folds, vocab),
             "on_known": greedy_path([combined], induced, frame, y, folds, vocab, criterion="in_sample", log=say),
             "alone": greedy_path([], induced, frame, y, folds, vocab, criterion="cv", log=say)}
    five = by_name[COMBINED].r2
    mhat = mhat_r2(df["mhat"].to_numpy(dtype=float, na_value=np.nan), y, folds) if "mhat" in df else None
    gap = gap_closed(paths["alone"][-1].r2, five, mhat) if mhat is not None and np.isfinite(mhat) else None
    write_figure14(paths, five, mhat, gap, out / "figure14")
    seconds["figure14"] = round(time.time() - t0, 1)
    known_path, alone = paths["known_in_publication_order"], paths["alone"]
    targets["K5_adaptive_plus_rational"] = verdict("K5_adaptive_plus_rational", known_path[1].r2)
    targets["K5_plus_sticky"] = verdict("K5_plus_sticky", known_path[2].r2)
    if len(alone) >= 2:
        targets["T5_best_two"] = verdict("T5_best_two", alone[1].r2)
    targets["T5_all_ten"] = verdict("T5_all_ten", alone[-1].r2)  # all induced theories, however many
    if gap is not None:
        targets["T5_gap_closed"] = verdict("T5_gap_closed", gap)
    print(f"  ({seconds['figure14']:.0f}s)")
    for key, steps in paths.items():
        print(f"  {key}:")
        for i, s in enumerate(steps, 1):
            print(f"    {i:2d}. + {s.name:34s} {s.r2:7.4f}")
    print(f"  five known {five:.4f}; m-hat " + (f"{mhat:.4f}" if mhat is not None else "n/a (no mhat column)")
          + "; gap closed by all induced alone " + (f"{gap:.3f}" if gap is not None else "n/a"), flush=True)
    return targets


if __name__ == "__main__":
    main()
