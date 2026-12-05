"""Train the random-forest bindability proxy p_bind (stage 5b; paper Appendix C.3, Tables A9-A10).

Reads the labels JSONL from scripts/label_fills.py, computes Table A9's fill features of every example (vocabulary:
the admitted columns in <labels>.vocab.json when present, as the search will use them; else the full Fig A8 list),
fits the sigmoid-calibrated forest on a seeded random split (`rf_gate.train_rf_gate`), pickles the gate to --out and
writes gate_report.json beside it: the fit and held-out report, counts by source, and the S2 checks (Table A10).

Example:
    .venv/bin/python scripts/train_gate.py --labels results/labels/labels.jsonl --out results/labels/gate.pkl
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from theory_induction.labels import genome_from_json
from theory_induction.rf_gate import FEATURE_NAMES, fill_features, train_rf_gate
from theory_induction.targets import check, load_targets
from theory_induction.vocab import Vocabulary, quarterly_vocabulary

S2 = {"S2_rf_auc": "heldout_auc", "S2_rf_accuracy": "heldout_accuracy"}


def labels_vocabulary(labels: Path) -> tuple[Vocabulary, str]:
    vocab = quarterly_vocabulary()
    side = labels.with_suffix(".vocab.json")
    if side.exists():
        return vocab.restrict(json.loads(side.read_text())["admitted"]), str(side)
    return vocab, "full Fig A8 vocabulary"


def verdict(target_id: str, observed: float | None) -> dict:
    t = load_targets()[target_id]
    return {"observed": observed, "paper": t.value, "tol": t.tol, "source": t.source,
            "pass": None if observed is None else check(target_id, observed)}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", type=Path, required=True, help="labels JSONL from scripts/label_fills.py")
    ap.add_argument("--out", type=Path, required=True, help="pickled gate (gate_report.json goes beside it)")
    ap.add_argument("--holdout", type=float, default=0.1, help="held-out share")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    vocab, vocab_from = labels_vocabulary(args.labels)
    rows = [json.loads(line) for line in args.labels.read_text().splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"{args.labels}: no examples")
    X = np.array([fill_features(genome_from_json(r["genome"]), vocab) for r in rows])
    y = np.array([int(r["label"]) for r in rows])
    gate, report = train_rf_gate(X, y, seed=args.seed, holdout=args.holdout)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    gate.save(args.out)

    by_source = Counter(r["source"] for r in rows)
    positives = Counter(r["source"] for r in rows if int(r["label"]) == 1)
    out = {"labels": str(args.labels), "vocabulary": vocab_from, "n_features": len(FEATURE_NAMES),
           "holdout": args.holdout, "seed": args.seed, "n_examples": len(rows),
           "by_source": {s: {"n": n, "positive": positives[s]} for s, n in sorted(by_source.items())},
           "report": report, "targets": {tid: verdict(tid, report[key]) for tid, key in S2.items()}}
    text = json.dumps(out, indent=2)
    (args.out.parent / "gate_report.json").write_text(text)

    print(f"{len(rows)} examples ({', '.join(f'{s} {n}' for s, n in sorted(by_source.items()))}); "
          f"positive rate {report['positive_rate']:.3f}; vocabulary: {vocab_from}")

    def fmt(v):
        return "n/a" if v is None else f"{v:.4f}"

    for name, part in (("train", "train"), ("held-out", "heldout")):
        print(f"{name:8s} n={report[f'n_{part}']:5d}  AUC {fmt(report[f'{part}_auc'])}  "
              f"accuracy {fmt(report[f'{part}_accuracy'])}")
    for tid, v in out["targets"].items():
        status = "n/a" if v["pass"] is None else "pass" if v["pass"] else "FAIL"
        print(f"  {tid:16s} ours {fmt(v['observed'])}  paper {v['paper']:.3f} ± {v['tol']:.3f}  {status}")
    print(f"wrote {args.out}, {args.out.parent / 'gate_report.json'}")
    return json.loads(text)


if __name__ == "__main__":
    main()
