"""Fold-5 theory scores and Figure 11 (paper Fig 11 and its notes, Fig 1, section 5.1).

Fig 11 notes: each theory's outer coefficients and inner constants are fit on folds 1-4 and its R^2 on the forecast
revision is computed on fold 5; the 95% CI comes from a 200-draw bootstrap of fold-5 firms. Predictions stay fixed
in the bootstrap: only the rows scored are resampled. The dashed line is the five known theories in one regression
(Fig 1). Section 5.1 compares the best induced theory with sticky expectations by the difference in R^2, its 95% CI
and a p-value, from a paired bootstrap (the same firm resample applied to both theories).
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import norm

from .expr import parse
from .fit import eval_r2, firm_bootstrap, r2
from .frame import Frame
from .vocab import Vocabulary

GROUPS = ("known", "induced", "combined")
COLORS = {"known": "black", "induced": "#e8820c"}  # Fig 11: black = known, orange = induced
YLABEL = "R² for forecast revision"


@dataclass(frozen=True)
class TheoryScore:
    name: str
    group: str
    r2: float
    ci: tuple[float, float]
    params: dict[str, float]
    test_rows: np.ndarray  # fold-5 row positions in the frame
    pred: np.ndarray  # fold-5 predictions on test_rows


@dataclass(frozen=True)
class PairedResult:
    diff: float
    ci: tuple[float, float]
    p: float
    draws: np.ndarray


def score_theories(theories: Mapping[str, Mapping], frame: Frame, y: np.ndarray, folds: np.ndarray,
                   firms: np.ndarray, vocab: Vocabulary, n_draws: int = 200, seed: int = 0) -> list[TheoryScore]:
    """Fold-5 R^2 of each theory (everything fit on folds 1-4) with its 95% firm-bootstrap CI, in input order.

    `theories` maps a display name to {"group", "exprs", "init" (optional starting inner constants),
    "params" (optional fixed inner constants)}. Every theory's CI uses the same `seed`, hence the same resamples.
    """
    y, firms = np.asarray(y, dtype=float), np.asarray(firms)
    out = []
    for name, t in theories.items():
        if t["group"] not in GROUPS:
            raise ValueError(f"{name}: group {t['group']!r} is not one of {GROUPS}")
        exprs = [parse(s, vocab) for s in t["exprs"]]
        fit = eval_r2(exprs, frame, y, folds, init=t.get("init"), params=t.get("params"))
        te, pred = fit.extras["test_rows"], fit.extras["test_pred"]
        yt = y[te]
        ci = firm_bootstrap(lambda idx: r2(yt[idx], pred[idx]), firms[te], n_draws=n_draws, seed=seed)
        out.append(TheoryScore(name, t["group"], fit.r2, ci, fit.params, te, pred))
    return out


def paired_bootstrap(a: TheoryScore, b: TheoryScore, y: np.ndarray, firms: np.ndarray, n_draws: int = 200,
                     seed: int = 0) -> PairedResult:
    """R^2(a) - R^2(b) on their shared fold-5 rows: percentile 95% CI over firm resamples applied to both, and
    p = 2(1 - Phi(|diff| / sd(draws))) (normal approximation; 1.0 when the draws do not vary)."""
    if not np.array_equal(a.test_rows, b.test_rows):
        raise ValueError(f"{a.name} and {b.name} were scored on different rows")
    te = a.test_rows
    yt = np.asarray(y, dtype=float)[te]
    draws: list[float] = []

    def diff_on(idx: np.ndarray) -> float:
        draws.append(r2(yt[idx], a.pred[idx]) - r2(yt[idx], b.pred[idx]))
        return draws[-1]

    lo, hi = firm_bootstrap(diff_on, np.asarray(firms)[te], n_draws=n_draws, seed=seed)
    d = np.asarray(draws)
    diff = a.r2 - b.r2
    sd = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0
    p = float(2 * norm.sf(abs(diff) / sd)) if sd > 0 else 1.0
    return PairedResult(float(diff), (lo, hi), p, d)


def write_figure11(scores: Sequence[TheoryScore], path: str | Path) -> dict:
    """`path`.png and `path`.json: one bar per known or induced theory, ascending by R^2, with 95% CI whiskers, and
    the "combined" score as a dashed horizontal line. Returns the JSON spec."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bars = sorted((s for s in scores if s.group != "combined"), key=lambda s: s.r2)
    combined = next((s for s in scores if s.group == "combined"), None)
    spec = {"bars": [{"name": s.name, "group": s.group, "r2": s.r2, "ci": list(s.ci), "params": s.params}
                     for s in bars],
            "five_known_combined": combined.r2 if combined else None}
    path.with_suffix(".json").write_text(json.dumps(spec, indent=2, default=float))

    fig = Figure(figsize=(max(6.0, 0.55 * len(bars) + 2.0), 4.8), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    x = np.arange(len(bars))
    ax.bar(x, [s.r2 for s in bars], width=0.7, color=[COLORS[s.group] for s in bars], zorder=2)
    ax.vlines(x, [s.ci[0] for s in bars], [s.ci[1] for s in bars], color="#7a7a7a", linewidth=1.4, zorder=3)
    handles = [Patch(color=COLORS[g], label=g) for g in ("known", "induced") if any(s.group == g for s in bars)]
    if combined:
        ax.axhline(combined.r2, color="#555555", linestyle="--", linewidth=1.2, zorder=1)
        handles.append(Line2D([], [], color="#555555", linestyle="--", label=f"{combined.name} (combined)"))
    ax.set_xticks(x, [s.name for s in bars], rotation=45, ha="right")
    ax.set_ylabel(YLABEL)
    ax.axhline(0, color="#999999", linewidth=0.8, zorder=1)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=handles, loc="upper left", facecolor="white", edgecolor="none", framealpha=1.0)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    return spec
