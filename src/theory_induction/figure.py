"""Fold-5 theory scores and Figures 11-14 (paper Fig 11-14 and their notes, Fig 1, section 5.1, Table A17).

Fig 11 notes: each theory's outer coefficients and inner constants are fit on folds 1-4 and its R^2 on the forecast
revision is computed on fold 5; the 95% CI comes from a 200-draw bootstrap of fold-5 firms. Predictions stay fixed
in the bootstrap: only the rows scored are resampled. The dashed line is the five known theories in one regression
(Fig 1). Section 5.1 compares the best induced theory with sticky expectations by the difference in R^2, its 95% CI
and a p-value, from a paired bootstrap (the same firm resample applied to both theories).

Figures 12-14 combine theories into one regression (`union_theory`), fit the same way (folds 1-4 -> fold 5):
* Fig 12: marginal R^2 of each induced theory over the five known, and of each known theory over the other four,
  with a paired firm bootstrap of fold 5.
* Fig 13: correlation of the fold-5 predictions for every pair of known and every pair of induced theories.
* Fig 14 / Table A17: cumulative R^2 as theories are added, in publication order (known) or greedily (induced),
  inner constants refit jointly on folds 1-4 at every step; and the share of the gap from the five known theories
  to m-hat that the induced theories close (section 5.1, fn 29).
"""
from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox
from scipy.stats import norm

from .expr import Expr, parse
from .fit import (SCORE_FOLD, SEARCH_FOLDS, FitResult, cv_r2, design, eval_r2, firm_bootstrap, fit_inner,
                  joint_params, r2)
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


def write_figure11(scores: Sequence[TheoryScore], path: str | Path, paired: Mapping | None = None) -> dict:
    """`path`.png and `path`.json: one bar per known or induced theory, ascending by R^2, with 95% CI whiskers, the
    "combined" score as a dashed line and, with `paired` ({"theory", "vs", "diff", "ci", "p"}), the paired test
    bracketed (`figure11_figure`). Returns the JSON spec."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bars = sorted((s for s in scores if s.group != "combined"), key=lambda s: s.r2)
    combined = next((s for s in scores if s.group == "combined"), None)
    spec = {"bars": [{"name": s.name, "group": s.group, "r2": s.r2, "ci": list(s.ci), "params": s.params}
                     for s in bars],
            "five_known_combined": combined.r2 if combined else None}
    if paired is not None:
        spec["paired"] = dict(paired)
    path.with_suffix(".json").write_text(json.dumps(spec, indent=2, default=float))
    figure11_figure(spec["bars"], spec["five_known_combined"], paired).savefig(path.with_suffix(".png"), dpi=200)
    return spec


FIG11_LEGEND = {"known": "known theories", "induced": "our theories"}
FIG11_INK = "#333333"  # annotation text and the bracket
FIG11_WHISKER = "#7a7a7a"
FIG11_ROW_IN = 0.34  # inches per bar
FIG11_PLOT_IN = 4.4  # width of the plot area
FIG11_MAX_IN = 12.0


def p_text(p: float) -> str:
    """A p-value as Fig 11 prints it: two significant digits, "p < 0.001" below that."""
    if p < 0.001:
        return "p < 0.001"
    return "p = " + np.format_float_positional(p, precision=2, unique=False, fractional=False, trim="k")


def figure11_figure(bars: Sequence[Mapping], combined: float | None = None, paired: Mapping | None = None) -> Figure:
    """Fig 11 (p. 22) as horizontal bars; builds the figure and saves nothing.

    `bars`: {"name", "group" ("known"/"induced"), "r2", "ci"} as in figure11.json, drawn best on top with 95% CI
    whiskers; known names italic, induced names bold, as in the paper. `combined`: the five known theories in one
    regression, a labeled dashed line. `paired`: {"theory", "vs", "p", ...}, a bracket between the two bars labeled
    with the p-value. The width fits the longest name (up to FIG11_MAX_IN) and the height grows with the bars."""
    rows = sorted(bars, key=lambda b: b["r2"])  # bottom to top
    n = len(rows)
    pos = np.arange(n)
    r2s = np.array([b["r2"] for b in rows], dtype=float)
    lo = np.array([b["ci"][0] for b in rows], dtype=float)
    hi = np.array([b["ci"][1] for b in rows], dtype=float)
    height = max(2.0, FIG11_ROW_IN * n + 1.3)  # 1.3 in for the axis, its label and the five-known label
    pad = (max(n, (height - 1.3) / FIG11_ROW_IN) - n) / 2  # few bars keep their thickness in a taller plot
    fig = Figure(figsize=(8.0, height), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()

    ax.barh(pos, r2s, height=0.62, color=[COLORS[b["group"]] for b in rows], zorder=2)
    ax.hlines(pos, lo, hi, color=FIG11_WHISKER, linewidth=0.9, zorder=3)
    cap = 0.13
    ax.vlines(np.r_[lo, hi], np.r_[pos, pos] - cap, np.r_[pos, pos] + cap, color=FIG11_WHISKER, linewidth=0.9,
              zorder=3)
    ax.set_yticks(pos, [b["name"] for b in rows], fontsize=8.5)
    for t, b in zip(ax.get_yticklabels(), rows):
        if b["group"] == "known":
            t.set_fontstyle("italic")
        else:
            t.set_fontweight("bold")
    ax.tick_params(axis="y", length=0, pad=5)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_ylim(-0.6 - pad, n - 0.4 + pad)

    left = min(0.0, lo.min(initial=0.0), r2s.min(initial=0.0))
    right = max(hi.max(initial=0.0), r2s.max(initial=0.0), combined if combined is not None else 0.0)
    span = (right - left) or 1.0
    if left < 0:
        left -= 0.03 * span
        ax.axvline(0, color="#999999", linewidth=0.8, zorder=1)
    if combined is not None:
        ax.axvline(combined, color="#555555", linestyle="--", linewidth=1.1, zorder=1)
        ax.annotate("five known theories", (combined, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8.5, color=FIG11_INK,
                    annotation_clip=False)
    index = {b["name"]: i for i, b in enumerate(rows)}
    if paired is not None and paired["theory"] in index and paired["vs"] in index:
        i, j = sorted((index[paired["theory"]], index[paired["vs"]]))
        x = hi[i:j + 1].max() + 0.03 * span  # clear of every whisker the bracket spans
        tick = 0.015 * span
        if i < j:  # a theory against itself gets the label alone
            ax.plot([x - tick, x, x, x - tick], [i, i, j, j], color=FIG11_INK, linewidth=0.9, zorder=3,
                    solid_joinstyle="miter")
        ax.annotate(p_text(paired["p"]), (x, (i + j) / 2), xytext=(4, 0), textcoords="offset points", ha="left",
                    va="center", fontsize=8.5, color=FIG11_INK, annotation_clip=False)
        right = max(right, x)
    ax.set_xlim(left, right + 0.03 * span)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    ax.set_xlabel(YLABEL)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    renderer = fig.canvas.get_renderer()  # widen the canvas to the longest name; the plot keeps its width
    label_in = max((t.get_window_extent(renderer).width for t in ax.get_yticklabels()), default=0.0) / fig.dpi
    extra = 0.8 if paired is not None else 0.4  # the p-value can sit right of the axes
    fig.set_size_inches(min(FIG11_MAX_IN, label_in + FIG11_PLOT_IN + extra + 0.4), fig.get_figheight())

    groups = {b["group"] for b in rows}
    handles = [Patch(color=COLORS[g], label=label) for g, label in FIG11_LEGEND.items() if g in groups]
    if handles:
        _place_figure11_legend(fig, ax, handles, pos, np.minimum(lo, r2s), np.maximum(hi, r2s), combined)
    return fig


def _place_figure11_legend(fig: Figure, ax, handles: list, pos: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                           combined: float | None) -> None:
    """The legend in the first empty corner of the plot: just left of the five-known line, then the lower right;
    below the plot when neither lies inside the plot clear of every bar, whisker, line and annotation."""
    kw = {"fontsize": 8.5, "facecolor": "white", "edgecolor": "none", "framealpha": 1.0, "handlelength": 1.2}
    spots = ([{"loc": "lower right", "bbox_to_anchor": (combined, 0.0), "bbox_transform": ax.get_xaxis_transform()}]
             if combined is not None else []) + [{"loc": "lower right"}]
    for spot in spots:
        legend = ax.legend(handles=handles, **spot, **kw)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        box, plot = legend.get_window_extent(renderer), ax.bbox
        busy = [Bbox(ax.transData.transform([(min(a, 0.0), p - 0.31), (b, p + 0.31)])) for p, a, b in zip(pos, lo, hi)]
        busy += [line.get_window_extent(renderer) for line in ax.get_lines()]
        busy += [t.get_window_extent(renderer) for t in ax.texts]
        inside = box.x0 >= plot.x0 and box.x1 <= plot.x1 and box.y0 >= plot.y0 and box.y1 <= plot.y1
        if inside and not any(box.overlaps(b) for b in busy):
            return
        legend.remove()
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=8.5,
               handlelength=1.2)


# ------------------------------------------------------------ Figures 12-14


def _split_init(init: Mapping[str, float] | None, n: int) -> list[dict[str, float]]:
    """One starting-constant dict per expression of an n-expression theory: one expression keeps its plain dict;
    with several, `fit.joint_params` keys "e{j}:name" go to expression j (any other key is dropped, as fit_inner
    would ignore it)."""
    init = dict(init or {})
    if n == 1:
        return [init]
    out: list[dict[str, float]] = [{} for _ in range(n)]
    for key, v in init.items():
        m = re.fullmatch(r"e(\d+):(.+)", key)
        if m and int(m[1]) < n:
            out[int(m[1])][m[2]] = v
    return out


def union_theory(parts: Sequence[Mapping], group: str = "combined") -> dict:
    """One regression on every expression of `parts`, the way Fig 12 and Fig 14 combine theories.

    Expressions are concatenated in order and a repeated expression string enters once (diagnostic nests the FIRE
    term), with the starting constants of the part that brought it first. Starting constants are renamed to the
    union's joint keys "e{i}:name" (`fit.joint_params`, i = the expression's position in the union); a
    single-expression union keeps the plain dict. Fixed "params" are not carried: a union refits every inner constant.
    """
    exprs: list[str] = []
    inits: list[dict[str, float]] = []
    for part in parts:
        srcs = list(part["exprs"])
        for src, init in zip(srcs, _split_init(part.get("init"), len(srcs))):
            if src not in exprs:
                exprs.append(src)
                inits.append(init)
    return {"group": group, "exprs": exprs, "init": joint_params(inits)}


def _same_model(a: Mapping, b: Mapping) -> bool:
    """The same regression up to the order of its regressors: the same expressions, with the same starting constants."""
    def per_expr(t: Mapping) -> dict:
        return dict(zip(t["exprs"], _split_init(t["init"], len(t["exprs"]))))
    return per_expr(a) == per_expr(b)


@dataclass(frozen=True)
class MarginalScore:
    name: str
    group: str
    diff: float  # fold-5 R^2 with the theory minus without it
    ci: tuple[float, float]
    p: float


def marginal_r2s(known: Mapping[str, Mapping], induced: Mapping[str, Mapping], frame: Frame, y: np.ndarray,
                 folds: np.ndarray, firms: np.ndarray, vocab: Vocabulary, n_draws: int = 200,
                 seed: int = 0) -> list[MarginalScore]:
    """Fig 12: the marginal fold-5 R^2 of each theory with its 95% CI and p-value, known first, in input order.

    Induced theory: R^2(five known + theory) - R^2(five known). Known theory: R^2(all five) - R^2(the other four),
    the other four being the union of the other known theories' expressions, so rational (FIRE) gets 0: diagnostic
    nests it (Fig 12 notes). Each model is one regression, coefficients and inner constants fit on folds 1-4
    (`score_theories`); the difference is bootstrapped over fold-5 firms with the same resamples for both models
    (`paired_bootstrap`, same `seed`). A model with exactly the five known theories' terms is scored once, so a
    nested theory's marginal R^2 is exactly 0, not round-off.
    """
    if clash := known.keys() & induced.keys():
        raise ValueError(f"names are both known and induced: {sorted(clash)}")
    five_key = "five known"
    five = union_theory(list(known.values()))
    models = {five_key: five}
    rows = []  # (name, group, key of the model with the theory, key of the model without it)
    for name in known:
        models[f"five known - {name}"] = union_theory([t for n, t in known.items() if n != name])
        rows.append((name, "known", five_key, f"five known - {name}"))
    for name, t in induced.items():
        models[f"five known + {name}"] = union_theory([five, t])
        rows.append((name, "induced", f"five known + {name}", five_key))
    alias = {k: five_key if _same_model(m, five) else k for k, m in models.items()}
    todo = {k: m for k, m in models.items() if alias[k] == k}
    scores = {s.name: s for s in score_theories(todo, frame, y, folds, firms, vocab, n_draws=n_draws, seed=seed)}
    out = []
    for name, group, with_key, without_key in rows:
        res = paired_bootstrap(scores[alias[with_key]], scores[alias[without_key]], y, firms, n_draws=n_draws,
                               seed=seed)
        out.append(MarginalScore(name, group, res.diff, res.ci, res.p))
    return out


@dataclass(frozen=True)
class PathStep:
    name: str  # the theory added at this step
    r2: float  # fold-5 R^2 of the base and every theory added so far, in one regression
    params: dict[str, float]  # that regression's inner constants, fit on folds 1-4 (union_theory's joint keys)
    criterion: float | None = None  # the greedy criterion's value on folds 1-4 when the theory was chosen


GREEDY_CRITERIA = ("cv", "in_sample")


def _rows(y: np.ndarray, folds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit rows (folds 1-4) and scored rows (fold 5) with a finite target, as in `fit.eval_r2`."""
    ok = np.isfinite(y)
    return np.flatnonzero(np.isin(folds, SEARCH_FOLDS) & ok), np.flatnonzero((folds == SCORE_FOLD) & ok)


def _fit_union(theory: Mapping, frame: Frame, y: np.ndarray, train: np.ndarray,
               vocab: Vocabulary) -> tuple[list[Expr], FitResult]:
    """The fit `fit.eval_r2` makes: every inner constant and coefficient on the fold 1-4 rows, from the union's init."""
    exprs = [parse(s, vocab) for s in theory["exprs"]]
    return exprs, fit_inner(exprs, frame, y, train, mode="final", init=theory["init"])


def _fold5_r2(exprs: Sequence[Expr], fit: FitResult, frame: Frame, y: np.ndarray, test: np.ndarray) -> float:
    return r2(y[test], fit.intercept + design(exprs, frame.take(test), fit.params) @ fit.coefs)


def cumulative_path(theories: Mapping[str, Mapping], frame: Frame, y: np.ndarray, folds: np.ndarray,
                    vocab: Vocabulary, base: Sequence[Mapping] = ()) -> list[PathStep]:
    """Fig 14's known line: `theories` added in the given order; each step is one regression on `base` and every
    theory added so far, inner constants refit jointly on folds 1-4, scored on fold 5."""
    y, folds = np.asarray(y, dtype=float), np.asarray(folds)
    train, test = _rows(y, folds)
    parts, steps = list(base), []
    for name, t in theories.items():
        parts.append(t)
        exprs, fit = _fit_union(union_theory(parts), frame, y, train, vocab)
        steps.append(PathStep(name, _fold5_r2(exprs, fit, frame, y, test), fit.params))
    return steps


def greedy_path(base: Sequence[Mapping], candidates: Mapping[str, Mapping], frame: Frame, y: np.ndarray,
                folds: np.ndarray, vocab: Vocabulary, criterion: str,
                log: Callable[[str], None] | None = None) -> list[PathStep]:
    """Fig 14 / Table A17: add every candidate, one per step, each time the one that maximizes `criterion` for the
    regression on `base`, the theories chosen so far and the candidate (`union_theory`), all inner constants refit
    jointly on folds 1-4 from the union's starting constants.

    criterion "in_sample": the in-sample R^2 on folds 1-4 ("on known", with the five known theories as `base`);
    "cv": the pooled out-of-fold R^2 within folds 1-4 with those constants fixed (`fit.cv_r2`; "alone", empty base).
    Each step's `r2` is the chosen regression's fold-5 R^2 from that same fit, i.e. `fit.eval_r2` of the union.
    Cost: n(n+1)/2 joint fits for n candidates, growing with the union.
    """
    if criterion not in GREEDY_CRITERIA:
        raise ValueError(f"criterion {criterion!r} is not one of {GREEDY_CRITERIA}")
    y, folds = np.asarray(y, dtype=float), np.asarray(folds)
    train, test = _rows(y, folds)
    picks: list[Mapping] = []
    remaining = dict(candidates)
    steps = []
    while remaining:
        t0 = time.time()
        best = None
        for name, cand in remaining.items():
            exprs, fit = _fit_union(union_theory([*base, *picks, cand]), frame, y, train, vocab)
            crit = fit.r2 if criterion == "in_sample" else cv_r2(exprs, frame, y, folds, fit.params,
                                                                 X=fit.extras["X"])
            if best is None or crit > best[0]:
                best = (crit, name, exprs, fit)
        crit, name, exprs, fit = best
        picks.append(remaining.pop(name))
        steps.append(PathStep(name, _fold5_r2(exprs, fit, frame, y, test), fit.params, crit))
        if log:
            log(f"greedy {criterion} step {len(steps)}: + {name} ({criterion} R^2 {crit:.4f}, fold-5 R^2 "
                f"{steps[-1].r2:.4f}; {len(remaining) + 1} fits in {time.time() - t0:.0f}s)")
    return steps


def pairwise_correlations(scores: Sequence[TheoryScore]) -> list[tuple[str, str, float]]:
    """Fig 13: the correlation of the fold-5 predictions of every pair of theories, as (name_i, name_j, corr) for
    i < j in input order; NaN when a prediction is constant (a zero fitted coefficient)."""
    for s in scores[1:]:
        if not np.array_equal(s.test_rows, scores[0].test_rows):
            raise ValueError(f"{s.name} and {scores[0].name} were scored on different rows")

    def corr(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.corrcoef(a, b)[0, 1]) if np.ptp(a) > 0 and np.ptp(b) > 0 else float("nan")

    return [(a.name, b.name, corr(a.pred, b.pred)) for a, b in combinations(scores, 2)]


def gap_closed(r2_theories: float, r2_known: float, r2_mhat: float) -> float:
    """Section 5.1: the share of the gap from the five known theories to m-hat that `r2_theories` closes,
    (R^2(theories) - R^2(known)) / (R^2(m-hat) - R^2(known)); NaN when there is no gap."""
    gap = r2_mhat - r2_known
    return float((r2_theories - r2_known) / gap) if gap != 0 else float("nan")


def mhat_r2(mhat: np.ndarray, y: np.ndarray, folds: np.ndarray) -> float:
    """m-hat's fold-5 R^2 (section 5.1, fn 29): one linear regression of the forecast revision on m-hat with an
    intercept, fit on folds 1-4, on rows with a finite m-hat and target. NaN when either side has no rows."""
    m, y, folds = np.asarray(mhat, dtype=float), np.asarray(y, dtype=float), np.asarray(folds)
    ok = np.isfinite(m) & np.isfinite(y)
    tr, te = ok & np.isin(folds, SEARCH_FOLDS), ok & (folds == SCORE_FOLD)
    if tr.sum() < 2 or not te.any():
        return float("nan")
    b = np.polyfit(m[tr], y[tr], 1)
    return r2(y[te], np.polyval(b, m[te]))


def _finite_or_none(v: float | None) -> float | None:
    return float(v) if v is not None and np.isfinite(v) else None


def _style(ax) -> None:
    ax.grid(color="#e5e5e5", linewidth=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)


def write_figure12(marginals: Sequence[MarginalScore], path: str | Path) -> dict:
    """`path`.png and `path`.json: Fig 12, one horizontal bar per theory (descending marginal R^2) with its paired
    95% CI, known black and induced orange. The JSON counts the theories whose CI lies above 0 (T6)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(marginals, key=lambda m: m.diff, reverse=True)
    spec = {"marginal": [{"name": m.name, "group": m.group, "diff": m.diff, "ci": list(m.ci), "p": m.p}
                         for m in rows],
            "induced_positive": int(sum(m.ci[0] > 0 for m in rows if m.group == "induced")),
            "known_positive": int(sum(m.ci[0] > 0 for m in rows if m.group == "known"))}
    path.with_suffix(".json").write_text(json.dumps(spec, indent=2, default=float))

    fig = Figure(figsize=(6.4, max(3.0, 0.32 * len(rows) + 1.3)), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    pos = np.arange(len(rows))[::-1]  # largest on top
    ax.barh(pos, [m.diff for m in rows], height=0.65, color=[COLORS[m.group] for m in rows], zorder=2)
    ax.hlines(pos, [m.ci[0] for m in rows], [m.ci[1] for m in rows], color="#7a7a7a", linewidth=1.4, zorder=3)
    ax.axvline(0, color="#999999", linewidth=0.8, zorder=1)
    ax.set_yticks(pos, [m.name for m in rows])
    ax.set_xlabel("Marginal R² for forecast revision (fold 5)")
    _style(ax)
    ax.grid(axis="y", visible=False)
    labels = {"known": "known, over the other four", "induced": "induced, over the five known"}
    ax.legend(handles=[Patch(color=COLORS[g], label=labels[g]) for g in labels if any(m.group == g for m in rows)],
              loc="lower right", facecolor="white", edgecolor="none", framealpha=1.0)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    return spec


def write_figure13(pairs: Mapping[str, Sequence[tuple[str, str, float]]], path: str | Path) -> dict:
    """`path`.png and `path`.json: Fig 13, the pairwise correlations of fold-5 predictions within each group as dots,
    with the group mean (over finite correlations; null without any) as a line (T7)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = {}
    for g, ps in pairs.items():
        vals = [c for _, _, c in ps if np.isfinite(c)]
        spec[g] = {"pairs": [[a, b, _finite_or_none(c)] for a, b, c in ps],
                   "mean": float(np.mean(vals)) if vals else None}
    path.with_suffix(".json").write_text(json.dumps(spec, indent=2, default=float))

    fig = Figure(figsize=(4.8, 4.4), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    rng = np.random.default_rng(0)  # fixed jitter, so reruns draw the same picture
    for x, (g, s) in enumerate(spec.items()):
        vals = np.array([c for _, _, c in s["pairs"] if c is not None])
        color = COLORS.get(g, "#555555")
        ax.scatter(x + rng.uniform(-0.15, 0.15, len(vals)), vals, s=30, color=color, alpha=0.8,
                   edgecolors="white", linewidths=0.6, zorder=3)
        if s["mean"] is not None:
            ax.hlines(s["mean"], x - 0.3, x + 0.3, color=color, linewidth=2.2, zorder=4)
            ax.annotate(f"mean {s['mean']:.2f}", (x + 0.32, s["mean"]), va="center", fontsize=8, color="#333333")
    ax.set_xticks(range(len(spec)), [f"{g}\n({len(s['pairs'])} pairs)" for g, s in spec.items()])
    ax.set_xlim(-0.6, len(spec) - 0.1)
    ax.axhline(0, color="#999999", linewidth=0.8, zorder=1)
    ax.set_ylabel("Correlation of fold-5 predictions")
    _style(ax)
    ax.grid(axis="x", visible=False)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    return spec


FIG14_LINES = {  # key: (label, color group, line style, marker, name labels above (+1) or below (-1) the points)
    "known_in_publication_order": ("known theories, publication order", "known", "-", "o", -1),
    "on_known": ("induced theories, on top of the five known", "induced", "-", "s", -1),
    "alone": ("induced theories, alone", "induced", "--", "o", 1),
}


def write_figure14(paths: Mapping[str, Sequence[PathStep]], five_known: float, mhat: float | None,
                   gap: float | None, path: str | Path) -> dict:
    """`path`.png and `path`.json: Fig 14, cumulative fold-5 R^2 as theories are added (`paths` keyed as in
    FIG14_LINES), dotted lines for the five known theories and m-hat (when known), and the share of the gap closed
    (T5; null without m-hat)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    spec: dict = {k: [{"name": s.name, "r2": s.r2, "criterion": s.criterion, "params": s.params} for s in steps]
                  for k, steps in paths.items()}
    spec.update({"five_known": five_known, "mhat_r2": _finite_or_none(mhat), "gap_closed": _finite_or_none(gap)})
    path.with_suffix(".json").write_text(json.dumps(spec, indent=2, default=float))

    n = max((len(s) for s in paths.values()), default=1)
    fig = Figure(figsize=(max(6.4, 0.75 * n + 2.5), 5.6), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    for k, steps in paths.items():
        label, g, ls, marker, side = FIG14_LINES[k]
        x = np.arange(1, len(steps) + 1)
        ax.plot(x, [s.r2 for s in steps], color=COLORS[g], linestyle=ls, marker=marker, markersize=5,
                linewidth=1.8, label=label, zorder=3)
        for xi, s in zip(x, steps):  # the theory each step adds
            ax.annotate(s.name, (xi, s.r2), xytext=(3, 5 * side), textcoords="offset points", fontsize=6,
                        rotation=25 * side, rotation_mode="anchor", va="bottom" if side > 0 else "top",
                        color="#333333")
    ax.axhline(five_known, color="black", linestyle=":", linewidth=1.2,
               label=f"five known theories ({five_known:.3f})")
    if spec["mhat_r2"] is not None:
        ax.axhline(mhat, color="#555555", linestyle=":", linewidth=1.6, label=f"m̂ ({mhat:.3f})")
    ax.set_xticks(range(1, n + 1))
    ax.set_xlim(0.6, n + 1.2)
    ax.margins(y=0.15)
    ax.set_xlabel("Theories added")
    ax.set_ylabel(YLABEL)
    _style(ax)
    fig.legend(loc="outside lower center", ncol=2, fontsize=8, frameon=False)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    return spec
