"""The quarterly-context column vocabulary and aggregator families (paper Fig A8, Tables A4-A5).

Fig A8 is the full allow-list (765 columns, 89 families). On real data a missing-data screen (non-missing on at
least half of the evaluation sample) shrinks it to the paper's 521 admitted columns and 74 families.

Naming: ``b<N>qtr``/``b<N>yr``/``b<N>mo`` is the information age; q1/q2/q3/y1/y2 the forecast horizon; ``_aq_``
columns are fixed-target monthly snapshots counted back from the quarterly anchor (the F_{t-1} snapshot).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Literal

ROLES = (
    "consensus_level", "consensus_revision", "analyst_count", "dispersion", "eps_level",
    "forecast_error", "ml_estimate", "price", "return", "theory_revision",
)
UNITS = ("eps", "count", "price", "return")
THEORY_NAMES = ("adaptive", "fire", "sticky", "diagnostic", "constant_gain")
AQ_HORIZONS = ("q1", "q2", "q3", "y1", "y2")
DISPERSION_STATS = ("stdev", "range", "meanmed")
COUNT_STATS = ("numest", "numup", "numdown")

FamilyKind = Literal["lag", "horizon", "machine"]


@dataclass(frozen=True)
class Column:
    name: str
    role: str
    unit: str
    lag: int
    lag_unit: str  # "mo" | "qtr" | "yr"
    horizon: str = ""


@dataclass(frozen=True)
class Family:
    name: str
    members: tuple[str, ...]
    kind: FamilyKind


@dataclass(frozen=True)
class Vocabulary:
    columns: dict[str, Column]
    families: dict[str, Family]

    def restrict(self, admitted: Iterable[str]) -> "Vocabulary":
        """Keep only `admitted` columns; families drop missing members (order kept) and vanish below 2."""
        keep = set(admitted)
        cols = {n: c for n, c in self.columns.items() if n in keep}
        fams = {}
        for name, f in self.families.items():
            members = tuple(m for m in f.members if m in keep)
            if len(members) >= 2:
                fams[name] = Family(name, members, f.kind)
        return Vocabulary(cols, fams)


def admitted_columns(df, vocab: Vocabulary, min_share: float = 0.5, rows=None) -> list[str]:
    """Table A4's screen: a column enters if it is non-missing on at least `min_share` of the evaluation rows."""
    sample = df if rows is None else df.iloc[rows]
    present = [c for c in vocab.columns if c in sample.columns]
    share = sample[present].notna().mean()
    return [c for c in present if share[c] >= min_share]


def _columns() -> list[Column]:
    cols: list[Column] = []
    add = cols.append
    for h in (1, 2, 3):
        for n in range(1, 13):
            add(Column(f"Fq{h}_b{n}qtr", "consensus_level", "eps", n, "qtr", f"q{h}"))
    for h in (1, 2):
        for n in range(1, 9):
            add(Column(f"Fy{h}_b{n}yr", "consensus_level", "eps", n, "yr", f"y{h}"))
    for hz in AQ_HORIZONS:
        for n in range(13):
            add(Column(f"F_aq_{hz}_b{n}mo", "consensus_level", "eps", n, "mo", hz))
    for hz in AQ_HORIZONS:
        for n in range(12):
            add(Column(f"drev_aq_{hz}_b{n}mo", "consensus_revision", "eps", n, "mo", hz))
    for n in range(1, 13):
        add(Column(f"forecast_revision_q_b{n}qtr", "consensus_revision", "eps", n, "qtr", "q1"))
    for n in range(1, 9):
        add(Column(f"forecast_revision_y_b{n}yr", "consensus_revision", "eps", n, "yr", "y1"))
    for stat in DISPERSION_STATS + COUNT_STATS:
        role, unit = ("dispersion", "eps") if stat in DISPERSION_STATS else ("analyst_count", "count")
        for hz in AQ_HORIZONS:
            for n in range(13):
                add(Column(f"{stat}_aq_{hz}_b{n}mo", role, unit, n, "mo", hz))
    for n in range(13):
        add(Column(f"EPS_quarter_b{n}qtr", "eps_level", "eps", n, "qtr"))
    for n in range(1, 9):
        add(Column(f"EPS_quarter_b{n}yr", "eps_level", "eps", n, "yr"))
    for n in range(9):
        add(Column(f"EPS_annual_b{n}yr", "eps_level", "eps", n, "yr"))
    for n in range(1, 13):
        add(Column(f"fe_q_b{n}qtr", "forecast_error", "eps", n, "qtr", "q1"))
    for n in range(1, 9):
        add(Column(f"fe_y_b{n}yr", "forecast_error", "eps", n, "yr", "y1"))
    for n in range(1, 13):
        add(Column(f"ret_t_b{n}mo", "return", "return", n, "mo"))
    for n in range(1, 13):
        add(Column(f"prc_t_b{n}mo", "price", "price", n, "mo"))
    for j in (1, 2, 3):
        for n in range(13):
            add(Column(f"yhat_q_h{j}_b{n}qtr", "ml_estimate", "eps", n, "qtr", f"h{j}"))
    for name in THEORY_NAMES:
        for n in range(13):
            add(Column(f"theory_{name}_q_b{n}qtr", "theory_revision", "eps", n, "qtr", "q1"))
    return cols


def _families() -> list[Family]:
    fams: list[Family] = []

    def walk(name: str, members: list[str], kind: FamilyKind = "lag") -> None:
        fams.append(Family(name, tuple(members), kind))

    for hz in AQ_HORIZONS:
        walk(f"WALK__F_aq_{hz}", [f"F_aq_{hz}_b{n}mo" for n in range(13)])
    for h in (1, 2, 3):
        walk(f"WALK__Fq{h}", [f"Fq{h}_b{n}qtr" for n in range(1, 13)])
    for h in (1, 2):
        walk(f"WALK__Fy{h}", [f"Fy{h}_b{n}yr" for n in range(1, 9)])
    for hz in AQ_HORIZONS:
        walk(f"WALK__drev_aq_{hz}", [f"drev_aq_{hz}_b{n}mo" for n in range(12)])
    walk("WALK__forecast_revision_q", [f"forecast_revision_q_b{n}qtr" for n in range(1, 13)])
    walk("WALK__forecast_revision_y", [f"forecast_revision_y_b{n}yr" for n in range(1, 9)])
    for stat in DISPERSION_STATS + COUNT_STATS:
        for hz in AQ_HORIZONS:
            walk(f"WALK__{stat}_aq_{hz}", [f"{stat}_aq_{hz}_b{n}mo" for n in range(13)])
    walk("WALK__EPS_annual", [f"EPS_annual_b{n}yr" for n in range(9)])
    walk("WALK__EPS_quarter", [f"EPS_quarter_b{n}qtr" for n in range(13)])
    walk("WALK__EPS_quarter__yr", [f"EPS_quarter_b{n}yr" for n in range(1, 9)])
    walk("WALK__fe_q", [f"fe_q_b{n}qtr" for n in range(1, 13)])
    walk("WALK__fe_y", [f"fe_y_b{n}yr" for n in range(1, 9)])
    walk("WALK__prc_t", [f"prc_t_b{n}mo" for n in range(1, 13)])
    walk("WALK__ret_t", [f"ret_t_b{n}mo" for n in range(1, 13)])
    for lag in range(13):
        walk(f"LADDER__aq__b{lag}__q", [f"F_aq_{q}_b{lag}mo" for q in ("q1", "q2", "q3")], "horizon")
        walk(f"LADDER__aq__b{lag}__y", [f"F_aq_{y}_b{lag}mo" for y in ("y1", "y2")], "horizon")
    for j in (1, 2, 3):
        walk(f"WALK__yhat_q_h{j}", [f"yhat_q_h{j}_b{n}qtr" for n in range(13)], "machine")
    for name in THEORY_NAMES:
        walk(f"WALK__theory_{name}_q", [f"theory_{name}_q_b{n}qtr" for n in range(13)], "machine")
    walk("YHAT_Q", [f"yhat_q_h{j}_b0qtr" for j in (1, 2, 3)], "horizon")
    return fams


@lru_cache(maxsize=1)
def quarterly_vocabulary() -> Vocabulary:
    return Vocabulary(
        columns={c.name: c for c in _columns()},
        families={f.name: f for f in _families()},
    )
