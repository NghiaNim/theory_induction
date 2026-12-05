"""The random-forest bindability proxy p_bind (paper Appendix C.3, Tables A9-A10; stage 5b of
docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md).

A fill is described by Table A9 Panel A's 131 features: counts of its slots' roles, units, recencies, family kinds,
hashed families and columns, role pairs, and a few scalars (slot counts, unit agreement, the units pre-check). A
random forest, sigmoid-calibrated, learns the LLM's bindability labels (`labels.py`); the search keeps a candidate
when its calibrated probability is at least 0.5. Single-slot spines are "automatically deemed bindable" (C.3).
"""
from __future__ import annotations

import pickle
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from .gate import UnitsGate
from .spines import AggFill, Genome
from .vocab import ROLES, UNITS, Column, Vocabulary

SINGLE_SLOT = ("single_col", "single_agg")
N_FAMILY_HASH, N_COLUMN_HASH = 16, 32
RECENCY = ("lag0", "lag1_3", "lag4plus", "nolag")
FAMILY_KINDS = ("lag", "horizon", "machine")
ROLE_PAIRS = tuple((a, b) for i, a in enumerate(ROLES) for b in ROLES[i:])
SCALARS = ("n_slots", "n_ordered_family_slots", "n_unordered_family_slots", "same_unit", "n_units", "n_roles",
           "units_precheck")
FEATURE_NAMES: tuple[str, ...] = (
    *(f"role:{r}" for r in ROLES), *(f"unit:{u}" for u in UNITS), *(f"recency:{r}" for r in RECENCY),
    *(f"family_kind:{k}" for k in FAMILY_KINDS), *(f"family_hash:{b}" for b in range(N_FAMILY_HASH)),
    *(f"column_hash:{b}" for b in range(N_COLUMN_HASH)), *(f"pair:{a}|{b}" for a, b in ROLE_PAIRS), *SCALARS,
)
_INDEX = {n: i for i, n in enumerate(FEATURE_NAMES)}
assert len(FEATURE_NAMES) == 131


def _hash(name: str, buckets: int) -> int:
    return zlib.crc32(name.encode()) % buckets


def _recency(lag: int | None) -> str:
    if lag is None:
        return "nolag"
    return "lag0" if lag == 0 else "lag1_3" if lag <= 3 else "lag4plus"


def _slot_variable(fill, vocab: Vocabulary) -> Column:
    """The slot's column, or for an aggregate slot its family's newest member (smallest lag, first on ties)."""
    if isinstance(fill, AggFill):
        return min((vocab.columns[m] for m in vocab.families[fill.family].members), key=lambda c: c.lag)
    return vocab.columns[fill]


def fill_features(genome: Genome, vocab: Vocabulary) -> np.ndarray:
    """Table A9 Panel A: the 131 fill features of `genome`, in `FEATURE_NAMES` order."""
    x = np.zeros(len(FEATURE_NAMES))

    def add(name: str, v: float = 1.0) -> None:
        x[_INDEX[name]] += v

    variables = [_slot_variable(f, vocab) for f in genome.fills]
    for fill, col in zip(genome.fills, variables):
        add(f"role:{col.role}")
        add(f"unit:{col.unit}")
        add(f"recency:{_recency(col.lag)}")
        if isinstance(fill, AggFill):
            add(f"family_kind:{vocab.families[fill.family].kind}")
            add(f"family_hash:{_hash(fill.family, N_FAMILY_HASH)}")
        else:
            add(f"column_hash:{_hash(fill, N_COLUMN_HASH)}")
    for i in range(len(variables)):
        for j in range(i + 1, len(variables)):
            a, b = sorted((variables[i].role, variables[j].role), key=ROLES.index)
            add(f"pair:{a}|{b}")
    units, roles = {c.unit for c in variables}, {c.role for c in variables}
    add("n_slots", len(variables))
    add("n_ordered_family_slots", sum(isinstance(f, AggFill) for f in genome.fills))
    add("same_unit", float(len(units) <= 1))
    add("n_units", len(units))
    add("n_roles", len(roles))
    add("units_precheck", float(UnitsGate().p_bind(genome, vocab) == 0.0))
    return x


def _metrics(model, X: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    """(AUC, accuracy at 0.5) of the calibrated probabilities; None where undefined (no rows, one class)."""
    if not len(y):
        return None, None
    p = model.predict_proba(X)[:, list(model.classes_).index(1)]
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None
    return auc, float(np.mean((p >= 0.5).astype(int) == y))


class _FlatForests:
    """The calibrated forests' trees as flat arrays, walked all at once for one row.

    The same arithmetic as `CalibratedClassifierCV.predict_proba` with one-job forests (leaf class shares summed in
    tree order, divided by the number of trees, each fold's own sigmoid calibrator, mean over folds), at about a
    hundredth of the cost of sklearn's per-tree loop on a single row; `train_rf_gate` checks the two agree.
    """

    def __init__(self, model: CalibratedClassifierCV):
        left, right, feat, thr, p1, roots = [], [], [], [], [], []
        self.groups, self.calibrators, self.depth, offset = [], [], 0, 0
        for cc in model.calibrated_classifiers_:
            forest = cc.estimator
            pos = list(forest.classes_).index(1)
            start = len(roots)
            for est in forest.estimators_:
                t = est.tree_
                idx = np.arange(t.node_count)
                leaf = t.children_left < 0
                left.append(np.where(leaf, idx, t.children_left) + offset)
                right.append(np.where(leaf, idx, t.children_right) + offset)
                feat.append(np.where(leaf, 0, t.feature))
                thr.append(np.where(leaf, np.inf, t.threshold))
                v = t.value[:, 0, :]
                norm = v.sum(axis=1)
                norm[norm == 0.0] = 1.0
                p1.append(v[:, pos] / norm)
                roots.append(offset)
                offset += t.node_count
                self.depth = max(self.depth, t.max_depth)
            self.groups.append((start, len(roots)))
            self.calibrators.append(cc.calibrators[0])
        self.left, self.right = np.concatenate(left), np.concatenate(right)
        self.feat, self.thr, self.p1 = np.concatenate(feat), np.concatenate(thr), np.concatenate(p1)
        self.roots = np.array(roots)

    def proba(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=np.float32).astype(np.float64)  # trees compare float32 inputs
        idx = self.roots
        for _ in range(self.depth):
            idx = np.where(x[self.feat[idx]] <= self.thr[idx], self.left[idx], self.right[idx])
        leaf, total = self.p1[idx], 0.0
        for (s, e), cal in zip(self.groups, self.calibrators):
            total += float(cal.predict(np.array([np.cumsum(leaf[s:e])[-1] / (e - s)]))[0])
        return total / len(self.groups)


@dataclass
class RFGate:
    """p_bind from a sigmoid-calibrated random forest on `fill_features`; satisfies `gate.BindabilityGate`."""
    model: CalibratedClassifierCV
    feature_names: tuple[str, ...] = FEATURE_NAMES

    def __post_init__(self):
        self._flat: _FlatForests | None = None

    def __getstate__(self):
        return {"model": self.model, "feature_names": self.feature_names}  # the flat copy is rebuilt on demand

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._flat = None

    def proba(self, x: np.ndarray) -> float:
        """Calibrated probability of label 1 for one feature vector."""
        if self._flat is None:
            self._flat = _FlatForests(self.model)
        return self._flat.proba(x)

    def p_bind(self, g: Genome, vocab: Vocabulary) -> float:
        if g.spine in SINGLE_SLOT:
            return 1.0
        return self.proba(fill_features(g, vocab))

    def save(self, path: str | Path) -> None:
        Path(path).write_bytes(pickle.dumps(self))

    @classmethod
    def load(cls, path: str | Path) -> "RFGate":
        gate = pickle.loads(Path(path).read_bytes())
        if not isinstance(gate, cls):
            raise TypeError(f"{path} does not hold an RFGate")
        if tuple(gate.feature_names) != FEATURE_NAMES:
            raise ValueError(f"{path} was trained on other features than this code's FEATURE_NAMES")
        return gate


def train_rf_gate(X: np.ndarray, y: np.ndarray, seed: int = 0, holdout: float = 0.1) -> tuple[RFGate, dict]:
    """Calibrated forest on a seeded random split (round(holdout * n) rows held out); fit and held-out report."""
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=int)
    n_held = int(round(holdout * len(y)))
    perm = np.random.default_rng(seed).permutation(len(y))
    held, train = perm[:n_held], perm[n_held:]
    if len(np.unique(y[train])) < 2:
        raise ValueError("the training rows need both labels")
    forest = RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1)
    model = CalibratedClassifierCV(forest, method="sigmoid", cv=5).fit(X[train], y[train])
    for cc in model.calibrated_classifiers_:
        cc.estimator.n_jobs = 1  # trees summed in a fixed order: the report is reproducible to the last bit
    gate = RFGate(model)
    check = np.r_[train[:25], held[:25]]
    want = model.predict_proba(X[check])[:, list(model.classes_).index(1)]
    if not np.allclose([gate.proba(X[i]) for i in check], want, rtol=0.0, atol=1e-12):
        raise RuntimeError("flat forest evaluation disagrees with predict_proba (sklearn internals changed?)")
    train_auc, train_acc = _metrics(model, X[train], y[train])
    held_auc, held_acc = _metrics(model, X[held], y[held])
    report = {"n_train": len(train), "n_heldout": len(held), "positive_rate": float(y.mean()),
              "train_auc": train_auc, "train_accuracy": train_acc, "heldout_auc": held_auc,
              "heldout_accuracy": held_acc}
    return gate, report
