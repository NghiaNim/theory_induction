"""Column/family access on a panel DataFrame, as float64 arrays with caching.

Missing values: by default NaN is kept and propagates through every op (useful for diagnostics). The paper's
convention (Table A4) is that admitted columns' remaining missing entries are zero-filled before search and
evaluation; use ``fill_missing=0.0`` for that. Infinite inputs are always treated as missing.

Row subsets (``take``) read their columns straight from the DataFrame, so a search on a subsample never makes the
full-size frame hold a float64 copy of every column it touches.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from .vocab import Vocabulary


class Frame:
    def __init__(self, df: pd.DataFrame, vocab: Vocabulary, fill_missing: float | None = None):
        missing = [c for c in vocab.columns if c not in df.columns]
        if missing:
            raise KeyError(f"{len(missing)} vocabulary columns missing from the panel, e.g. {missing[:5]}; "
                           "use vocab.restrict(admitted_columns(df, vocab))")
        self.df = df
        self.vocab = vocab
        self.fill_missing = fill_missing
        self._rows: np.ndarray | None = None  # positions in df; None = all rows
        self._cols: dict[str, np.ndarray] = {}
        self._fams: dict[str, np.ndarray] = {}
        self._decay: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    @property
    def n(self) -> int:
        return len(self._rows) if self._rows is not None else len(self.df)

    def col(self, name: str) -> np.ndarray:
        out = self._cols.get(name)
        if out is None:
            out = self.df[name].to_numpy(dtype=np.float64, na_value=np.nan)  # handles pandas nullable dtypes
            if self._rows is not None:
                out = out[self._rows]
            fill = np.nan if self.fill_missing is None else self.fill_missing
            out = np.where(np.isfinite(out), out, fill)
            self._cols[name] = out
        return out

    def fam(self, name: str) -> np.ndarray:
        out = self._fams.get(name)
        if out is None:
            out = np.column_stack([self.col(m) for m in self.vocab.families[name].members])
            self._fams[name] = out
        return out

    def decay_parts(self, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(zero-filled values, finite mask as float, any-finite rows) of a family, for ops.agg_decay_parts."""
        out = self._decay.get(name)
        if out is None:
            F = self.fam(name)
            ok = np.isfinite(F)
            out = (np.where(ok, F, 0.0), ok.astype(float), ok.any(axis=1))
            self._decay[name] = out
        return out

    def take(self, rows: np.ndarray) -> "Frame":
        """A lazy row subset (positions relative to this frame); columns load on first use."""
        rows = np.asarray(rows)
        sub = copy.copy(self)
        sub._rows = rows if self._rows is None else self._rows[rows]
        sub._cols, sub._fams, sub._decay = {}, {}, {}
        return sub
