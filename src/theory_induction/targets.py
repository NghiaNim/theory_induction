"""Paper replication targets (evals/paper_targets.yaml) and a tolerance check."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

DEFAULT_TARGETS = Path(__file__).resolve().parents[2] / "evals" / "paper_targets.yaml"


@dataclass(frozen=True)
class Target:
    id: str
    value: float
    tol: float
    source: str
    description: str


@lru_cache(maxsize=None)
def _load(path: str) -> dict[str, Target]:
    raw = yaml.safe_load(Path(path).read_text())
    return {
        tid: Target(id=tid, value=float(d["value"]), tol=float(d["tol"]),
                    source=str(d["source"]), description=str(d.get("description", "")))
        for tid, d in raw.items()
    }


def load_targets(path: str | Path = DEFAULT_TARGETS) -> dict[str, Target]:
    return dict(_load(str(path)))


def check(target_id: str, observed: float, path: str | Path = DEFAULT_TARGETS) -> bool:
    t = _load(str(path))[target_id]
    return abs(observed - t.value) <= t.tol
