"""Attach an existing m-hat to a rebuilt panel with the same rows (pipeline design, "Attaching an existing m-hat").

Spec: docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md, "Attaching an existing m-hat to a rebuilt panel".
    .venv/bin/python scripts/attach_mhat.py --panel PANEL.parquet --mhat-from OLD.parquet --out OUT.parquet

Reads ticker, pends, stmt and mhat from OLD and all of PANEL; both must hold the same number of rows with unique keys
and every key of PANEL must be in OLD (else an error on stderr, exit 1, nothing written). Writes PANEL (its row order
and columns; any existing `mhat` replaced) with OLD's `mhat` as the last column, atomically, and prints the number of
rows and of rows with a finite m-hat. Works on the Arrow table so the panel's data is not copied.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

KEYS = ["ticker", "pends", "stmt"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--panel", required=True)
    ap.add_argument("--mhat-from", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    table = pq.read_table(a.panel)
    if "mhat" in table.column_names:
        table = table.drop_columns(["mhat"])
    new_keys = table.select(KEYS).to_pandas()
    old = pq.read_table(a.mhat_from, columns=KEYS + ["mhat"]).to_pandas()

    def fail(msg):
        print(f"error: {msg}", file=sys.stderr)
        return 1

    if len(new_keys) != len(old):
        return fail(f"row counts differ: panel {len(new_keys)}, mhat source {len(old)}")
    if new_keys.duplicated(KEYS).any() or old.duplicated(KEYS).any():
        return fail("duplicate keys in the panel or the mhat source")
    merged = new_keys.merge(old, on=KEYS, how="left", indicator=True)
    missing = int((merged["_merge"] != "both").sum())
    if missing:
        return fail(f"{missing} panel keys are missing in the mhat source")
    mhat = merged["mhat"].to_numpy()
    table = table.append_column("mhat", pa.array(mhat))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=out.name + ".", suffix=".tmp")
    os.close(fd)
    try:
        pq.write_table(table, tmp)
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    print(f"{len(mhat)} rows, {int(np.isfinite(mhat).sum())} with a finite mhat -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
