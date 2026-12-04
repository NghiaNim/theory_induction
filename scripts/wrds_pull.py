"""Pull the raw WRDS tables the replication needs into parquet, one file per table and year chunk.

Spec: docs/superpowers/specs/2026-12-03-wrds-pull-design.md. Raw means raw: SELECT *, no transformations.
Run in its own environment (wrds pins pandas < 2.3; this project uses pandas 3). On Sherlock, jobs/wrds_pull.sbatch:
    uv run --no-project --with wrds==3.5.0 --with pyarrow python scripts/wrds_pull.py --user <wrds_username> --out DIR
    ... --tables crsp.msenames,comp.funda --years 2020-2021   a small pull to test the path
    ... --dry-run                                              list the chunks; connects to nothing, writes nothing

Layout: DIR/<schema.table>/<YYYY|null|all>.parquet, each written atomically (temp file in the same dir, then rename),
plus DIR/manifest.jsonl with one line per chunk attempted (table, chunk, status, rows, columns, seconds, sql, ...).
A chunk whose file exists is skipped, so a rerun resumes. A failed chunk leaves no file, is recorded with its error,
and the rest continue; the exit code is 1 if any chunk failed. Object columns pyarrow can't type are written as
strings and listed under string_columns in that chunk's manifest line.

Credentials come only from ~/.pgpass (create it once by connecting interactively); nothing is taken on the command
line. One connection per run, so at most one Duo push.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

COMP_FILTER = "indfmt='INDL' AND datafmt='STD' AND popsrc='D' AND consol='C'"

# table -> (date column the chunks are cut on, or None for one whole-table chunk; extra WHERE filter, or None)
TABLES: dict[str, tuple[str | None, str | None]] = {
    "ibes.statsumu_epsus": ("statpers", None),
    "ibes.actu_epsus": ("pends", None),
    "ibes.actpsumu_epsus": ("statpers", None),
    "wrdsapps_finratio.firm_ratio": ("public_date", None),
    "crsp.msf": ("date", None),
    "crsp.msf_v2": ("mthcaldt", None),
    "comp.funda": ("datadate", COMP_FILTER),
    "comp.fundq": ("datadate", COMP_FILTER),
    "wrdsapps_link_crsp_ibes.ibcrsphist": (None, None),
    "crsp.msenames": (None, None),
    "crsp.msedelist": (None, None),
    "crsp.ccmxpf_linktable": (None, None),
}
YEARS = range(1970, 2026)  # 1970-2025: panel 1984-2024, up to 8 years of lags, 2025 actuals for 2024 forecasts


@dataclass(frozen=True)
class Chunk:
    table: str
    label: str  # "YYYY", "null" (date column IS NULL) or "all" (whole table)
    sql: str

    def path(self, out_dir: Path) -> Path:
        return Path(out_dir) / self.table / f"{self.label}.parquet"


def plan(tables=None, years=YEARS) -> list[Chunk]:
    """Chunks for `tables` (default: all of TABLES): one per year plus a `null` chunk if dated, else one `all`."""
    names = list(TABLES) if tables is None else list(tables)
    unknown = [t for t in names if t not in TABLES]
    if unknown:
        raise ValueError(f"unknown table(s): {', '.join(unknown)}")
    chunks = []
    for table in names:
        date, extra = TABLES[table]
        select = f"SELECT * FROM {table}"
        if date is None:
            chunks.append(Chunk(table, "all", select + (f" WHERE {extra}" if extra else "")))
            continue
        also = f" AND {extra}" if extra else ""
        for y in years:
            where = f"{date} >= '{y:04d}-01-01' AND {date} < '{y + 1:04d}-01-01'"
            chunks.append(Chunk(table, f"{y:04d}", f"{select} WHERE {where}{also}"))
        chunks.append(Chunk(table, "null", f"{select} WHERE {date} IS NULL{also}"))
    return chunks


def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and v != v) or type(v).__name__ in ("NAType", "NaTType")


def to_arrow(df):
    """DataFrame -> (pyarrow Table, names of object columns written as strings because pyarrow can't type them)."""
    import pyarrow as pa

    strings = []
    for name in df.columns:
        if df[name].dtype != object:
            continue
        try:
            pa.array(df[name], from_pandas=True)
        except (pa.ArrowException, OverflowError, TypeError, ValueError):
            strings.append(name)
    if strings:
        import pandas as pd

        df = df.copy()
        for name in strings:
            df[name] = pd.Series([None if _missing(v) else str(v) for v in df[name]], index=df.index, dtype=object)
    return pa.Table.from_pandas(df, preserve_index=False), [str(s) for s in strings]


def write_parquet_atomic(table, path: Path) -> None:
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")  # same dir, so the rename is atomic
    try:
        pq.write_table(table, tmp, compression="zstd")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _alive(db) -> bool:
    try:
        db.raw_sql("SELECT 1 AS alive")
        return True
    except Exception:
        return False


def _first_line(e: BaseException) -> str:
    lines = str(e).strip().splitlines()
    return f"{type(e).__name__}: {lines[0][:200] if lines else ''}"


def pull(db, chunks, out_dir: Path) -> list[dict]:
    """Run each chunk's SQL on `db` (a wrds.Connection) and write its parquet; one result dict per chunk.

    Done chunks (file exists) are skipped. A failed chunk is recorded in the manifest and the rest continue, unless
    the connection itself is gone (a `SELECT 1` fails too): then the remaining chunks are marked failed without
    being tried, so a dead session can't cause a reconnect (and a Duo push) per chunk. Rerun to resume.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "manifest.jsonl"
    results, n, lost = [], len(chunks), None
    for i, c in enumerate(chunks, 1):
        head = f"[{i}/{n}] {c.table:36s} {c.label:5s}"
        path = c.path(out_dir)
        if path.exists():
            results.append({"table": c.table, "chunk": c.label, "status": "skipped"})
            print(f"{head} skipped (done)", flush=True)
            continue
        if lost is not None:
            results.append({"table": c.table, "chunk": c.label, "status": "failed", "error": lost})
            continue
        t0 = time.monotonic()
        line = {"table": c.table, "chunk": c.label, "sql": c.sql, "file": str(path.relative_to(out_dir))}
        try:
            df = db.raw_sql(c.sql)
            table, strings = to_arrow(df)
            write_parquet_atomic(table, path)
            secs = time.monotonic() - t0
            line.update(status="ok", rows=int(table.num_rows), columns=int(table.num_columns),
                        string_columns=strings, bytes=path.stat().st_size)
            note = f"  as strings: {','.join(strings)}" if strings else ""
            print(f"{head} {table.num_rows:>10,} rows {secs:8.1f}s{note}", flush=True)
            del df, table
        except Exception as e:
            secs = time.monotonic() - t0
            line.update(status="failed", error=f"{type(e).__name__}: {e}")
            print(f"{head} FAILED {secs:8.1f}s  {_first_line(e)}", flush=True)
            if not _alive(db):
                lost = "not tried: the WRDS connection was lost; rerun to resume"
                print(f"connection lost after {c.table} {c.label}; not trying the remaining chunks", flush=True)
        line.update(seconds=round(secs, 3), finished=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        with open(manifest, "a") as f:
            f.write(json.dumps(line, default=str) + "\n")
        results.append({k: line[k] for k in ("table", "chunk", "status", "rows", "seconds", "error") if k in line})
    return results


def connect_wrds(user: str):
    import wrds  # imported here so --help, --dry-run and the tests work without the package

    return wrds.Connection(wrds_username=user)


def _years(s: str) -> range:
    try:
        a, _, b = s.partition("-")
        lo, hi = int(a), int(b or a)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected A-B (years, inclusive), got {s!r}") from None
    if lo > hi:
        raise argparse.ArgumentTypeError(f"empty year range {s!r}")
    return range(lo, hi + 1)


def main(argv: list[str] | None = None, connect=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--user", help="WRDS username (credentials come from ~/.pgpass); not needed with --dry-run")
    ap.add_argument("--out", type=Path, required=True, help="output dir: <out>/<schema.table>/<chunk>.parquet")
    ap.add_argument("--tables", help=f"comma-separated subset of: {', '.join(TABLES)} (default: all)")
    ap.add_argument("--years", type=_years, default=YEARS,
                    help=f"A-B, inclusive (default {YEARS[0]}-{YEARS[-1]}); dated tables also get a null chunk")
    ap.add_argument("--dry-run", action="store_true", help="print the chunks and exit; connects to nothing")
    args = ap.parse_args(argv)

    tables = None
    if args.tables:
        tables = [t.strip() for t in args.tables.split(",") if t.strip()]
        unknown = [t for t in tables if t not in TABLES]
        if unknown:
            ap.error(f"unknown table(s): {', '.join(unknown)}; known: {', '.join(TABLES)}")
    chunks = plan(tables, args.years)
    todo = [c for c in chunks if not c.path(args.out).exists()]

    if args.dry_run:
        pending = set(todo)
        for c in chunks:
            print(f"{'todo' if c in pending else 'done'}  {c.table:36s} {c.label:5s} {c.sql}")
        print(f"{len(chunks)} chunks, {len(todo)} to pull, into {args.out}")
        return 0
    if not args.user:
        ap.error("--user is required (unless --dry-run)")
    if not todo:
        print(f"all {len(chunks)} chunks already in {args.out}; nothing to pull")
        return 0
    if connect is None:
        if not (Path.home() / ".pgpass").exists():
            print("No ~/.pgpass: connect once interactively to create it (see the module docstring).")
            return 2
        connect = connect_wrds

    print(f"pulling {len(todo)} of {len(chunks)} chunks into {args.out} as {args.user}", flush=True)
    db = connect(args.user)
    t0 = time.monotonic()
    try:
        results = pull(db, chunks, args.out)
    finally:
        db.close()
    count = {s: sum(r["status"] == s for r in results) for s in ("ok", "skipped", "failed")}
    print(f"done in {time.monotonic() - t0:.0f}s: {count['ok']} ok, {count['skipped']} skipped, "
          f"{count['failed']} failed; manifest {args.out / 'manifest.jsonl'}", flush=True)
    for r in results:
        if r["status"] == "failed":
            print(f"FAILED {r['table']} {r['chunk']}: {r.get('error', '').strip().splitlines()[0][:200]}")
    return 1 if count["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
