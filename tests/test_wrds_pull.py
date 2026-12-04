"""scripts/wrds_pull.py, the raw WRDS pull (docs/superpowers/specs/2026-12-03-wrds-pull-design.md).

A fake connection stands in for WRDS: no network, no credentials. The script is standalone (it runs in a throwaway
env with the `wrds` package), so it is loaded from its path.
"""
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "wrds_pull.py"

DATED = {
    "ibes.statsumu_epsus": "statpers",
    "ibes.actu_epsus": "pends",
    "ibes.actpsumu_epsus": "statpers",
    "wrdsapps_finratio.firm_ratio": "public_date",
    "crsp.msf": "date",
    "crsp.msf_v2": "mthcaldt",
    "comp.funda": "datadate",
    "comp.fundq": "datadate",
}
WHOLE = {"wrdsapps_link_crsp_ibes.ibcrsphist", "crsp.msenames", "crsp.msedelist", "crsp.ccmxpf_linktable"}
COMP_FILTERS = ["indfmt='indl'", "datafmt='std'", "popsrc='d'", "consol='c'"]


@pytest.fixture(scope="module")
def wp():
    spec = importlib.util.spec_from_file_location("wrds_pull", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["wrds_pull"] = mod  # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


class FakeDB:
    """raw_sql like wrds.Connection: 3 rows per query, 0 for `IS NULL` chunks; fails on SQL containing a pattern."""

    def __init__(self, fail_on=(), frame=None):
        self.sql, self.fail_on, self.frame = [], fail_on, frame

    def raw_sql(self, sql, *args, **kwargs):
        self.sql.append(sql)
        if any(p in sql for p in self.fail_on):
            raise RuntimeError("permission denied for relation")
        if self.frame is not None:
            return self.frame.copy()
        n = 0 if "is null" in sql.lower() else 3
        return pd.DataFrame({"permno": list(range(n)), "x": [1.5] * n})

    def close(self):
        pass


def norm(sql):
    return re.sub(r"\s+", "", sql.lower())


def chunk(chunks, table, label):
    return next(c for c in chunks if c.table == table and c.label == label)


def read_manifest(out):
    return [json.loads(l) for l in (out / "manifest.jsonl").read_text().splitlines() if l.strip()]


# ---- plan ----

def test_plan_covers_every_table(wp):
    chunks = wp.plan(years=range(2020, 2022))
    assert {c.table for c in chunks} == set(DATED) | WHOLE
    for t in DATED:
        assert sorted(c.label for c in chunks if c.table == t) == ["2020", "2021", "null"], t
    for t in WHOLE:
        assert [c.label for c in chunks if c.table == t] == ["all"], t
    default = [c.label for c in wp.plan() if c.table == "crsp.msf"]
    assert "1970" in default and "2025" in default and "1969" not in default and "2026" not in default


def test_sql_has_year_bounds_and_filters(wp):
    chunks = wp.plan(years=range(2020, 2022))
    s = norm(chunk(chunks, "comp.funda", "2021").sql)
    assert "fromcomp.funda" in s
    assert "datadate>='2021-01-01'" in s and "datadate<'2022-01-01'" in s
    for f in COMP_FILTERS:
        assert f in s, f
    s = norm(chunk(chunks, "comp.fundq", "null").sql)
    assert "datadateisnull" in s and all(f in s for f in COMP_FILTERS)
    s = norm(chunk(chunks, "ibes.statsumu_epsus", "2020").sql)
    assert "statpers>='2020-01-01'" in s and "statpers<'2021-01-01'" in s
    s = norm(chunk(chunks, "crsp.msenames", "all").sql)
    assert s.startswith("select*fromcrsp.msenames") and "where" not in s


# ---- pull ----

def test_pull_writes_parquet_and_manifest(wp, tmp_path):
    chunks = wp.plan(tables=["crsp.msf", "crsp.msenames"], years=range(2020, 2021))
    results = wp.pull(FakeDB(), chunks, tmp_path)
    assert [r["status"] for r in results] == ["ok"] * 3
    assert len(pd.read_parquet(tmp_path / "crsp.msf" / "2020.parquet")) == 3
    assert len(pd.read_parquet(tmp_path / "crsp.msf" / "null.parquet")) == 0
    assert len(pd.read_parquet(tmp_path / "crsp.msenames" / "all.parquet")) == 3
    manifest = read_manifest(tmp_path)
    assert {(m["table"], m["chunk"]) for m in manifest} == {
        ("crsp.msf", "2020"), ("crsp.msf", "null"), ("crsp.msenames", "all")}
    for m in manifest:
        assert m["status"] == "ok" and isinstance(m["rows"], int) and m["sql"]


def test_rerun_skips_done_chunks(wp, tmp_path):
    chunks = wp.plan(tables=["crsp.msf"], years=range(2020, 2021))
    wp.pull(FakeDB(), chunks, tmp_path)
    again = FakeDB()
    results = wp.pull(again, chunks, tmp_path)
    assert again.sql == []
    assert [r["status"] for r in results] == ["skipped", "skipped"]


def test_failed_chunk_leaves_no_file_and_the_rest_continue(wp, tmp_path):
    chunks = wp.plan(tables=["crsp.msf", "crsp.msenames"], years=range(2020, 2021))
    results = wp.pull(FakeDB(fail_on=["2020-01-01"]), chunks, tmp_path)
    status = {(r["table"], r["chunk"]): r["status"] for r in results}
    assert status == {("crsp.msf", "2020"): "failed", ("crsp.msf", "null"): "ok", ("crsp.msenames", "all"): "ok"}
    assert sorted(p.name for p in (tmp_path / "crsp.msf").iterdir()) == ["null.parquet"], "no partial or temp file"
    failed = [m for m in read_manifest(tmp_path) if m["status"] == "failed"]
    assert len(failed) == 1 and "permission denied" in failed[0]["error"]


def test_mixed_type_columns_are_written_as_strings(wp, tmp_path):
    frame = pd.DataFrame({"cusip": [1, "00A12", None], "x": [1.0, 2.0, 3.0]})
    chunks = wp.plan(tables=["crsp.msenames"])
    results = wp.pull(FakeDB(frame=frame), chunks, tmp_path)
    assert results[0]["status"] == "ok"
    back = pd.read_parquet(tmp_path / "crsp.msenames" / "all.parquet")
    assert back["cusip"].tolist()[:2] == ["1", "00A12"] and pd.isna(back["cusip"].iloc[2])
    assert back["x"].tolist() == [1.0, 2.0, 3.0]
    assert read_manifest(tmp_path)[0]["string_columns"] == ["cusip"]


# ---- CLI ----

def test_main_connects_once_and_exit_code_reflects_failures(wp, tmp_path):
    calls = []

    def connect(user, fail_on=()):
        calls.append(user)
        return FakeDB(fail_on=fail_on)

    args = ["--user", "someone", "--out", str(tmp_path / "ok"), "--tables", "crsp.msf", "--years", "2020-2021"]
    assert wp.main(args, connect=connect) == 0
    assert calls == ["someone"], "one connection per run: at most one Duo push"
    bad = ["--user", "someone", "--out", str(tmp_path / "bad"), "--tables", "crsp.msf", "--years", "2020-2020"]
    assert wp.main(bad, connect=lambda user: connect(user, fail_on=["2020-01-01"])) == 1


def run_cli(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, timeout=60)


def test_dry_run_lists_the_plan_and_connects_nothing(tmp_path):
    out = tmp_path / "out"
    r = run_cli("--dry-run", "--out", str(out), "--tables", "crsp.msf", "--years", "2020-2021")
    assert r.returncode == 0, r.stdout + r.stderr
    for needle in ["crsp.msf", "2020", "2021", "null"]:
        assert needle in r.stdout
    assert not out.exists() or not any(out.iterdir())


def test_unknown_table_is_a_usage_error(tmp_path):
    r = run_cli("--dry-run", "--out", str(tmp_path), "--tables", "crsp.nope")
    assert r.returncode == 2
    assert "crsp.nope" in r.stdout + r.stderr


def test_no_password_option():
    r = run_cli("--help")
    assert r.returncode == 0
    assert "password" not in r.stdout.lower()
