"""scripts/job_sizing.py: cores, time and memory for Sherlock jobs from a measured model
(docs/superpowers/specs/2026-12-04-job-sizing-design.md, plan docs/superpowers/plans/2026-12-04-job-sizing.md).

Policy tests use tests/sizing_fixture.json, whose round numbers make every expected value checkable by hand
(fixed 50 s, 4 s per generation, speedup 1/2/3.5/5/5/4 at 1/2/4/8/12/15 workers). Shapes: S30 = 2 rounds x 30
generations x 1 restart (62 work units), S500 = 2 x 500 x 3 (3006 units). test_committed_model_measured_cases
checks the spec's measured cases against jobs/sizing.json.
"""
import copy
import importlib.util
import io
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "job_sizing.py"
FIXTURE_PATH = Path(__file__).with_name("sizing_fixture.json")
S500_ARGS = ["--vocab", "full", "--generations", "500", "--restarts", "3"]


@pytest.fixture(scope="module")
def js():
    spec = importlib.util.spec_from_file_location("job_sizing", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["job_sizing"] = mod  # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def F():
    return json.loads(FIXTURE_PATH.read_text())


@pytest.fixture
def S30(js):
    return js.Shape(2, 30, 1, 60, "full")


@pytest.fixture
def S500(js):
    return js.Shape(2, 500, 3, 60, "full")


def lines(text, prefix):
    return [l[len(prefix):] for l in text.splitlines() if l.startswith(prefix)]


def run_plan(js, capsys, *args, model=FIXTURE_PATH):
    rc = js.main(["plan", "--model", str(model), "--format", "submit", *args])
    out, err = capsys.readouterr()
    return rc, out, err


# ---- model and policy (Task 1) ----

def test_estimate_and_efficiency(js, F, S30):
    assert js.estimate_s(F, "synthetic", S30, 1) == pytest.approx(298)  # 50 + 4 x 62
    assert js.estimate_s(F, "synthetic", S30, 4) == pytest.approx(50 + 248 / 3.5)
    assert js.estimate_s(F, "synthetic", replace(S30, pop=120), 1) == pytest.approx(546)  # work x pop / 60


def test_single_run_policy(js, F, S30, S500):
    p = js.choose(F, "synthetic", S30)  # E(4) = 0.616 >= 0.5, E(8) = 0.374
    assert (p.cpus, p.workers, p.tasks) == (4, 4, 1)
    assert p.efficiency == pytest.approx(298 / (4 * (50 + 248 / 3.5)), abs=1e-3)
    p = js.choose(F, "synthetic", S500)  # E(8) = 0.615, E(12) = 0.41
    assert (p.cpus, p.workers, p.tasks, p.time, p.mem, p.job_args) == (8, 8, 1, "01:12:00", "6G", ())
    assert p.estimate_s == pytest.approx(50 + 12024 / 5)


def test_explicit_cpus(js, F, S500):
    p = js.choose(F, "synthetic", S500, cpus=6)  # between measured points: speedup at 4 workers
    assert (p.cpus, p.workers) == (6, 6)
    assert p.estimate_s == pytest.approx(50 + 12024 / 3.5)
    assert (p.time, p.mem) == ("01:38:00", "5G")
    p = js.choose(F, "synthetic", S500, cpus=16)  # 16+ cores: one fewer worker
    assert (p.cpus, p.workers, p.mem, p.job_args) == (16, 15, "9G", ("--jobs", "15"))
    assert p.estimate_s == pytest.approx(3056)


def test_array_policy(js, F, S500):
    # 30 tasks on 32 cores: c = 1 runs all at once (12,074 s); c = 2 needs two waves of 6,062 s.
    assert js.choose(F, "synthetic", S500, tasks=30, free=32).cpus == 1
    # 30 tasks on the default 160: c = 4 (one wave, 3,485 s) beats c = 8 (two waves of 2,455 s).
    assert js.choose(F, "synthetic", S500, tasks=30).cpus == 4
    p = js.choose(F, "synthetic", S500, tasks=8, free=160)  # one wave; 8 and 12 tie, the smaller wins
    assert (p.cpus, p.tasks) == (8, 8)
    assert js.choose(F, "synthetic", S500, tasks=8, throttle=2, free=160).cpus == 8


def test_time_limit_format_and_cap(js, F):
    assert js.time_limit(F, 0) == "00:10:00"
    assert js.time_limit(F, 2454.8) == "01:12:00"  # 1.5 x 2454.8 + 600 = 4282 s, up to the minute
    assert js.time_limit(F, 100000) == "1-17:50:00"
    assert js.time_limit(F, 402800) == "7-00:00:00"
    with pytest.raises(js.SizingError, match="7 days"):
        js.time_limit(F, 402801)


def test_memory_formula(js, F):
    assert [js.workers(c) for c in (1, 8, 12, 15, 16, 32)] == [1, 8, 12, 15, 15, 31]
    for c in (1, 2, 4, 8, 12, 16):
        assert js.mem_gb(F, "synthetic", c) == math.ceil(1.3 * (1.5 + 0.35 * js.workers(c)))


def test_parse_array(js):
    assert js.parse_array("0-7") == (8, None)
    assert js.parse_array("8-15") == (8, None)
    assert js.parse_array("7") == (1, None)
    assert js.parse_array("1,3,5") == (3, None)
    assert js.parse_array("0-15:2") == (8, None)
    assert js.parse_array("0-31%4") == (32, 4)
    assert js.parse_array("0-3,10-11%2") == (6, 2)
    for bad in ["", "x", "5-2", "0-7%0", "0-7:0", "1,,3"]:
        with pytest.raises(js.SizingError):
            js.parse_array(bad)


def test_job_args_defaults_match_experiment_config(js):
    from theory_induction.experiment import ExperimentConfig
    d = ExperimentConfig()
    assert js.parse_job_args("synthetic", []) == js.Shape(d.rounds, d.ga.n_generations, d.restarts, d.ga.pop_size,
                                                          d.vocab)


def test_job_args_abbreviations_and_equals(js):
    got = js.parse_job_args("synthetic", ["--gen", "500", "--restarts=3", "--vocab", "full", "--seed", "4"])
    assert got == js.Shape(2, 500, 3, 60, "full")
    got = js.parse_job_args("synthetic", ["--pop=120", "--rounds", "3", "--firms", "500", "--out", "x"])
    assert (got.pop, got.rounds) == (120, 3)
    for bad in (["--jobs", "4"], ["--jobs=4"], ["--foo", "1"], ["--generations", "many"], ["stray"]):
        with pytest.raises(js.SizingError):
            js.parse_job_args("synthetic", bad)
    assert js.parse_job_args("synthetic", ["--jobs", "4"], allow_jobs=True) == js.parse_job_args("synthetic", [])
    assert js.parse_job_args("setup", []) is None
    assert js.parse_job_args("wrds_pull", ["--tables", "crsp.msf"]) is None


def test_synthetic_options_match_the_script(js):
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "run_synthetic_experiment.py"), "--help"],
                       cwd=REPO, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert set(re.findall(r"--[a-z][a-z-]*", r.stdout)) - {"--help"} == set(js.SYNTHETIC_OPTIONS)


def test_no_model_for_vocab(js, F, S30):
    assert js.choose(F, "synthetic", replace(S30, vocab="restricted")) is None
    assert js.choose(F, "setup", None) is None


def test_committed_model_measured_cases(js, S30, S500):
    m = js.load_model()
    assert js.choose(m, "synthetic", S30).cpus in (2, 4)
    # 500 x 3: 12 cores since the long-run core experiment (2026-12-05: efficiency 0.72 at 12; 16 unmeasured, capped).
    assert js.choose(m, "synthetic", S500).cpus == 12
    keys = [int(k) for k in m["jobs"]["synthetic"]["speedup"]]
    cands = sorted(c for c in (k + 1 if k >= 15 else k for k in keys) if c <= m["policy"]["max_cpus"])
    finish = {c: math.ceil(8 / min(8, 160 // c)) * js.estimate_s(m, "synthetic", S500, c) for c in cands}
    p = js.choose(m, "synthetic", S500, tasks=8, free=160)
    assert p.cpus == min(cands, key=lambda c: (finish[c], c))
    # Limits follow the formulas: 1.5 x estimate + 10 min, up to the minute; 1.3 x (1.5 GB + 0.35 GB per worker).
    for c in cands:
        p = js.choose(m, "synthetic", S500, cpus=c)
        limit = math.ceil((1.5 * p.estimate_s + 600) / 60) * 60
        h, mnt = divmod(limit // 60, 60)
        want = f"{h // 24}-{h % 24:02d}:{mnt:02d}:00" if h >= 24 else f"{h:02d}:{mnt:02d}:00"
        assert p.time == want
        assert p.mem == f"{math.ceil(1.3 * (1.5 + 0.35 * js.workers(c)))}G"


def test_cli_submit_protocol(js, capsys):
    rc, out, err = run_plan(js, capsys, "--", "synthetic", *S500_ARGS)
    assert rc == 0, err
    assert lines(out, "OPT ") == ["--cpus-per-task=8", "--time=01:12:00", "--mem=6G"]
    assert lines(out, "ARG ") == []
    metas = lines(out, "META ")
    assert len(metas) == 1
    meta = json.loads(metas[0])
    assert (meta["cpus"], meta["workers"], meta["tasks"], meta["estimate_s"]) == (8, 8, 1, 2455)
    assert (meta["time"], meta["mem"]) == ("01:12:00", "6G")
    assert meta["efficiency"] == pytest.approx(0.615, abs=1e-9)
    assert {"rule", "model"} <= set(meta)
    assert all(l.startswith(("SAY ", "OPT ", "ARG ", "META ")) for l in out.splitlines()), out


def test_cli_explicit_options_win(js, capsys):
    rc, out, _ = run_plan(js, capsys, "--cpus", "6", "--", "synthetic", *S500_ARGS)
    assert rc == 0
    assert lines(out, "OPT ") == ["--time=01:38:00", "--mem=5G"]
    rc, out, _ = run_plan(js, capsys, "--cpus", "6", "--time", "00:30:00", "--mem", "4G", "--", "synthetic", *S500_ARGS)
    assert rc == 0
    assert lines(out, "OPT ") == []
    assert json.loads(lines(out, "META ")[0])["cpus"] == 6
    assert any("below" in l for l in lines(out, "SAY ")), out  # 00:30:00 is under the computed 01:38:00
    rc, out, _ = run_plan(js, capsys, "--array", "0-29", "--free", "32", "--", "synthetic", *S500_ARGS)
    assert rc == 0
    assert lines(out, "OPT ")[0] == "--cpus-per-task=1"
    assert json.loads(lines(out, "META ")[0])["tasks"] == 30


def test_cli_no_model_and_errors(js, capsys):
    for job_args in (["setup"], ["synthetic", "--generations", "30"]):  # no model / no measurements for its vocab
        rc, out, _ = run_plan(js, capsys, "--", *job_args)
        assert rc == 0
        assert lines(out, "META ") == ["null"] and lines(out, "OPT ") == []
        assert any("no sizing model" in l for l in lines(out, "SAY ")), out
    rc, _, err = run_plan(js, capsys, "--", "synthetic", "--vocab", "full", "--generations", "1000000")
    assert rc == 2 and "7 days" in err
    rc, _, _ = run_plan(js, capsys, "--array", "5-2", "--", "synthetic", "--vocab", "full")
    assert rc == 2
    rc, _, err = run_plan(js, capsys, "--", "synthetic", "--vocab", "full", "--jobs", "4")
    assert rc == 2 and "--jobs" in err


def test_cli_text(js, capsys):
    rc = js.main(["plan", "--model", str(FIXTURE_PATH), "--", "synthetic", *S500_ARGS])
    out = capsys.readouterr().out
    assert rc == 0
    assert "sbatch: --cpus-per-task=8 --time=01:12:00 --mem=6G" in out.splitlines(), out


# ---- calibrate (Task 3) ----
# Truth for generated rows: fixed 30 s, 2 s per generation, the fixture's speedups. Work units are multiples of 35,
# so every elapsed time is a whole number of seconds and the fit is exact.

def shape_args(generations, restarts=1, vocab="full", extra=()):
    a = ["--rounds", "2", "--generations", str(generations), "--restarts", str(restarts)]
    return (["--vocab", vocab] if vocab != "restricted" else []) + a + list(extra)


TRUTH_RUNS = [  # (run_id, job, args, job_id, sizing)
    ("20261204-000001-synthetic-aaaaaa", "synthetic", shape_args(34), "101", None),       # U 70
    ("20261204-000002-synthetic-bbbbbb", "synthetic", shape_args(34), "102", None),
    ("20261204-000003-synthetic-cccccc", "synthetic", shape_args(34), "103", None),
    ("20261204-000004-synthetic-dddddd", "synthetic", shape_args(349), "104", None),      # U 700, array
    ("20261204-000005-synthetic-eeeeee", "synthetic", shape_args(104), "105", None),      # U 210
    ("20261204-000006-synthetic-ffffff", "synthetic", shape_args(69, 3), "106", None),    # U 420
]
TRUTH_ROWS = [  # (JobID, State, ElapsedRaw, AllocCPUS): 30 + 2 U / s(w)
    ("101", "COMPLETED", 170, 1), ("102", "COMPLETED", 58, 8), ("103", "COMPLETED", 65, 16),
    ("104_0", "COMPLETED", 730, 2), ("104_1", "COMPLETED", 730, 2), ("104_2", "COMPLETED", 730, 2),
    ("104_3", "COMPLETED", 730, 2), ("105", "COMPLETED", 150, 4), ("106", "COMPLETED", 198, 8),
]


def bundle(runs, rows):
    out = []
    for run_id, job, args, job_id, sizing in runs:
        meta = {"run_id": run_id, "job": job, "args": args, "sbatch_opts": [], "job_id": job_id, "sizing": sizing}
        out += [f"RUN {run_id}", "META " + json.dumps(meta)]
    out += [f"SACCT {j}|{state}|{t}|{c}" for j, state, t, c in rows]
    return "\n".join(out) + "\n"


def full_entry(model):
    return model["jobs"]["synthetic"]["vocab"]["full"]


def test_calibrate_recovers_parameters(js, F):
    before = copy.deepcopy(F)
    new, report = js.calibrate(F, bundle(TRUTH_RUNS, TRUTH_ROWS), "2026-12-05")
    e = full_entry(new)
    assert e["fixed_s"] == pytest.approx(30, abs=0.05)
    assert e["seconds_per_generation"] == pytest.approx(2.0, abs=1e-3)
    assert (e["runs"], e["calibrated"]) == (9, "2026-12-05")
    assert new["policy"] == F["policy"] and new["jobs"]["synthetic"]["speedup"] == F["jobs"]["synthetic"]["speedup"]
    assert F == before, "calibrate returns a new model and leaves its input alone"
    assert isinstance(report, list) and all(isinstance(l, str) for l in report)


def test_calibrate_matches_weighted_least_squares(js, F):
    runs = TRUTH_RUNS[:1] + TRUTH_RUNS[3:5]  # U 70 at 1 core, U 700 at 2, U 210 at 4: x = U / s = 70, 350, 60
    rows = [("101", "COMPLETED", 200, 1), ("104", "COMPLETED", 800, 2), ("105", "COMPLETED", 130, 4)]
    x, T = np.array([70.0, 350.0, 60.0]), np.array([200.0, 800.0, 130.0])
    (S, g), *_ = np.linalg.lstsq(np.c_[np.ones(3), x] / T[:, None], np.ones(3), rcond=None)
    assert S > 0  # the example is chosen so no clamp applies
    e = full_entry(js.calibrate(F, bundle(runs, rows), "2026-12-05")[0])
    assert e["fixed_s"] == pytest.approx(S, abs=0.05)
    assert e["seconds_per_generation"] == pytest.approx(g, abs=1e-4)


def test_calibrate_ignores_unfinished_and_other_jobs(js, F):
    base = js.calibrate(F, bundle(TRUTH_RUNS, TRUTH_ROWS), "2026-12-05")[0]
    runs = TRUTH_RUNS + [
        ("20261204-000007-synthetic-gggggg", "synthetic", shape_args(34), "107", None),
        ("20261204-000008-wrds_pull-hhhhhh", "wrds_pull", ["--tables", "crsp.msf"], "108", None),
    ]
    rows = TRUTH_ROWS + [
        ("107", "FAILED", 5, 1), ("104_4", "CANCELLED by 123", 9000, 2), ("104_5", "TIMEOUT", 99999, 2),
        ("104_6", "RUNNING", 3, 2), ("104_[7-9]", "PENDING", 0, 2), ("105", "OUT_OF_MEMORY", 1, 4),
        ("108", "COMPLETED", 19147, 2), ("999", "COMPLETED", 5, 1),
    ]
    assert js.calibrate(F, bundle(runs, rows), "2026-12-05")[0] == base


def test_calibrate_clamps_negative_fixed_cost(js, F):
    runs = [TRUTH_RUNS[0], TRUTH_RUNS[3]]
    rows = [("101", "COMPLETED", 100, 1), ("104", "COMPLETED", 1500, 1)]  # S + 70 g = 100, S + 700 g = 1500: S < 0
    x, T = np.array([70.0, 700.0]), np.array([100.0, 1500.0])
    g = (x / T).sum() / ((x / T) ** 2).sum()  # weighted least squares through the origin
    e = full_entry(js.calibrate(F, bundle(runs, rows), "2026-12-05")[0])
    assert e["fixed_s"] == 0
    assert e["seconds_per_generation"] == pytest.approx(g, abs=1e-4)


def test_calibrate_keeps_vocab_with_too_few_runs(js, F):
    runs = [TRUTH_RUNS[0], ("20261204-000009-synthetic-iiiiii", "synthetic", shape_args(34, vocab="restricted"),
                            "109", None)]
    rows = [("101", "COMPLETED", 170, 1), ("109", "COMPLETED", 90, 1)]
    new, report = js.calibrate(F, bundle(runs, rows), "2026-12-05")
    assert full_entry(new) == full_entry(F), "one full-vocab shape cannot fit two parameters"
    assert "restricted" not in new["jobs"]["synthetic"]["vocab"]
    assert any("restricted" in l for l in report) and any("full" in l for l in report)


def test_calibrate_creates_vocab_with_enough_runs(js, F):
    runs = [(f"20261204-00001{i}-synthetic-r{i}", "synthetic", shape_args(g, vocab="restricted"), f"11{i}", None)
            for i, g in enumerate([34, 349])]
    rows = [("110", "COMPLETED", 100, 1), ("111", "COMPLETED", 730, 1)]  # 30 + 1 x 70, 30 + 1 x 700
    e = js.calibrate(F, bundle(runs, rows), "2026-12-05")[0]["jobs"]["synthetic"]["vocab"]["restricted"]
    assert e["fixed_s"] == pytest.approx(30, abs=0.05)
    assert e["seconds_per_generation"] == pytest.approx(1.0, abs=1e-3)
    assert (e["runs"], e["calibrated"]) == (2, "2026-12-05")


def test_calibrate_uses_explicit_jobs_for_workers(js, F):
    runs = [TRUTH_RUNS[0], TRUTH_RUNS[3],
            ("20261204-000020-synthetic-jjjjjj", "synthetic", shape_args(34, extra=["--jobs", "8"]), "120", None)]
    rows = [("101", "COMPLETED", 170, 1), ("104", "COMPLETED", 730, 2), ("120", "COMPLETED", 58, 16)]  # s(8) = 5
    e = full_entry(js.calibrate(F, bundle(runs, rows), "2026-12-05")[0])
    assert e["fixed_s"] == pytest.approx(30, abs=0.05)
    assert e["seconds_per_generation"] == pytest.approx(2.0, abs=1e-3)


def test_calibrate_reports_estimate_against_actual(js, F):
    run_id = "20261204-000030-synthetic-kkkkkk"
    runs = TRUTH_RUNS + [(run_id, "synthetic", shape_args(34), "130", {"cpus": 1, "estimate_s": 1000})]
    rows = TRUTH_ROWS + [("130", "COMPLETED", 1200, 1)]
    _, report = js.calibrate(F, bundle(runs, rows), "2026-12-05")
    assert any(run_id in l and "1000" in l and "1200" in l for l in report), report


def test_calibrate_cli_writes_model_only_on_change(js, tmp_path, monkeypatch, capsys):
    model = tmp_path / "sizing.json"
    model.write_text(FIXTURE_PATH.read_text())
    argv = ["calibrate", "--model", str(model), "--today", "2026-12-05"]
    monkeypatch.setattr(sys, "stdin", io.StringIO(bundle(TRUTH_RUNS, TRUTH_ROWS)))
    assert js.main(argv) == 0
    out = capsys.readouterr().out
    text = model.read_text()
    assert full_entry(json.loads(text))["fixed_s"] == pytest.approx(30, abs=0.05)
    assert text == json.dumps(json.loads(text), indent=2) + "\n"
    assert out.splitlines()[-1] == f"updated {model}: review and commit it"
    os.utime(model, (0, 0))
    monkeypatch.setattr(sys, "stdin", io.StringIO(bundle(TRUTH_RUNS, TRUTH_ROWS)))
    assert js.main(argv) == 0
    assert capsys.readouterr().out.splitlines()[-1] == f"unchanged {model}"
    assert model.stat().st_mtime == 0 and model.read_text() == text
