"""scripts/sherlock, the one command for running jobs on Sherlock (docs/superpowers/specs/2026-12-03-sherlock-runs-design.md).

Every test runs the real script in local mode (SHERLOCK_LOCAL=1): the "remote" project, work and secrets locations are
temp dirs, and fake sbatch/squeue/sacct on PATH record how they were called.
"""
import json
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "sherlock"
NEVER_SENT = [".env", "f251988.pdf", "data", "results", "external", ".venv", ".superpowers", ".pytest_cache"]

FAKE_SBATCH = """#!/usr/bin/env bash
printf '%s\\n' "$@" > "$FAKE_LOG/sbatch-$$-$RANDOM.args"
for a in "$@"; do [ "$a" = --parsable ] && { echo 4242; exit 0; }; done
echo "Submitted batch job 4242"
"""
FAKE_QUERY = """#!/usr/bin/env bash
echo "$(basename "$0") $*" >> "$FAKE_LOG/queries"
echo "FAKE-$(basename "$0" | tr a-z A-Z) $*"
"""


class Sherlock:
    def __init__(self, tmp_path):
        self.tmp = tmp_path
        self.project = tmp_path / "remote" / "project"
        self.work = tmp_path / "remote" / "work"
        self.secrets = tmp_path / "remote" / "home" / ".config" / "theory_induction" / "env"
        self.fetched = tmp_path / "fetched"
        self.calls = tmp_path / "calls"
        self.calls.mkdir()
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        for name, body in [("sbatch", FAKE_SBATCH), ("squeue", FAKE_QUERY), ("sacct", FAKE_QUERY)]:
            (bin_dir / name).write_text(body)
            (bin_dir / name).chmod(0o755)
        self.env = {**os.environ, "SHERLOCK_LOCAL": "1", "SHERLOCK_ROOT": str(self.project),
                    "SHERLOCK_WORK": str(self.work), "SHERLOCK_SECRETS": str(self.secrets),
                    "SHERLOCK_FETCH_DIR": str(self.fetched), "FAKE_LOG": str(self.calls),
                    "PATH": f"{bin_dir}:{os.environ['PATH']}"}

    def run(self, *args, script=SCRIPT, env=None):
        return subprocess.run([str(script), *args], cwd=REPO, env={**self.env, **(env or {})},
                              capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=120)

    def sbatch_calls(self):
        return [p.read_text().splitlines() for p in sorted(self.calls.glob("sbatch-*.args"))]

    def submitted(self, r):
        """(run_id, run_dir) from a successful submit's output."""
        assert r.returncode == 0, r.stdout + r.stderr
        m = re.search(r"run (\S+) job (\d+)", r.stdout)
        assert m, r.stdout
        assert m.group(2) == "4242"
        return m.group(1), self.work / "runs" / m.group(1)


@pytest.fixture
def sh(tmp_path):
    return Sherlock(tmp_path)


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def split_call(call, script_path):
    """sbatch argv -> ({option: value}, job args after the script)."""
    i = call.index(str(script_path))
    opts, before = {}, call[:i]
    j = 0
    while j < len(before):
        a = before[j]
        if a.startswith("--") and "=" in a:
            k, v = a.split("=", 1)
            opts[k] = v
        elif a.startswith("-") and j + 1 < len(before) and not before[j + 1].startswith("-"):
            opts[a] = before[j + 1]
            j += 1
        else:
            opts[a] = None
        j += 1
    return opts, call[i + 1:]


def assert_nothing_secret(root):
    for name in NEVER_SENT:
        assert not (root / name).exists(), f"{name} was sent to {root}"
    assert not list(root.rglob("__pycache__")), "__pycache__ was sent"


# ---- push ----

def test_push_sends_code_and_git(sh):
    r = sh.run("push")
    assert r.returncode == 0, r.stdout + r.stderr
    for rel in ["src/theory_induction/search.py", "scripts/sherlock", "scripts/eval", "jobs/synthetic.sbatch",
                "pyproject.toml", "uv.lock", ".git/HEAD"]:
        assert (sh.project / rel).exists(), rel
    assert git(sh.project, "rev-parse", "HEAD") == git(REPO, "rev-parse", "HEAD")


def test_push_skips_git_worktree_metadata(sh, fake_repo):
    """.git/worktrees/ is local bookkeeping that changes while agents work; rsync must not try to send it."""
    subprocess.run(["git", "init", "-q", str(fake_repo)], check=True)
    meta = fake_repo / ".git" / "worktrees" / "agent-x"
    meta.mkdir(parents=True)
    (meta / "locked").write_text("in use\n")
    (meta / "HEAD").write_text("ref: refs/heads/x\n")
    r = sh.run("push", script=fake_repo / "scripts" / "sherlock")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (sh.project / ".git" / "HEAD").exists()
    assert not (sh.project / ".git" / "worktrees").exists()


def test_push_never_sends_secrets_or_data(sh):
    r = sh.run("push")
    assert r.returncode == 0, r.stdout + r.stderr
    assert_nothing_secret(sh.project)


@pytest.fixture
def fake_repo(tmp_path):
    """A repo with every kind of file push must hold back, and no .gitignore to lean on."""
    repo = tmp_path / "fake"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy2(SCRIPT, repo / "scripts" / "sherlock")
    files = {
        ".env": "OPEN_ROUTER_KEY=sk-test-secret-123\n",
        "f251988.pdf": "%PDF unreleased",
        "data/raw/ibes.parquet": "raw",
        "results/r.json": "{}",
        "external/zzl/a.py": "x = 1\n",
        ".venv/bin/python": "",
        ".superpowers/sdd/progress.md": "",
        ".pytest_cache/v": "",
        "src/pkg/__pycache__/m.cpython-312.pyc": "",
        "src/pkg/m.py": "x = 1\n",
        "notes with spaces.md": "kept\n",
    }
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    git(repo, "init", "-q")
    return repo


def test_push_excludes_secrets_without_gitignore(sh, fake_repo):
    r = sh.run("push", script=fake_repo / "scripts" / "sherlock")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (sh.project / "src" / "pkg" / "m.py").exists()
    assert (sh.project / "notes with spaces.md").read_text() == "kept\n"
    assert_nothing_secret(sh.project)


def test_push_keeps_remote_data_venv_results_and_removes_stale_code(sh):
    keep = ["data/raw/ibes.parquet", ".venv/bin/marker", "results/keep.json", ".image/python.sif"]
    stale = sh.project / "src" / "theory_induction" / "stale_module.py"
    for rel in keep:
        (sh.project / rel).parent.mkdir(parents=True, exist_ok=True)
        (sh.project / rel).write_text("precious")
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("old = 1\n")
    r = sh.run("push")
    assert r.returncode == 0, r.stdout + r.stderr
    for rel in keep:
        assert (sh.project / rel).read_text() == "precious", rel
    assert not stale.exists()


# ---- submit ----

def test_submit_creates_run_dir_and_calls_sbatch(sh):
    run_id, run_dir = sh.submitted(sh.run("submit", "synthetic", "--generations", "5"))
    assert re.fullmatch(r"\d{8}-\d{6}-synthetic-\S+", run_id), run_id
    assert (sh.project / "src" / "theory_induction" / "search.py").exists(), "submit pushes first"
    assert (run_dir / "job.sbatch").read_text() == (REPO / "jobs" / "synthetic.sbatch").read_text()
    assert (run_dir / "code" / "src" / "theory_induction" / "search.py").exists()
    assert_nothing_secret(run_dir / "code")
    assert not (run_dir / "code" / ".git").exists()

    calls = sh.sbatch_calls()
    assert len(calls) == 1
    opts, job_args = split_call(calls[0], run_dir / "job.sbatch")
    assert job_args == ["--generations", "5"]
    output = opts.get("--output") or opts.get("-o")
    assert output and output.startswith(str(run_dir)), opts
    export = opts.get("--export") or ""
    for item in [f"RUN_DIR={run_dir}", f"PROJECT={sh.project}", f"WORK={sh.work}"]:
        assert item in export.split(","), export


def test_submit_meta_records_commit_and_dirty_state(sh):
    run_id, run_dir = sh.submitted(sh.run("submit", "synthetic", "--generations", "5"))
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["run_id"] == run_id
    assert meta["job"] == "synthetic"
    assert meta["args"] == ["--generations", "5"]
    assert str(meta["job_id"]) == "4242"
    assert meta["commit"] == git(REPO, "rev-parse", "HEAD")
    dirty = bool(git(REPO, "status", "--porcelain"))
    assert meta["dirty"] is dirty
    diff = run_dir / "code.diff"
    assert diff.exists()
    if dirty:
        assert diff.read_text().strip()


def test_submit_snapshot_is_independent_of_later_push(sh):
    _, run_dir = sh.submitted(sh.run("submit", "synthetic"))
    pushed = sh.project / "src" / "theory_induction" / "search.py"
    pushed.write_text("# a later push changed this\n")
    snap = run_dir / "code" / "src" / "theory_induction" / "search.py"
    assert snap.read_text() == (REPO / "src" / "theory_induction" / "search.py").read_text()
    template = (REPO / "jobs" / "synthetic.sbatch").read_text()
    assert "$RUN_DIR/code" in template or "${RUN_DIR}/code" in template, "the job must run the snapshot"


def test_submit_forwards_sbatch_options(sh):
    r = sh.run("submit", "--array", "0-3", "--time", "01:00:00", "--dependency", "afterok:99", "synthetic",
               "--generations", "5")
    _, run_dir = sh.submitted(r)
    opts, job_args = split_call(sh.sbatch_calls()[0], run_dir / "job.sbatch")
    assert opts.get("--array") == "0-3"
    assert opts.get("--time") == "01:00:00"
    assert opts.get("--dependency") == "afterok:99"
    assert job_args == ["--generations", "5"]
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["sbatch_opts"] == ["--array", "0-3", "--time", "01:00:00", "--dependency", "afterok:99"]


def test_submit_mails_the_submitting_user(sh):
    """END/FAIL mail goes to <Sherlock username>@stanford.edu, resolved on Sherlock: no address in the public repo."""
    _, run_dir = sh.submitted(sh.run("submit", "synthetic"))
    opts, _ = split_call(sh.sbatch_calls()[0], run_dir / "job.sbatch")
    assert opts.get("--mail-user") == f"{os.environ['USER']}@stanford.edu", opts


@pytest.mark.parametrize("wait", ["--wait", "-W"])
def test_submit_refuses_to_wait_on_the_laptop(sh, wait):
    """Jobs must never depend on the laptop staying open: no sbatch --wait; chain stages with --dependency."""
    r = sh.run("submit", wait, "synthetic")
    assert r.returncode == 2
    assert "--dependency" in r.stdout + r.stderr
    assert sh.sbatch_calls() == []


def test_submit_unknown_job_submits_nothing(sh):
    r = sh.run("submit", "nope", "--x", "1")
    assert r.returncode == 2
    out = r.stdout + r.stderr
    assert "synthetic" in out and "setup" in out, out
    assert sh.sbatch_calls() == []
    assert not (sh.work / "runs").exists() or not any((sh.work / "runs").iterdir())


def test_run_ids_do_not_collide(sh):
    first, d1 = sh.submitted(sh.run("submit", "synthetic"))
    second, d2 = sh.submitted(sh.run("submit", "synthetic"))
    assert first != second and d1.is_dir() and d2.is_dir()


def test_setup_submits_setup_job(sh):
    run_id, run_dir = sh.submitted(sh.run("setup"))
    assert "-setup-" in run_id
    assert (run_dir / "job.sbatch").read_text() == (REPO / "jobs" / "setup.sbatch").read_text()
    assert len(sh.sbatch_calls()) == 1


def test_py_job_runs_a_repo_script_from_the_run_snapshot(sh):
    """`submit py scripts/X.py ARGS`: one generic job for short stages (e.g. training the gate)."""
    text = (REPO / "jobs" / "py.sbatch").read_text()
    assert '"$RUN_DIR/code/$script"' in text and 'PYTHONPATH="$RUN_DIR/code/src"' in text
    assert "scripts/*" in text  # only repo scripts, never an arbitrary path
    r = sh.run("submit", "py", "scripts/train_gate.py", "--labels", "/x/labels.jsonl", "--out", "out/gate.pkl")
    run_id, run_dir = sh.submitted(r)
    args = sh.sbatch_calls()[-1]
    assert args[-4:] == ["--labels", "/x/labels.jsonl", "--out", "out/gate.pkl"]
    assert "scripts/train_gate.py" in args


def test_peek_digests_a_run_on_the_remote_side(sh):
    assert sh.run("push").returncode == 0
    run_dir = sh.work / "runs" / "20261205-000000-induction-AbCdEf"
    (run_dir / "out").mkdir(parents=True)
    (run_dir / "meta.json").write_text(json.dumps({"run_id": run_dir.name, "job": "induction", "args": []}))
    (run_dir / "slurm-1.out").write_text("[  5s] round 1 gen 25/500 best R2 0.2000\n")
    r = sh.run("peek", run_dir.name)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "induction" in r.stdout and "best R2 0.2000" in r.stdout


def test_every_job_template_sets_time_and_partition():
    templates = sorted((REPO / "jobs").glob("*.sbatch"))
    assert {t.stem for t in templates} >= {"setup", "synthetic"}
    for t in templates:
        directives = " ".join(l for l in t.read_text().splitlines() if l.startswith("#SBATCH"))
        assert re.search(r"(^|\s)(-t|--time)[ =]\S", directives), f"{t.name}: no time limit"
        assert re.search(r"(^|\s)(-p|--partition)[ =]\S", directives), f"{t.name}: no partition"
        mail = re.search(r"--mail-type[ =](\S+)", directives)
        assert mail and {"END", "FAIL"} <= set(mail.group(1).split(",")), f"{t.name}: no END,FAIL mail"
        assert "_env.sh" in t.read_text(), f"{t.name}: must use the contained-env prologue"
    # Sherlock is CentOS 7 (glibc 2.17) and the locked wheels need glibc >= 2.24, so Python runs in a container:
    # an image pinned by digest, the project's .venv built inside it, caches in the work dir.
    prologue = (REPO / "jobs" / "_env.sh").read_text()
    for needle in ["apptainer exec", "@sha256:", ".venv/bin/", "UV_PYTHON_DOWNLOADS=never", "UV_CACHE_DIR",
                   "APPTAINER_CACHEDIR"]:
        assert needle in prologue, needle
    assert not re.search(r"^\s*ml\s+(python|uv)/", prologue, re.M), "the host's Python/uv modules can't run the lockfile"


# ---- status, log, fetch ----

def test_status_runs_squeue_and_sacct_once(sh):
    r = sh.run("status")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "FAKE-SQUEUE" in r.stdout and "FAKE-SACCT" in r.stdout
    queries = (sh.calls / "queries").read_text().splitlines()
    assert sorted(q.split()[0] for q in queries) == ["sacct", "squeue"]
    assert "--me" in next(q for q in queries if q.startswith("squeue")).split()


def write_out(run_dir, name, lines):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / name).write_text("".join(f"{l}\n" for l in lines))


def test_log_tails_newest_run(sh):
    runs = sh.work / "runs"
    newer, older = runs / "20261203-000000-synthetic-b", runs / "20261201-000000-synthetic-a"
    write_out(newer, "slurm-2_0.out", [f"line {i}" for i in range(30)])  # created first: newest by name, not mtime
    write_out(newer, "slurm-2_1.out", ["second task"])
    write_out(older, "slurm-1_0.out", [f"old {i}" for i in range(30)])
    r = sh.run("log")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "line 29" in r.stdout and "line 10" in r.stdout and "line 9\n" not in r.stdout
    assert "second task" in r.stdout and "slurm-2_0.out" in r.stdout and "slurm-2_1.out" in r.stdout
    assert "old" not in r.stdout
    assert "old 29" in sh.run("log", older.name).stdout


def test_fetch_skips_code_and_big_files(sh):
    run_dir = sh.work / "runs" / "20261203-000000-synthetic-x"
    write_out(run_dir, "meta.json", ["{}"])
    write_out(run_dir, "slurm-1_0.out", ["done"])
    write_out(run_dir / "out", "report.json", ["{}"])
    write_out(run_dir / "code" / "src", "x.py", ["x = 1"])
    with open(run_dir / "out" / "big.bin", "wb") as f:
        f.truncate(101 * 1024 * 1024)
    r = sh.run("fetch", run_dir.name)
    assert r.returncode == 0, r.stdout + r.stderr
    got = sh.fetched / run_dir.name
    for rel in ["meta.json", "slurm-1_0.out", "out/report.json"]:
        assert (got / rel).exists(), rel
    assert not (got / "code").exists()
    assert not (got / "out" / "big.bin").exists()
    assert "big.bin" in r.stdout + r.stderr, "say what was skipped"


# ---- secrets, connection ----

def test_secrets_mode_600_and_never_printed(sh, fake_repo):
    r = sh.run("secrets", script=fake_repo / "scripts" / "sherlock")
    assert r.returncode == 0, r.stdout + r.stderr
    assert sh.secrets.read_text() == (fake_repo / ".env").read_text()
    assert stat.S_IMODE(sh.secrets.stat().st_mode) == 0o600
    assert stat.S_IMODE(sh.secrets.parent.stat().st_mode) & 0o077 == 0
    assert "sk-test-secret-123" not in r.stdout + r.stderr


def test_secrets_sends_only_allow_listed_keys(sh, fake_repo):
    (fake_repo / ".env").write_text("STANFORD_EMAIL=someone@example.edu\nOPEN_ROUTER_KEY=sk-test-secret-123\n"
                                    "STANFORD_PASSWORD=pw-should-never-leave\nWRDS_PASSWORD=wrds-pw-never\n")
    r = sh.run("secrets", script=fake_repo / "scripts" / "sherlock")
    assert r.returncode == 0, r.stdout + r.stderr
    assert sh.secrets.read_text() == "OPEN_ROUTER_KEY=sk-test-secret-123\n"
    out = r.stdout + r.stderr
    assert "OPEN_ROUTER_KEY" in out  # says which keys it sent
    for value in ("sk-test-secret-123", "pw-should-never-leave", "wrds-pw-never", "someone@example.edu"):
        assert value not in out


def test_secrets_refuses_without_an_allow_listed_key(sh, fake_repo):
    (fake_repo / ".env").write_text("WRDS_PASSWORD=wrds-pw-never\n")
    r = sh.run("secrets", script=fake_repo / "scripts" / "sherlock")
    assert r.returncode != 0
    assert not sh.secrets.exists()
    assert "wrds-pw-never" not in r.stdout + r.stderr


def test_missing_ssh_master_gives_clear_error(sh):
    env = {k: v for k, v in sh.env.items() if k != "SHERLOCK_LOCAL"}
    env["SHERLOCK_HOST"] = "ti-test-no-such-host"
    r = subprocess.run([str(SCRIPT), "status"], cwd=REPO, env=env, capture_output=True, text=True,
                       stdin=subprocess.DEVNULL, timeout=30)
    assert r.returncode == 3
    assert "ssh -fN" in r.stdout + r.stderr


# ---- plan, submit --auto, calibrate (docs/superpowers/plans/2026-12-04-job-sizing.md) ----
# The fixture model (tests/sizing_fixture.json) sizes 2 rounds x 500 generations x 3 restarts at 8 cores,
# 01:12:00 and 6G (worked out in tests/test_job_sizing.py).

SIZING_FIXTURE = REPO / "tests" / "sizing_fixture.json"
SIZED = {"SHERLOCK_SIZING": str(SIZING_FIXTURE)}
S500_ARGS = ["--vocab", "full", "--generations", "500", "--restarts", "3"]


def before_script(call, run_dir):
    return call[:call.index(str(run_dir / "job.sbatch"))]


def count_opt(before, long, short):
    return sum(a == long or a.startswith(long + "=") or a == short or (a.startswith(short) and len(a) > 2)
               for a in before)


def test_usage_lists_sizing_commands(sh):
    r = sh.run("help")
    assert r.returncode == 0
    for word in ["plan", "--auto", "--free", "calibrate", "SHERLOCK_SIZING"]:
        assert word in r.stdout, word


def test_plan_needs_no_connection(sh):
    env = {k: v for k, v in sh.env.items() if k != "SHERLOCK_LOCAL"}
    env.update(SHERLOCK_HOST="no-such-host.invalid", **SIZED)
    r = subprocess.run([str(SCRIPT), "plan", "synthetic", *S500_ARGS], cwd=REPO, env=env, capture_output=True,
                       text=True, stdin=subprocess.DEVNULL, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "sbatch: --cpus-per-task=8 --time=01:12:00 --mem=6G" in r.stdout.splitlines(), r.stdout
    assert sh.sbatch_calls() == []


def test_submit_auto_sets_cpus_time_mem(sh):
    _, run_dir = sh.submitted(sh.run("submit", "--auto", "synthetic", *S500_ARGS, env=SIZED))
    call = sh.sbatch_calls()[0]
    before = before_script(call, run_dir)
    for opt in ["--cpus-per-task=8", "--time=01:12:00", "--mem=6G"]:
        assert before.count(opt) == 1, before
    assert count_opt(before, "--cpus-per-task", "-c") == 1 and count_opt(before, "--time", "-t") == 1
    assert not any(a.startswith(("--auto", "--free")) for a in call), call
    _, job_args = split_call(call, run_dir / "job.sbatch")
    assert job_args == S500_ARGS
    meta = json.loads((run_dir / "meta.json").read_text())
    assert (meta["sizing"]["cpus"], meta["sizing"]["estimate_s"]) == (8, 2455)
    assert "--auto" not in meta["sbatch_opts"] and "--cpus-per-task=8" in meta["sbatch_opts"]


def test_submit_auto_keeps_explicit_options(sh):
    r = sh.run("submit", "--auto", "--cpus-per-task", "6", "--time", "00:30:00", "synthetic", *S500_ARGS, env=SIZED)
    _, run_dir = sh.submitted(r)
    call = sh.sbatch_calls()[0]
    before = before_script(call, run_dir)
    assert count_opt(before, "--cpus-per-task", "-c") == 1 and count_opt(before, "--time", "-t") == 1, before
    opts, _ = split_call(call, run_dir / "job.sbatch")
    assert (opts["--cpus-per-task"], opts["--time"], opts["--mem"]) == ("6", "00:30:00", "5G")
    assert "below" in r.stdout, r.stdout


@pytest.mark.parametrize("cpus", [["-c", "6"], ["-c6"], ["--cpus-per-task=6"], ["--cpus-per-task", "6"]])
def test_submit_auto_reads_every_cpus_spelling(sh, cpus):
    _, run_dir = sh.submitted(sh.run("submit", "--auto", *cpus, "synthetic", *S500_ARGS, env=SIZED))
    before = before_script(sh.sbatch_calls()[0], run_dir)
    assert count_opt(before, "--cpus-per-task", "-c") == 1, before
    assert "--time=01:38:00" in before and "--mem=5G" in before, before


def test_submit_auto_array_uses_free_cores(sh):
    r = sh.run("submit", "--auto", "--free", "32", "--array", "0-29", "synthetic", *S500_ARGS, env=SIZED)
    _, run_dir = sh.submitted(r)
    call = sh.sbatch_calls()[0]
    before = before_script(call, run_dir)
    assert "--cpus-per-task=1" in before, before
    assert "--free" not in before and "32" not in before, before
    opts, _ = split_call(call, run_dir / "job.sbatch")
    assert opts["--array"] == "0-29"
    assert json.loads((run_dir / "meta.json").read_text())["sizing"]["tasks"] == 30


def test_submit_auto_16_cores_runs_15_workers(sh):
    _, run_dir = sh.submitted(sh.run("submit", "--auto", "-c", "16", "synthetic", *S500_ARGS, env=SIZED))
    call = sh.sbatch_calls()[0]
    opts, job_args = split_call(call, run_dir / "job.sbatch")
    assert job_args == S500_ARGS + ["--jobs", "15"]
    assert opts["--mem"] == "9G"
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["args"] == S500_ARGS + ["--jobs", "15"] and meta["sizing"]["workers"] == 15


def test_submit_without_auto_records_null_sizing(sh):
    _, run_dir = sh.submitted(sh.run("submit", "synthetic", *S500_ARGS, env=SIZED))
    meta = json.loads((run_dir / "meta.json").read_text())
    assert "sizing" in meta and meta["sizing"] is None
    before = before_script(sh.sbatch_calls()[0], run_dir)
    assert count_opt(before, "--cpus-per-task", "-c") == 0 and count_opt(before, "--time", "-t") == 0
    assert not any(a.startswith("--mem") for a in before), before


def test_submit_auto_too_long_submits_nothing(sh):
    r = sh.run("submit", "--auto", "synthetic", "--vocab", "full", "--generations", "1000000", env=SIZED)
    assert r.returncode == 2
    assert "7 days" in r.stdout + r.stderr
    assert sh.sbatch_calls() == []
    assert not (sh.work / "runs").exists() or not any((sh.work / "runs").iterdir())
    assert not (sh.project / "scripts").exists(), "nothing is pushed when the plan fails"


def test_submit_auto_job_without_model(sh):
    r = sh.run("submit", "--auto", "setup", env=SIZED)
    _, run_dir = sh.submitted(r)
    before = before_script(sh.sbatch_calls()[0], run_dir)
    assert count_opt(before, "--cpus-per-task", "-c") == 0 and count_opt(before, "--time", "-t") == 0
    assert not any(a.startswith("--mem") for a in before), before
    assert "no sizing model" in r.stdout
    assert json.loads((run_dir / "meta.json").read_text())["sizing"] is None


def test_free_needs_auto(sh):
    r = sh.run("submit", "--free", "32", "synthetic", env=SIZED)
    assert r.returncode == 2
    assert "--auto" in r.stdout + r.stderr
    assert sh.sbatch_calls() == []


def test_calibrate_collects_meta_and_sacct(sh, tmp_path):
    model = tmp_path / "sizing.json"
    model.write_text(SIZING_FIXTURE.read_text())
    runs = sh.work / "runs"
    for run_id, gens, job_id in [("20261204-000001-synthetic-aaaaaa", 34, "101"),
                                 ("20261204-000004-synthetic-dddddd", 349, "104")]:
        args = ["--vocab", "full", "--rounds", "2", "--generations", str(gens), "--restarts", "1"]
        meta = {"run_id": run_id, "job": "synthetic", "args": args, "sbatch_opts": [], "job_id": job_id}
        write_out(runs / run_id, "meta.json", json.dumps(meta, indent=2).splitlines())
    (runs / "20261204-000009-synthetic-nometa").mkdir()  # submit failed before meta.json: skipped
    rows = tmp_path / "sacct-rows"
    rows.write_text("101|COMPLETED|170|1\n104_0|COMPLETED|730|2\n104_1|COMPLETED|730|2\n")
    fake = sh.tmp / "bin" / "sacct"
    fake.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$FAKE_LOG/sacct.args"\ncat "$FAKE_SACCT_ROWS"\n')
    fake.chmod(0o755)
    r = sh.run("calibrate", env={"SHERLOCK_SIZING": str(model), "FAKE_SACCT_ROWS": str(rows)})
    assert r.returncode == 0, r.stdout + r.stderr
    e = json.loads(model.read_text())["jobs"]["synthetic"]["vocab"]["full"]
    assert e["fixed_s"] == pytest.approx(30, abs=0.05) and e["seconds_per_generation"] == pytest.approx(2.0, abs=1e-3)
    assert "review and commit" in r.stdout
    argv = (sh.calls / "sacct.args").read_text().splitlines()
    assert "-X" in argv and "-P" in argv and "-n" in argv
    assert set(argv[argv.index("-j") + 1].split(",")) == {"101", "104"}, argv
