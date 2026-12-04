"""scripts/eval, the one command for running evals (docs/superpowers/specs/2026-12-02-eval-loop-design.md).

Each test runs the real script on a throwaway test file in tmp_path, never on the repo's own suite.
"""
import os
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
EVAL = REPO / "scripts" / "eval"

PROBE = '''
import warnings
import pytest

def test_ok():
    pass

def test_also_ok():
    pass

def test_bad():
    raise AssertionError("x" * 150 + "END")

def test_warns():
    warnings.warn("overflow", RuntimeWarning)

@pytest.mark.slow
def test_marked_slow():
    pass
'''


@pytest.fixture
def probe(tmp_path):
    path = tmp_path / "probe" / "test_probe.py"
    path.parent.mkdir()
    path.write_text(PROBE)
    return path


def run(tmp_path, *args, cwd=REPO, **env):
    env = {**os.environ, "EVAL_LOG_DIR": str(tmp_path / "logs"), **env}
    return subprocess.run([str(EVAL), *map(str, args)], cwd=cwd, env=env, capture_output=True, text=True)


def log_path(stdout):
    m = re.search(r"log: (.+)$", stdout, re.MULTILINE)
    assert m, stdout
    return Path(m.group(1))


def test_pass_prints_counts_and_log(tmp_path, probe):
    r = run(tmp_path, f"{probe}::test_ok")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "1 passed" in r.stdout
    log = log_path(r.stdout)
    assert log.parent == tmp_path / "logs"
    assert "test_probe.test_ok" in log.name
    assert "1 passed" in log.read_text()
    assert (tmp_path / "logs" / "latest.log").read_text() == log.read_text()


def test_failure_line_is_untruncated(tmp_path, probe):
    r = run(tmp_path, f"{probe}::test_bad")
    assert r.returncode == 1
    assert any(line.startswith("FAILED") and line.endswith("END") for line in r.stdout.splitlines()), r.stdout


def test_runtime_warning_fails(tmp_path, probe):
    assert run(tmp_path, f"{probe}::test_warns").returncode == 1


def test_fast_and_slow_modes_filter_on_the_marker(tmp_path, probe):
    fast = run(tmp_path, "fast", probe, "-k", "ok or marked")
    assert fast.returncode == 0 and "2 passed, 3 deselected" in fast.stdout, fast.stdout
    slow = run(tmp_path, "slow", probe)
    assert slow.returncode == 0 and "1 passed, 4 deselected" in slow.stdout, slow.stdout


def test_quoted_k_expression(tmp_path, probe):
    r = run(tmp_path, probe, "-k", "test_ok or test_also_ok")
    assert r.returncode == 0 and "2 passed" in r.stdout, r.stdout


def test_runs_from_other_cwd(tmp_path, probe):
    r = run(tmp_path, f"{probe}::test_ok", cwd=tmp_path)
    assert r.returncode == 0 and "1 passed" in r.stdout, r.stdout + r.stderr


def test_logs_do_not_collide(tmp_path, probe):
    first = log_path(run(tmp_path, f"{probe}::test_ok").stdout)
    second = log_path(run(tmp_path, f"{probe}::test_ok").stdout)
    assert first != second and first.exists() and second.exists()


def test_long_failure_list_is_capped(tmp_path):
    many = tmp_path / "test_many.py"
    many.write_text("import pytest\n\n@pytest.mark.parametrize('i', range(25))\ndef test_f(i):\n    assert False\n")
    r = run(tmp_path, many)
    assert r.returncode == 1
    assert sum(line.startswith("FAILED") for line in r.stdout.splitlines()) == 20
    assert "... and 5 more FAILED/ERROR lines in the log" in r.stdout


def test_usage_error(tmp_path):
    r = run(tmp_path, tmp_path / "nope.py")
    assert r.returncode == 4
    assert any(line.startswith("ERROR") for line in r.stdout.splitlines()), r.stdout


def test_nothing_collected_is_not_a_pass(tmp_path, probe):
    r = run(tmp_path, probe, "-k", "nomatch")
    assert r.returncode == 5
    assert "ERROR: no tests collected" in r.stdout


def test_captured_error_output_stays_out_of_summary(tmp_path):
    noisy = tmp_path / "test_noisy.py"
    noisy.write_text(
        "import logging\n\n"
        "def test_noisy():\n"
        "    print('ERROR: printed by the test')\n"
        "    for i in range(25):\n"
        "        logging.getLogger('fit').error('candidate %d diverged', i)\n"
        "    assert False, 'real failure'\n"
    )
    r = run(tmp_path, noisy)
    lines = r.stdout.splitlines()
    assert [l for l in lines if l.startswith(("FAILED", "ERROR"))] == [
        next(l for l in lines if l.startswith("FAILED"))
    ], r.stdout
    assert "real failure" in lines[0]


def test_interrupt_is_not_a_pass(tmp_path):
    t = tmp_path / "test_interrupt.py"
    t.write_text("def test_a():\n    pass\n\ndef test_b():\n    raise KeyboardInterrupt\n")
    r = run(tmp_path, t)
    assert r.returncode == 2
    assert "ERROR: interrupted (exit 2)" in r.stdout


def test_internal_error_is_not_a_pass(tmp_path):
    d = tmp_path / "internal"
    d.mkdir()
    (d / "conftest.py").write_text("def pytest_collection_modifyitems(items):\n    raise RuntimeError('boom')\n")
    (d / "test_x.py").write_text("def test_x():\n    pass\n")
    r = run(tmp_path, d)
    assert r.returncode == 3
    line = next(l for l in r.stdout.splitlines() if l.startswith("ERROR: internal error (exit 3)"))
    assert "boom" in line


@pytest.fixture
def git_repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "t.txt").write_text("a\n")
    (repo / "src" / "theory_induction").mkdir(parents=True)
    (repo / "src" / "theory_induction" / "synth.py").write_text("noise_sd = 1.5\n")

    def git(*args):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)

    git("init", "-q")
    git("add", ".")
    git.commit = lambda msg: git("-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
                                 "commit", "-qam", msg)
    git.commit("base")
    return repo, git


def integrity_line(stdout):
    return next((l for l in stdout.splitlines() if l.startswith("eval files changed")), None)


def test_eval_integrity_line(tmp_path, probe, git_repo):
    repo, _ = git_repo
    clean = run(tmp_path, f"{probe}::test_ok", EVAL_GIT_ROOT=str(repo))
    assert integrity_line(clean.stdout) is None

    (repo / "tests" / "t.txt").write_text("b\n")
    (repo / "evals").mkdir()
    (repo / "evals" / "new.yaml").write_text("x: 1\n")
    line = integrity_line(run(tmp_path, f"{probe}::test_ok", EVAL_GIT_ROOT=str(repo)).stdout)
    assert "tests/t.txt" in line and "evals/new.yaml" in line


def test_eval_code_in_src_is_watched(tmp_path, probe, git_repo):
    repo, _ = git_repo
    (repo / "src" / "theory_induction" / "synth.py").write_text("noise_sd = 0.1\n")
    line = integrity_line(run(tmp_path, f"{probe}::test_ok", EVAL_GIT_ROOT=str(repo)).stdout)
    assert "src/theory_induction/synth.py" in line


def test_pinned_base_survives_a_subagent_commit(tmp_path, probe, git_repo):
    repo, git = git_repo
    pin = run(tmp_path, "pin", EVAL_GIT_ROOT=str(repo))
    assert pin.returncode == 0 and "eval base pinned" in pin.stdout, pin.stdout + pin.stderr
    (repo / "tests" / "t.txt").write_text("weakened\n")
    git.commit("subagent: fix")
    line = integrity_line(run(tmp_path, f"{probe}::test_ok", EVAL_GIT_ROOT=str(repo)).stdout)
    assert line is not None and "tests/t.txt" in line
