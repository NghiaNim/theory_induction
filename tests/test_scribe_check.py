"""scripts/scribe-check, the Stop hook that nudges the main agent to dispatch the scribe (.claude/agents/scribe.md).

Contract: reads the Stop hook's JSON on stdin, looks at the git repo in its working directory, and prints nothing
(exit 0) unless there are commits since the last commit that touched docs/log/ AND the last nudge was at least
SCRIBE_INTERVAL seconds ago (default 1800; stamp kept inside the git dir). Then it prints one JSON object
{"decision": "block", "reason": ...} whose reason names the scribe and lists the unlogged commits. It never fires
when stop_hook_active is true (no loops) and never fails the hook (exit 0 outside a repo or on bad input).
Each test runs the real script in a throwaway repo in tmp_path.
"""
import json
import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CHECK = REPO / "scripts" / "scribe-check"


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)


def commit(repo, path, message):
    f = repo / path
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(f.read_text() + "x\n" if f.exists() else "x\n")
    git(repo, "add", path)
    git(repo, "commit", "-q", "-m", message)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q", "-b", "work")
    git(r, "config", "user.email", "t@example.com")
    git(r, "config", "user.name", "t")
    commit(r, "src/a.py", "Initial code")
    commit(r, "docs/log/2026-12-05.md", "Work log: first entry")
    return r


def run(cwd, stdin='{"hook_event_name": "Stop", "stop_hook_active": false}', interval="0"):
    env = {**os.environ, "SCRIBE_INTERVAL": interval}
    return subprocess.run([str(CHECK)], cwd=cwd, input=stdin, env=env, capture_output=True, text=True)


def test_silent_when_everything_is_logged(repo):
    r = run(repo)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == ""


def test_blocks_with_unlogged_commits(repo):
    commit(repo, "src/a.py", "Add the frobnicator")
    commit(repo, "src/b.py", "Fix the widget")
    r = run(repo)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["decision"] == "block"
    reason = out["reason"]
    assert "scribe" in reason
    assert "2" in reason
    assert "Add the frobnicator" in reason and "Fix the widget" in reason
    assert "Work log: first entry" not in reason


def test_log_commit_resets_the_count(repo):
    commit(repo, "src/a.py", "Add the frobnicator")
    commit(repo, "docs/log/2026-12-05.md", "Work log: frobnicator")
    assert run(repo).stdout.strip() == ""


def test_never_fires_when_stop_hook_active(repo):
    commit(repo, "src/a.py", "Add the frobnicator")
    r = run(repo, stdin='{"hook_event_name": "Stop", "stop_hook_active": true}')
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == ""


def test_throttled_within_interval(repo):
    commit(repo, "src/a.py", "Add the frobnicator")
    first = run(repo, interval="3600")
    assert json.loads(first.stdout)["decision"] == "block"
    second = run(repo, interval="3600")
    assert second.returncode == 0, second.stderr
    assert second.stdout.strip() == ""
    # The stamp lives inside the git dir, so it never shows up as a working-tree change.
    status = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True)
    assert status.stdout.strip() == ""
    assert json.loads(run(repo, interval="0").stdout)["decision"] == "block"


def test_bad_stdin_still_checks(repo):
    commit(repo, "src/a.py", "Add the frobnicator")
    r = run(repo, stdin="not json")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["decision"] == "block"


def test_silent_outside_a_repo(tmp_path):
    r = run(tmp_path)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == ""
