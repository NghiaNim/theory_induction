# Sherlock runs Implementation Plan

> **For agentic workers:** executed with the eval loop in `~/.claude/CLAUDE.md`: the main agent writes and commits
> the evals (Task 1), a subagent makes them pass (Task 2), the main agent accepts, documents and runs (Tasks 3–4).

**Goal:** one short command, `scripts/sherlock`, that pushes code to Sherlock, builds the env in a job, submits
contained, reproducible runs, and brings results back; then the first synthetic jobs.

**Architecture:** a bash wrapper on the laptop drives Sherlock over the user's SSH ControlMaster connection. Job
templates in `jobs/` run inside a per-run directory holding a snapshot of the code, so later pushes never change a
queued run. A local mode (`SHERLOCK_LOCAL=1`) runs every "remote" step on this machine for tests.

**Tech Stack:** bash 3.2 (macOS) on the laptop, bash on Sherlock; macOS `rsync` is openrsync (protocol 29), which
has `--exclude`, `--exclude-from`, `--delete`, `--max-size`, `--files-from`, `-f`; Slurm; `uv` 0.10.8 and Python
3.12.1 modules.

**Spec:** `docs/superpowers/specs/2026-12-03-sherlock-runs-design.md`

## Global Constraints

- Sherlock rules (`/etc/agents/AGENTS.md`): every job template sets a time limit and partition; no polling loops;
  heavy work only inside jobs; envs not in scratch; no purge workarounds.
- Defaults: project `$GROUP_HOME/$USER/theory_induction`, work `$GROUP_SCRATCH/$USER/theory_induction`, secrets
  `$HOME/.config/theory_induction/env`, all resolved on Sherlock; host alias `sherlock`.
- Never sent to Sherlock by `push` or the snapshot: `.env`, `f251988.pdf`, `data/`, `results/`, `external/`,
  `.venv/`, `.superpowers/`, `__pycache__/`, `.pytest_cache/`, whether or not `.gitignore` lists them.
- `push` deletes stale code files on Sherlock but never touches Sherlock's `data/`, `results/`, `.venv/`.
- Secrets travel on stdin only, land with mode 600, and are never printed.
- Contained env: jobs `ml purge`, load `python/3.12.1 uv/0.10.8`, `source "$PROJECT/.venv/bin/activate"`; uv cache
  under the work dir; `UV_PYTHON_DOWNLOADS=never`. No dotfile edits.

## Interface (what the evals pin)

```
scripts/sherlock push                         rsync the repo (with .git) to the project dir
scripts/sherlock setup [SBATCH_OPTS...]       = submit setup
scripts/sherlock submit [SBATCH_OPTS...] JOB [JOB_ARGS...]
scripts/sherlock status                       one squeue --me + one sacct of recent jobs
scripts/sherlock log [RUN]                    last 20 lines of each *.out in the run dir (default: newest run)
scripts/sherlock fetch [RUN]                  run dir minus code/ and files > 100 MB -> results/sherlock/RUN/
scripts/sherlock secrets                      .env -> secrets file (mode 600) over stdin
```

`submit` pushes, creates `WORK/runs/<YYYYmmdd-HHMMSS>-<JOB>-<unique>/` with `code/` (snapshot, same exclusions),
`job.sbatch` (copy of `jobs/JOB.sbatch`), `meta.json` (`run_id`, `job`, `args`, `sbatch_opts`, `job_id`, `commit`,
`dirty`), `code.diff` (`git diff HEAD` + untracked file list), then calls `sbatch SBATCH_OPTS --output=RUN/slurm-%A_%a.out
--export=ALL,RUN_DIR=RUN,PROJECT=ROOT,WORK=WORK RUN/job.sbatch JOB_ARGS` and prints `run <run_id> job <job_id>`.
Options before JOB go to sbatch (`--array 0-7`, `--time ...`, `--dependency afterok:<id>`); `--wait`/`-W` exit 2 (jobs run headless). Unknown JOB: exit 2, list jobs, submit nothing.
No ControlMaster connection: exit 3 with a message telling the user to run `ssh -fN sherlock`.
Test overrides: `SHERLOCK_LOCAL`, `SHERLOCK_HOST`, `SHERLOCK_ROOT`, `SHERLOCK_WORK`, `SHERLOCK_SECRETS`,
`SHERLOCK_FETCH_DIR`; fake `sbatch`/`squeue`/`sacct` come first on `PATH`.

## Review Focus

1. `push --delete` against a project dir that already holds `data/raw`, `.venv`, `results`: must survive.
2. `.env` in a repo whose `.gitignore` doesn't list it: must not be sent.
3. A job queued before a later push: runs the code it was submitted with.
4. No SSH master: a clear message and exit, never a Duo prompt or a hang.
5. File names with spaces in the repo: pushed intact.

---

### Task 1 (main agent): the evals

**Files:** Create `tests/test_sherlock_script.py`.

Tests (each runs the real `scripts/sherlock` in local mode against temp dirs):
`test_push_sends_code_and_git`, `test_push_never_sends_secrets_or_data` (real repo), `test_push_excludes_secrets_without_gitignore`
(fake repo, incl. a file name with spaces), `test_push_keeps_remote_data_venv_results_and_removes_stale_code`,
`test_submit_creates_run_dir_and_calls_sbatch`, `test_submit_meta_records_commit_and_dirty_state`,
`test_submit_snapshot_is_independent_of_later_push`, `test_submit_forwards_sbatch_options`,
`test_submit_unknown_job_submits_nothing`, `test_run_ids_do_not_collide`, `test_setup_submits_setup_job`,
`test_every_job_template_sets_time_and_partition`, `test_status_runs_squeue_and_sacct_once`,
`test_log_tails_newest_run`, `test_fetch_skips_code_and_big_files`, `test_secrets_mode_600_and_never_printed`,
`test_missing_ssh_master_gives_clear_error`.

- [ ] Write them; run `scripts/eval tests/test_sherlock_script.py`. Expected: every test fails because
      `scripts/sherlock` does not exist (not for any other reason).
- [ ] Branch `sherlock-runs`; commit the finished eval-loop work (`scripts/eval`, its tests, CLAUDE.md, .gitignore,
      its spec/plan) and, separately, these evals plus this plan and the spec; `scripts/eval pin`.

### Task 2 (subagent): make them pass

**Files:** Create `scripts/sherlock` (executable), `jobs/_env.sh`, `jobs/setup.sbatch`, `jobs/synthetic.sbatch`.

- `jobs/_env.sh`: the contained-env prologue above, plus `OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK`, a clear failure if
  `.venv` is missing, and versions (`python -V`, `uv pip freeze`, `ml -t list`) written to `$RUN_DIR/env.txt`.
- `jobs/setup.sbatch`: `uv sync --frozen` in `$PROJECT`, then `EVAL_LOG_DIR=$RUN_DIR/evals scripts/eval`.
  `-p tdesilva,normal -t 00:30:00 -c 4 --mem 8G`, mail END,FAIL.
- `jobs/synthetic.sbatch`: `PYTHONPATH=$RUN_DIR/code/src python $RUN_DIR/code/scripts/run_synthetic_experiment.py "$@"
  --out $RUN_DIR/out[/task-N]`, adding `--seed $SLURM_ARRAY_TASK_ID` in an array. `-p tdesilva,normal -t 04:00:00
  -c 1 --mem 8G`, mail END,FAIL.
- [ ] Loop on `scripts/eval tests/test_sherlock_script.py` until green, then `scripts/eval`. Don't commit, don't edit
      eval files.

### Task 3 (main agent): accept and document

- [ ] `scripts/eval` myself; `eval files changed` empty; read the diff against the Interface and Review Focus.
- [ ] `.claude/skills/sherlock/SKILL.md` (`/sherlock`), CLAUDE.md Commands, README Setup; commit.

### Task 4 (main agent): first jobs on Sherlock

- [ ] Re-read `/etc/agents/AGENTS.md`. `scripts/sherlock setup`, then the timing run with `--dependency afterok:<setup id>`. Expected: job
      COMPLETED, fast suite green in `RUN/evals/latest.log` on a compute node. Confirm where the END mail went.
- [ ] Timing run: `submit --dependency afterok:<id> synthetic --rounds 2 --generations 30 --restarts 1`; read elapsed and MaxRSS
      (`sacct`), set the template's `-t`/`--mem` from them.
- [ ] Seed array at roughly the paper's generation count, sized from the timing run.
