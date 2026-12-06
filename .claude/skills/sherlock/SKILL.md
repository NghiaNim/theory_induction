---
name: sherlock
description: Run this project's jobs on Stanford's Sherlock cluster with scripts/sherlock - push code, build the env, submit runs (setup, synthetic, ...), check status, read logs, fetch results, copy the API key. Use whenever work is too big for the laptop (8 GB), touches the WRDS data, or makes LLM calls at scale.
argument-hint: "push | setup | submit [--auto [--free N]] [SBATCH_OPTS] JOB [ARGS] | plan [SBATCH_OPTS] JOB [ARGS] | calibrate | status | log [RUN] | peek [RUN] | fetch [RUN] | secrets"
allowed-tools: Bash(scripts/sherlock *)
---

# /sherlock

Run `scripts/sherlock $ARGUMENTS` from the project root.

**First, every session and after any compaction:** read Sherlock's rules for agents,
`ssh sherlock cat /etc/agents/AGENTS.md`, plus the topic file for the task (`storage.md`, `slurm.md`,
`software.md`, `policy.md` in `/etc/agents/`). They bind you: jobs, not login nodes, for real work; no polling loops;
no purge workarounds; never share or store the user's credentials.

| Command | Does |
|---|---|
| `push` | rsync the repo (with `.git`) to `$GROUP_HOME/$USER/theory_induction`; never sends `.env`, data, results, `external/`, `.venv`, the paper PDF; leaves Sherlock's `data/`, `results/`, `.venv/` alone |
| `setup` | job: pull the pinned container image if missing, `uv sync --frozen` inside it, then the fast suite inside it |
| `submit [SBATCH_OPTS] JOB [ARGS]` | pushes, snapshots the code into a new run dir, submits `jobs/JOB.sbatch` with ARGS; options before JOB go to sbatch (`--array 0-7`, `--time 08:00:00`, `--mem 16G`, `--dependency afterok:<id>`); refuses `--wait`. `--auto` adds the planned `--cpus-per-task`, `--time`, `--mem` (yours win) and records the plan in `meta.json` as `sizing` |
| `plan [--free N] [SBATCH_OPTS] JOB [ARGS]` | offline: the estimate per core count and the options `--auto` would add, from `jobs/sizing.json` |
| `calibrate` | refit `jobs/sizing.json` from finished runs (every `meta.json` + one `sacct`); review the report, commit the file |
| `status` | one `squeue --me` and one `sacct` of recent jobs |
| `log [RUN]` | last 20 lines of each `slurm-*.out` of a run (default: newest) |
| `peek [RUN]` | one-screen digest of a run: job and args, log tail, induction rounds (selection, marginal R², spend), report headline numbers, label counts (default: newest) |
| `fetch [RUN]` | copy a run (minus `code/` and files > 100 MB) to `results/sherlock/RUN/` |
| `secrets` | copy `.env` to `~/.config/theory_induction/env` on Sherlock (mode 600, over stdin) |

Exit 3 means there is no SSH connection: ask the user to run `ssh -fN sherlock` in their own terminal (password and
Duo are theirs to type; never ask for them).

## Runs

A run lives in `$GROUP_SCRATCH/$USER/theory_induction/runs/<YYYYmmdd-HHMMSS>-<job>-<id>/`: `code/` (the snapshot the job
runs, so later pushes don't change it), `job.sbatch`, `meta.json` (commit, dirty flag, args, sbatch options, job id),
`code.diff`, `env.txt` (Python, packages, modules), `slurm-*.out`, `out/`.

- **Headless, always.** Jobs never depend on the laptop: `submit` returns once Slurm has the job, and closing the
  laptop changes nothing. Chain stages with `--dependency afterok:<job id>` instead of waiting; Slurm mails the user on
  END/FAIL. To look later in this session, schedule one delayed check (`sleep 900; scripts/sherlock status` in the
  background), never a loop; Sherlock allows a status check at most once a minute.
- **Failures.** Read `log RUN` and `sacct -j <id> -o JobID,State,Elapsed,MaxRSS,ExitCode`. Never resubmit before you
  know the cause.
- **Sizing.** `synthetic` runs: `plan` first, then `submit --auto` (one run gets the most cores at >= 50 % efficiency,
  an array the cores that finish it soonest on `--free N` cores, default all 160 of `tdesilva`; time 1.5 x estimate
  + 10 min). Run `calibrate` after new kinds of runs. Jobs without a model (`setup`, `wrds_pull`, new ones): do one
  small representative run and set `--time`/`--mem` from its Elapsed and MaxRSS.
- **Keeping results.** Scratch is purged 90 days after last change and has no backup. Copy what matters to
  `$GROUP_HOME/$USER/theory_induction/results/` (in a job if large) and `fetch` it. Never touch files to keep them.

## Adding a job

Add `jobs/<name>.sbatch`: `#SBATCH` time limit, partition (`tdesilva,normal`), `--mail-type END,FAIL`; source
`$RUN_DIR/code/jobs/_env.sh` (pinned image, project `.venv` built inside it, caches in scratch, versions to
`env.txt`); run Python only through `in_image` (Sherlock is CentOS 7: its glibc can't load our wheels), from
`$RUN_DIR/code` with `PYTHONPATH=$RUN_DIR/code/src`; write outputs under `$RUN_DIR/out`. Jobs that call OpenRouter
read the key with `set -a; . "$HOME/.config/theory_induction/env"; set +a`, never from argv.
`test_every_job_template_sets_time_and_partition` checks the directives. Add the job to CLAUDE.md Commands.
