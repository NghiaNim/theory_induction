# Running experiments on Sherlock

Approved 2026-12-03 (short design).

## Intent

Run the replication's heavy stages (search at scale, the WRDS pull and data build, m̂/Ê, the LLM loop) on Stanford's
Sherlock cluster, with the WRDS data kept there; the laptop (8 GB) only edits code and orchestrates. Runs are
contained: nothing outside the project's own directories, nothing in the group's shared environments or login files.

## Facts this rests on (checked 2026-12-03)

- Compute nodes reach OpenRouter, PyPI, GitHub and WRDS Postgres (port 9737): test job 54609247 on `tdesilva`.
  Their public IP (171.67.99.173) differs from the login node's (171.67.99.160), so WRDS may ask for a new Duo push.
- Modules `python/3.12.1`, `uv/0.10.8`; Apptainer 1.5.5 (runs Docker images); no Docker or Podman.
- Partitions: `tdesilva` (group: 5 nodes, 160 cores, up to 1 TB/node, 4 GPUs, 7 d, no queue at check time),
  `normal` (7 d), `gpu`, `bigmem`; `dev` is interactive only (no `sbatch`).
- `$HOME` (15 GB) and `$GROUP_HOME` (1 TB, 574 GB used): hourly snapshots, off-site replication, never purged.
  `$SCRATCH`/`$GROUP_SCRATCH`: 100 TB, no backup, files purged 90 days after last modification.
- Sherlock's rules for agents (`/etc/agents/AGENTS.md`, read each session): heavy work, installs and transfers in
  jobs, not on login nodes; explicit time limit on every job; no scheduler polling loops (≥ 60 s between checks,
  prefer `sbatch --wait`, dependencies, mail); environments not in scratch; never refresh files to dodge the purge;
  data must be Low/Moderate risk (user confirmed WRDS data is).

## Approaches

- **(A, chosen) Copy code over + one wrapper command.** `rsync` from the laptop, runs record commit + uncommitted
  diff. Fast iteration, no commits needed.
- (B) Clone from GitHub on Sherlock: clean provenance, but every experiment needs a commit pushed to the public repo.
- (C) Claude Code running on Sherlock: sessions tied to allocations (2 h on `dev`), agents restricted on login nodes;
  poor fit for long jobs.

## Design

**Layout on Sherlock**

| What | Where | Persistence |
|---|---|---|
| Code (incl. `.git`), `.venv`, job templates | `$GROUP_HOME/projects/theory_induction/` | snapshotted, replicated |
| Raw WRDS tables (parquet, est. < 10 GB, to be measured) | `…/theory_induction/data/raw/` | snapshotted; re-pullable while the WRDS account lives |
| Results worth keeping | `…/theory_induction/results/` and fetched to the laptop's `results/sherlock/` | snapshotted |
| Run working dirs, rebuildable panels/feature matrices, uv cache | `$GROUP_SCRATCH/theory_induction/{runs,derived,cache}/` | purged after 90 d; nothing kept only here |
| OpenRouter key | `$HOME/.config/theory_induction/env` (mode 600) | private home, never in job scripts or argv |

**`scripts/sherlock` + `/sherlock`** (project skill), added to CLAUDE.md Commands:

- `push`: rsync the repo (with `.git`) to Sherlock. Never sends `.env`, `data/`, `results/`, `external/`, `.venv`,
  `f251988.pdf`, caches.
- `setup`: a job that runs `uv sync --frozen` with the Python module (no Python downloads, cache in scratch), then
  `scripts/eval` on the compute node: Sherlock's environment is accepted when the fast suite passes there.
- `submit <job> [args]`: render `jobs/<job>.sbatch` into a run dir with `meta.json` (run id, job id, commit, dirty
  diff, args, module and package versions). Partition `tdesilva,normal`, explicit time limit, mail on END/FAIL.
  Short jobs: `sbatch --wait` in the background; long jobs: the mail is the signal.
- `status` (one `squeue --me` + `sacct` for recent jobs), `log <run>` (tail), `fetch <run>` (small outputs back).

**Containment.** Default env = the project's `uv` venv, activated only inside job scripts (`ml purge`, then load the
modules). No `~/.bashrc` edits, no `pip --user`/`uv tool`/conda, nothing in `$GROUP_HOME/envs` or other group dirs.
The WRDS pull gets its own throwaway env (`uv run --no-project --with wrds`; `wrds` pins pandas < 2.3). A stage whose
dependencies a venv can't hold (system libraries, CUDA clashes) gets an Apptainer image from a pinned Docker image;
none needs one yet, and Sherlock's software rules rank containers after modules and venvs.

**First jobs.** Synthetic experiment: one timing run (1 seed, 30 generations), then a job array over seeds at
roughly the paper's generation count. Next: WRDS check + pull (user approves the Duo push), then OpenRouter.

## Evals (main agent, before the wrapper exists)

`tests/test_sherlock_script.py`, run locally with the ssh/rsync target pointed at a temp dir: `push` copies code and
`.git` and none of the excluded paths; `submit` writes a run dir whose job script has a time limit, partition and
run-dir paths and whose `meta.json` has commit and dirty diff; `fetch` copies only that run's outputs.
Acceptance on the cluster: `setup` passes the fast suite on a compute node.

## Non-goals

No watchers, cron, or agent sessions left running; no scheduler polling loops; no git push per run; no shared
group environment; no purge workarounds.

## Builder's calls

Run-id format, template names, how the remote `$GROUP_HOME` path is resolved, the exact rsync filter syntax.
