# Running experiments on Sherlock

Approved 2026-12-03 (short design).

## Intent

Run the replication's heavy stages (search at scale, the WRDS pull and data build, m̂/Ê, the LLM loop) on Stanford's
Sherlock cluster, with the WRDS data kept there; the laptop (8 GB) only edits code and orchestrates. Runs are
contained: nothing outside the project's own directories, nothing in the group's shared environments or login files.

## Facts this rests on (checked 2026-12-03)

- Compute nodes reach OpenRouter, PyPI, GitHub and WRDS Postgres (port 9737): test job 54609247 on `tdesilva`.
  Their public IP (171.67.99.173) differs from the login node's (171.67.99.160), so WRDS may ask for a new Duo push.
- **Sherlock runs CentOS 7.9 (glibc 2.17).** Every locked wheel needs glibc ≥ 2.24 (numpy 2.5.5 manylinux_2_27,
  pandas 3.1.2 _2_24, scipy/sklearn _2_27, pyarrow _2_28), so no venv built on the host works: job 54612616 fell
  back to compiling numpy and failed (`no such instruction: endbr64`). Modules `python/3.12.1`, `uv/0.10.8` exist but
  can't run our lockfile.
- Apptainer 1.5.5 (runs Docker images); no Docker or Podman. Job 54635814 ran an astral uv image under Apptainer
  headless: pull 45 s / 64 MB, glibc 2.36, numpy 2.5.5 + pandas 3.1.2 from wheels.
- Partitions: `tdesilva` (group: 5 nodes, 160 cores, up to 1 TB/node, 4 GPUs, 7 d, no queue at check time),
  `normal` (7 d), `gpu`, `bigmem`; `dev` is interactive only (no `sbatch`).
- `$GROUP_HOME/projects` is the PI's private folder (`drwx------`); the group top levels are group-writable with the
  sticky bit, so our files go in per-user dirs `$GROUP_HOME/$USER/` and `$GROUP_SCRATCH/$USER/`.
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
| Code (incl. `.git`), `.venv`, job templates | `$GROUP_HOME/$USER/theory_induction/` | snapshotted, replicated |
| Container image (`.sif`, ~65 MB) | `…/theory_induction/.image/` (push never touches it) | snapshotted; re-pullable by digest |
| Raw WRDS tables (parquet, est. < 10 GB, to be measured) | `…/theory_induction/data/raw/` | snapshotted; re-pullable while the WRDS account lives |
| Results worth keeping | `…/theory_induction/results/` and fetched to the laptop's `results/sherlock/` | snapshotted |
| Run working dirs, rebuildable panels/feature matrices, uv cache | `$GROUP_SCRATCH/$USER/theory_induction/{runs,derived,cache}/` | purged after 90 d; nothing kept only here |
| OpenRouter key | `$HOME/.config/theory_induction/env` (mode 600) | private home, never in job scripts or argv |

**`scripts/sherlock` + `/sherlock`** (project skill), added to CLAUDE.md Commands:

- `push`: rsync the repo (with `.git`) to Sherlock. Never sends `.env`, `data/`, `results/`, `external/`, `.venv`,
  `f251988.pdf`, caches.
- `setup`: a job that pulls the pinned image (if missing), runs `uv sync --frozen` inside it, then the fast suite
  inside it on the compute node (minus the two laptop-tooling test files): Sherlock's environment is accepted when
  that passes.
- `submit <job> [args]`: render `jobs/<job>.sbatch` into a run dir with `meta.json` (run id, job id, commit, dirty
  diff, args, module and package versions). Partition `tdesilva,normal`, explicit time limit, mail on END/FAIL.
  Jobs run headless (user, 2026-12-03: closing the laptop must never disrupt a job): `submit` refuses `--wait`;
  stages chain with `--dependency afterok:<id>`; the END/FAIL mail is the signal.
- `status` (one `squeue --me` + `sacct` for recent jobs), `log <run>` (tail), `fetch <run>` (small outputs back).

**Containment.** Python runs in a container, because the host's glibc is too old (above): the image
`ghcr.io/astral-sh/uv:0.13.8-python3.12-trixie-slim`, pinned by digest (uv 0.13.8 is the version that wrote
`uv.lock`), pulled once by `setup` into `.image/`. The project's `uv` venv is built inside it (`uv sync --frozen`) and
used only through `apptainer exec` in job scripts; uv and Apptainer caches live in the work dir. No modules for Python,
no `~/.bashrc` edits, no `pip --user`/`uv tool`/conda, nothing in `$GROUP_HOME/envs` or other group dirs. The WRDS pull
gets its own throwaway env inside the same image (`uv run --no-project --with wrds`; `wrds` pins pandas < 2.3).
Sherlock's software rules rank containers after modules and venvs; here neither can run the lockfile.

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
