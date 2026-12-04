# Automatic job sizing on Sherlock

Approved 2026-12-04 (short design). Implemented: plan `docs/superpowers/plans/2026-12-04-job-sizing.md`, `scripts/job_sizing.py`, `scripts/sherlock plan | submit --auto | calibrate`.

## Intent

Pick cores, time limit and memory for each Sherlock job from measurements instead of by hand, so long runs get many
cores, short or many-task runs get few, and limits are neither too tight (killed jobs) nor wasteful. Every run records
its estimate next to what it actually took, so the model is recalibrated from real runs.

## Model (from the measurements in `docs/replication/decisions.md`, "Cluster performance")

Wall time on `c` cores: `T(c) = panel + scoring(c) + search_1 / speedup(c)`.
- `search_1`, the one-core search time, is `rounds x restarts x (pop + generations x fits_per_generation) x
  seconds_per_fit`. On the full vocabulary that is about 108 fits per generation at 25-35 ms each; both numbers are
  measured per vocabulary and CPU type.
- `speedup(c)` is the measured search scaling: 3.4x at 4 workers and 5.2x at 8. At 16 workers on 16 cores it falls
  to 3.9x, because workers wait for a core.
- `scoring(c)`, the final fold-5 fits, is about 55 s on one core and about 45 s with workers. It is bounded by the
  slowest single fit.
- `panel` is about 2 s.

Efficiency is `E(c) = T(1) / (c T(c))`. Memory is 1.5 GB + 0.35 GB per worker.

## Policy (the choices to approve)

- **One or a few runs:** the largest `c` (up to 16) whose efficiency stays at or above **50 %**. Long runs, where
  `P` dominates, get many cores; short ones get 2-4.
- **Arrays:** the `c` that minimizes the array's finish time on the group queue's free cores (160 total on
  `tdesilva`): `ceil(tasks x c / free) x T(c)`. With more tasks than cores this means 1-2 cores each.
- **Limits:** time = 1.5 x estimate + 10 min; memory = 1.3 x the model.
- **Never** more workers than cores minus one at 16+ (measured: workers wait for a core).

## Interface

- `scripts/sherlock plan JOB [ARGS]` prints the estimate and the chosen `--cpus-per-task`, `--time`, `--mem`.
- `scripts/sherlock submit --auto JOB [ARGS]` submits with them.
- `meta.json` records the estimate. `scripts/sherlock calibrate` refits `S` and `seconds_per_fit` from finished
  runs (`sacct`) and saves them in `jobs/sizing.json`.

## Evals (before code)

- Plans for the measured cases match the policy: the 30-generation job gets 2-4 cores; 500 x 3 gets 8;
  an 8-task array with 160 free cores gets the finish-time-minimizing `c`.
- Limits follow the formulas.
- `meta.json` carries the estimate.
- `calibrate` recovers `S` and `P` from synthetic `sacct` rows.

## Approaches

- (A, chosen) Measured model plus a fixed policy: simple, explainable, recalibrated from every run.
- (B) Always the maximum cores: wastes the queue (18 % efficiency at 16 cores on the 30-generation job).
- (C) Learn from history only: no data yet.
