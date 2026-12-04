# Automatic job sizing on Sherlock

Draft 2026-12-04, awaiting approval (short design).

## Intent

Pick cores, time limit and memory for each Sherlock job from measurements instead of by hand, so long runs get many
cores, short or many-task runs get few, and limits are neither too tight (killed jobs) nor wasteful. Every run records
its estimate next to what it actually took, so the model is recalibrated from real runs.

## Model (from the core sweep in `docs/replication/decisions.md`, "Cluster performance")

Wall time on `c` cores: `T(c) = S + P / c`, with `S` the part no core count shortens (final scoring, panel build,
worker start-up) and `P` the parallel search work. For the synthetic job:
`P = rounds x restarts x (pop + generations x fits_per_generation) x seconds_per_fit`, with
`fits_per_generation` and `seconds_per_fit` measured per vocabulary and CPU type (now: about 108 fits per
generation on the full vocabulary, 25-35 ms each). `S` is measured (83 s today; it should drop once the final
scoring runs in parallel). Efficiency `E(c) = T(1) / (c T(c))`. Memory: 1.5 GB + 0.35 GB per worker.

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

- Plans for the measured cases match the policy: the 30-generation job gets 2-4 cores; 500 x 3 gets at least 8;
  an 8-task array with 160 free cores gets the finish-time-minimizing `c`.
- Limits follow the formulas.
- `meta.json` carries the estimate.
- `calibrate` recovers `S` and `P` from synthetic `sacct` rows.

## Approaches

- (A, chosen) Measured model plus a fixed policy: simple, explainable, recalibrated from every run.
- (B) Always the maximum cores: wastes the queue (18 % efficiency at 16 cores on the 30-generation job).
- (C) Learn from history only: no data yet.
