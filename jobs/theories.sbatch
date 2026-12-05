#!/bin/bash
#SBATCH -p tdesilva,normal
#SBATCH -t 01:45:00
#SBATCH -c 8
#SBATCH --mem 64G
#SBATCH --mail-type END,FAIL
# Resources from job 54803039 (2026-12-05): 591 s, peak 26.2 GB, CPU/wall 6.2 of 8 cores (boosting threads); raised to
# 64G for stage 2b. Job 54844206 (2,898 Ê features): Ê ~16 min per horizon, peak 31.1 GB; it timed out at 45 min,
# so 1:45 now (1.5 x ~55 min + 10 min).
# Stage 2 of docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md: fundamentals, Ê out of fold (3 horizons x
# 5 folds of boosting), the yhat and theory columns and known.json, run in the image from this run's code snapshot.
#   scripts/sherlock submit theories --panel /abs/path/panel.parquet --raw /abs/path/raw --out out/panel_full.parquet
# (relative paths resolve inside the run dir: the job cd's there; $RUN_DIR/$WORK in ARGS are not expanded)
# ARGS go to scripts/build_theories.py unchanged. The boosting uses OpenMP threads, one per core given to the job.
set -eo pipefail

source "${RUN_DIR:?submit with scripts/sherlock}/code/jobs/_env.sh"
mkdir -p "$RUN_DIR/out"
cd "$RUN_DIR"
in_image env PYTHONPATH="$RUN_DIR/code/src" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" "$PROJECT/.venv/bin/python" \
  "$RUN_DIR/code/scripts/build_theories.py" "$@"
