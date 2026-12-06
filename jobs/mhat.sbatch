#!/bin/bash
#SBATCH -p tdesilva,normal
#SBATCH -t 08:00:00
#SBATCH -c 16
#SBATCH --mem 48G
#SBATCH --mail-type END,FAIL
# Resources from job 54803041 (2026-12-05): 1,338 s, peak 15.4 GB, CPU/wall 13.3 of 16 cores; raised to 48G for stage
# 2b. Job 54847957 (3,510 features): the first of three base models took 5,376 s, so the 3:00 limit could not
# hold all three: 8:00 now (~5.5 h expected).
# Stage 4 of docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md: the black box m-hat (3 boosting models x 5
# folds out of fold on ΔF, NNLS stack), the panel with an `mhat` column and mhat_report.json (K3, K4, S1), run in the
# image from this run's code snapshot.
#   scripts/sherlock submit mhat --panel PANEL_FULL.parquet --out out/panel_mhat.parquet
# ARGS go to scripts/build_mhat.py unchanged; relative paths resolve in the run dir (the job runs from $RUN_DIR).
# The boosting uses OpenMP threads, one per core given to the job.
set -eo pipefail

source "${RUN_DIR:?submit with scripts/sherlock}/code/jobs/_env.sh"
mkdir -p "$RUN_DIR/out"
cd "$RUN_DIR"
in_image env PYTHONPATH="$RUN_DIR/code/src" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" "$PROJECT/.venv/bin/python" \
  "$RUN_DIR/code/scripts/build_mhat.py" "$@"
