#!/bin/bash
#SBATCH -p tdesilva,normal
#SBATCH -t 06:00:00
#SBATCH -c 8
#SBATCH --mem 64G
#SBATCH --mail-type END,FAIL
# Stage 2 of docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md: fundamentals, Ê out of fold (3 horizons x
# 5 folds of boosting), the yhat and theory columns and known.json, run in the image from this run's code snapshot.
#   scripts/sherlock submit theories --panel PANEL.parquet --raw "$WORK/raw" --out "$RUN_DIR/out/panel_full.parquet"
# ARGS go to scripts/build_theories.py unchanged. The boosting uses OpenMP threads, one per core given to the job.
set -eo pipefail

source "${RUN_DIR:?submit with scripts/sherlock}/code/jobs/_env.sh"
mkdir -p "$RUN_DIR/out"
cd "$RUN_DIR"
in_image env PYTHONPATH="$RUN_DIR/code/src" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" "$PROJECT/.venv/bin/python" \
  "$RUN_DIR/code/scripts/build_theories.py" "$@"
