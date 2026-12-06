#!/bin/bash
#SBATCH -p tdesilva,normal
#SBATCH -t 24:00:00
# -t: Fig 14's greedy paths (2 x 55 joint refits for ten theories) estimated ~7 h (5-13 h) on 305k rows; Fig 11 is 1 min.
#SBATCH -c 2
#SBATCH --mem 4G
#SBATCH --mail-type END,FAIL
# Resources from job 54803042 (2026-12-05): 55 s, peak 1.6 GB, CPU/wall 2.4 (16 theories, 200 bootstrap draws).
# Stages 3 and 7 of docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md: score the known theories, their
# combination and the published (--published) or induced (--theories FILE) theories on fold 5 and draw Figure 11,
# run in the image from this run's code snapshot.
#   scripts/sherlock submit figure11 --panel PANEL_FULL.parquet --out out --published
# ARGS go to scripts/figure11.py unchanged; relative paths resolve in the run dir (the job runs from $RUN_DIR).
# OpenMP threads, one per core given to the job.
set -eo pipefail

source "${RUN_DIR:?submit with scripts/sherlock}/code/jobs/_env.sh"
mkdir -p "$RUN_DIR/out"
cd "$RUN_DIR"
in_image env PYTHONPATH="$RUN_DIR/code/src" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" "$PROJECT/.venv/bin/python" \
  "$RUN_DIR/code/scripts/figure11.py" "$@"
