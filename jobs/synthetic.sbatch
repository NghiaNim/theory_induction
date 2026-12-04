#!/bin/bash
#SBATCH -p tdesilva,normal
#SBATCH -t 04:00:00
#SBATCH -c 1
#SBATCH --mem 8G
#SBATCH --mail-type END,FAIL
# Multi-round search on a planted synthetic panel, run in the image from this run's code snapshot (never $PROJECT/src).
#   scripts/sherlock submit [--array 0-7] synthetic [ARGS for scripts/run_synthetic_experiment.py]
# Output goes to $RUN_DIR/out; array task N gets --seed N and $RUN_DIR/out/task-N (these override ARGS).
set -eo pipefail

source "${RUN_DIR:?submit with scripts/sherlock}/code/jobs/_env.sh"
out="$RUN_DIR/out"
extra=()
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  out="$RUN_DIR/out/task-$SLURM_ARRAY_TASK_ID"
  extra=(--seed "$SLURM_ARRAY_TASK_ID")
fi
cd "$RUN_DIR"
in_image env PYTHONPATH="$RUN_DIR/code/src" "$PROJECT/.venv/bin/python" \
  "$RUN_DIR/code/scripts/run_synthetic_experiment.py" "$@" ${extra[@]+"${extra[@]}"} --out "$out"
