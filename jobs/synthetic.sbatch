#!/bin/bash
#SBATCH -p tdesilva,normal
#SBATCH -t 04:00:00
#SBATCH -c 1
#SBATCH --mem 8G
#SBATCH --mail-type END,FAIL
# Multi-round search on a planted synthetic panel, run in the image from this run's code snapshot (never $PROJECT/src).
#   scripts/sherlock submit [--array 0-7] synthetic [ARGS for scripts/run_synthetic_experiment.py]
# Output goes to $RUN_DIR/out; array task N gets --seed N and $RUN_DIR/out/task-N (these override ARGS).
# Cores: one by default; submit with --cpus-per-task N (before JOB) and the search fits candidates in N worker
# processes (--jobs N, same results). A --jobs in ARGS wins. BLAS stays at one thread: the cores go to the workers,
# and multithreaded BLAS may round the final fold-5 fits differently from -c 1 runs. OMP_NUM_THREADS=1 alone isn't
# honored by these OpenBLAS builds on Sherlock (numpy's and scipy's copies both started at 16 threads on -c 16), so
# OPENBLAS_NUM_THREADS=1 is set too, and the script runs the whole experiment under threadpool_limits(1).
set -eo pipefail

source "${RUN_DIR:?submit with scripts/sherlock}/code/jobs/_env.sh"
out="$RUN_DIR/out"
extra=()
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  out="$RUN_DIR/out/task-$SLURM_ARRAY_TASK_ID"
  extra=(--seed "$SLURM_ARRAY_TASK_ID")
fi
cd "$RUN_DIR"
in_image env PYTHONPATH="$RUN_DIR/code/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PROJECT/.venv/bin/python" \
  "$RUN_DIR/code/scripts/run_synthetic_experiment.py" --jobs "${SLURM_CPUS_PER_TASK:-1}" "$@" \
  ${extra[@]+"${extra[@]}"} --out "$out"
