#!/bin/bash
#SBATCH -p tdesilva,normal
#SBATCH -t 2-00:00:00
#SBATCH -c 8
#SBATCH --mem 32G
#SBATCH --mail-type END,FAIL
# Induction rounds, stage 6 of docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md: scripts/run_induction.py
# in the image, from this run's code snapshot (never $PROJECT/src). Needs the OpenRouter key in the secrets file
# (scripts/sherlock secrets); it is exported from there, never echoed.
#   scripts/sherlock submit induction --panel PANEL.parquet --gate gate.pkl --prompts DIR --out DIR [ARGS]
# The search fits candidates in one worker process per core (--jobs, same results); a --jobs in ARGS wins. BLAS stays
# at one thread (see jobs/synthetic.sbatch). Out of time or budget: submit the same command with the same --out and
# finished rounds, searches and cached LLM completions are reused.
set -eo pipefail

source "${RUN_DIR:?submit with scripts/sherlock}/code/jobs/_env.sh"
secrets="$HOME/.config/theory_induction/env"
[ -r "$secrets" ] || { echo "induction.sbatch: no secrets file; run scripts/sherlock secrets" >&2; exit 1; }
set -a; . "$secrets"; set +a
cd "$RUN_DIR"
in_image env PYTHONPATH="$RUN_DIR/code/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PROJECT/.venv/bin/python" \
  "$RUN_DIR/code/scripts/run_induction.py" --jobs "${SLURM_CPUS_PER_TASK}" "$@"
