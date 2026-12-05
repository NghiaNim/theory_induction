#!/bin/bash
#SBATCH -p tdesilva,normal
#SBATCH -t 12:00:00
#SBATCH -c 2
#SBATCH --mem 12G
#SBATCH --mail-type END,FAIL
# Resources from job 54803080 (2026-12-05 pilot, 80 fills, 4 threads): 470 s, peak 6.7 GB, CPU 16 s (LLM-bound).
# Bindability labels, stage 5b of docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md: scripts/label_fills.py
# in the image, from this run's code snapshot (never $PROJECT/src). Paid LLM calls: send the key first with
# `scripts/sherlock secrets`; it is exported from the secrets file without being echoed.
#   scripts/sherlock submit labels --panel PANEL --prompts DIR --n N --budget USD [--threads T] [--out FILE]
# Output: $RUN_DIR/out/labels.jsonl (+ .vocab.json, llm_cache/) unless ARGS name an --out; point --out at a fixed path
# (e.g. under $WORK) to resume an earlier run: done fills are skipped and cached LLM replies cost nothing.
set -eo pipefail

source "${RUN_DIR:?submit with scripts/sherlock}/code/jobs/_env.sh"
secrets="$HOME/.config/theory_induction/env"
[ -f "$secrets" ] || { echo "labels.sbatch: no $secrets; run scripts/sherlock secrets first" >&2; exit 1; }
set -a; . "$secrets"; set +a
mkdir -p "$RUN_DIR/out"
cd "$RUN_DIR"
in_image env PYTHONPATH="$RUN_DIR/code/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PROJECT/.venv/bin/python" \
  "$RUN_DIR/code/scripts/label_fills.py" --out "$RUN_DIR/out/labels.jsonl" "$@"
