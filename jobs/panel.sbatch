#!/bin/bash
#SBATCH -p tdesilva,normal
#SBATCH -t 00:20:00
#SBATCH -c 2
#SBATCH --mem 12G
#SBATCH --mail-type END,FAIL
# Resources from job 54803036 (2026-12-05): 70 s, peak 8.0 GB, single-threaded (CPU/wall 0.83). 64G had made Slurm
# allocate 5-9 cores for the memory; 12G on 2 cores fits both partitions (normal allows 8 GB per core).
# Panel build, stage 1 of docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md: scripts/build_panel.py in the
# image, from this run's code snapshot (never $PROJECT/src), over the scratch copy of the raw WRDS pull ($WORK/raw).
#   scripts/sherlock submit panel [ARGS for scripts/build_panel.py]   e.g. --start 2000-01-01 --end 2004-12-31
# Output: $RUN_DIR/out/panel.parquet and $RUN_DIR/out/summary.json (D1-D4, row counts, seconds, peak memory).
# If $WORK/raw was purged, refresh it from the kept copy first: rsync -a $PROJECT/data/raw/ $WORK/raw/
set -eo pipefail

source "${RUN_DIR:?submit with scripts/sherlock}/code/jobs/_env.sh"
mkdir -p "$RUN_DIR/out"
cd "$RUN_DIR"
in_image env PYTHONPATH="$RUN_DIR/code/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PROJECT/.venv/bin/python" \
  "$RUN_DIR/code/scripts/build_panel.py" --raw "$WORK/raw" --out "$RUN_DIR/out/panel.parquet" "$@"
