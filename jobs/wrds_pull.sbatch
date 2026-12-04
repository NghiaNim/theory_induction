#!/bin/bash
#SBATCH -p tdesilva,normal
#SBATCH -t 24:00:00
#SBATCH -c 2
#SBATCH --mem 16G
#SBATCH --mail-type END,FAIL
# Raw WRDS pull (docs/superpowers/specs/2026-12-03-wrds-pull-design.md): scripts/wrds_pull.py in the image, with a
# throwaway env (wrds pins pandas < 2.3), into $WORK/raw (scratch), then copied to $PROJECT/data/raw, group-readable.
#   scripts/sherlock submit wrds_pull [ARGS for scripts/wrds_pull.py]   e.g. --tables crsp.msenames for a first test
# Credentials: ~/.pgpass on Sherlock only. One WRDS connection per run, so at most one Duo push: approve it.
# A rerun resumes: chunks whose parquet already exists in $WORK/raw are skipped (failed chunks are retried).
set -eo pipefail

source "${RUN_DIR:?submit with scripts/sherlock}/code/jobs/_env.sh"
raw="$WORK/raw"
dest="$PROJECT/data/raw"
mkdir -p "$raw" "$dest"
cd "$RUN_DIR"
status=0
# (uv warns that UV_FROZEN has no effect with --no-project; harmless.)
in_image uv run --no-project --with wrds==3.5.0 --with pyarrow python "$RUN_DIR/code/scripts/wrds_pull.py" \
  --user "$USER" --out "$raw" "$@" || status=$?
# On the host (GNU rsync 3.1.2), even if some chunks failed, so partial progress persists. Temp files of a write that
# was killed (.<chunk>.parquet.<pid>.tmp) are left out.
rsync -a --exclude '*.tmp' "$raw/" "$dest/"
chmod -R g+rX "$dest"
echo "wrds_pull: pull exited $status; $raw copied to $dest"
exit "$status"
