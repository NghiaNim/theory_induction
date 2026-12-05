#!/bin/bash
#SBATCH -p tdesilva,normal
#SBATCH -t 02:00:00
#SBATCH -c 4
#SBATCH --mem 32G
#SBATCH --mail-type END,FAIL
# Generic job: runs one repo script in the image from this run's code snapshot. For short stages such as training the
# bindability gate:
#   scripts/sherlock submit py scripts/train_gate.py --labels FILE --out out/gate.pkl
# The first argument must be a script under scripts/; the rest go to it unchanged. Relative paths resolve inside the
# run dir: the job cd's there ($RUN_DIR/$WORK in ARGS are not expanded).
set -eo pipefail

source "${RUN_DIR:?submit with scripts/sherlock}/code/jobs/_env.sh"
script="${1:?usage: submit py scripts/X.py ARGS}"
case "$script" in
  scripts/*) ;;
  *) echo "py job: first argument must be scripts/*, got: $script" >&2; exit 2 ;;
esac
shift
mkdir -p "$RUN_DIR/out"
cd "$RUN_DIR"
in_image env PYTHONPATH="$RUN_DIR/code/src" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" "$PROJECT/.venv/bin/python" \
  "$RUN_DIR/code/$script" "$@"
