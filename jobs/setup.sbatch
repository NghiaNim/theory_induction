#!/bin/bash
#SBATCH -p tdesilva,normal
#SBATCH -t 00:30:00
#SBATCH -c 2
#SBATCH --mem 4G
#SBATCH --mail-type END,FAIL
# Resources from job 54803032 (2026-12-05): 130 s, peak 1.2 GB, CPU/wall 1.2 (uv sync + the fast suite).
# Build the environment on a compute node: pull the pinned image if missing, uv sync --frozen the project's .venv
# inside it, then run the fast suite there. Sherlock's environment is accepted when it passes.
# Submit with: scripts/sherlock setup
set -eo pipefail

CREATE_ENV=1
source "${RUN_DIR:?submit with scripts/sherlock}/code/jobs/_env.sh"
ensure_image
# shellcheck disable=SC2016  # expanded inside the image
in_image bash -c '
set -e
cd "$PROJECT"
# A venv not built on this image (say, on the host Python) cannot run here: move it aside and let uv rebuild it.
want=$(python3 -c "import sys; print(sys.base_prefix)")
if [ -d .venv ] && [ "$(.venv/bin/python -c "import sys; print(sys.base_prefix)" 2>/dev/null)" != "$want" ]; then
  old=".venv.unusable-$(date +%Y%m%d-%H%M%S)"
  echo "setup: $PROJECT/.venv was not built on this image; moved it to $old"
  mv .venv "$old"
fi
uv sync --frozen'
write_env_txt
# The fast suite minus the two files that test laptop tooling (git, rsync, ssh), which the image doesn't have.
# shellcheck disable=SC2016
in_image bash -c 'cd "$PROJECT" && EVAL_LOG_DIR="$RUN_DIR/evals" scripts/eval fast \
  --ignore=tests/test_eval_script.py --ignore=tests/test_sherlock_script.py'
