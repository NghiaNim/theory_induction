# Contained-env prologue: every jobs/*.sbatch sources this from the run's snapshot ($RUN_DIR/code/jobs/_env.sh).
# Sherlock is CentOS 7 (glibc 2.17) and the locked wheels need glibc >= 2.24, so Python and uv run inside an Apptainer
# image pinned by digest; the project's .venv is built inside it (setup) and its python only works there.
# Image in the project dir (push never touches .image/), caches in the work dir, no Python downloads, no dotfile edits.
# Host env vars pass into the image. Needs RUN_DIR, PROJECT, WORK (scripts/sherlock submit exports them).
# Gives: in_image CMD... (run CMD in the image), ensure_image (setup only), write_env_txt. Unless CREATE_ENV=1 (setup),
# it checks that the image and the venv exist and records versions in $RUN_DIR/env.txt.

: "${RUN_DIR:?not set: submit jobs with scripts/sherlock}" "${PROJECT:?not set}" "${WORK:?not set}"

# Tag 0.13.8-python3.12-trixie-slim: uv 0.13.8 (the version that wrote uv.lock), Python 3.12, Debian 13.
IMAGE_REF="docker://ghcr.io/astral-sh/uv@sha256:ee8a8854267a3bd09ac0364420803fb74a069068b5fb279a2cf1df664f7273db"
digest="${IMAGE_REF##*@sha256:}"
SIF="$PROJECT/.image/uv-0.13.8-python3.12-trixie-${digest:0:12}.sif"

command -v apptainer >/dev/null 2>&1 || { echo "_env.sh: apptainer is not on PATH in this job" >&2; exit 1; }
# Host modules and Python settings must not leak into the image (sticky modules stay; harmless).
if type ml >/dev/null 2>&1; then ml purge || true; fi
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV

export APPTAINER_CACHEDIR="$WORK/cache/apptainer"
export UV_CACHE_DIR="$WORK/cache/uv"
export UV_PYTHON_DOWNLOADS=never       # use the image's Python, never fetch one
export UV_NO_MANAGED_PYTHON=1
export UV_LINK_MODE=copy               # cache (scratch) and venv (group home) are different file systems
export UV_FROZEN=1                     # uv sync/run never rewrite uv.lock inside a job
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

in_image() { apptainer exec --bind "$PROJECT,$WORK" "$SIF" "$@"; }

# Pull the image if it is missing; atomic, in case two setup jobs race.
ensure_image() {
  [ -f "$SIF" ] && return 0
  local part="$SIF.tmp.$$" tmpdir="${L_SCRATCH_JOB:-$WORK/tmp}"
  mkdir -p "${SIF%/*}" "$APPTAINER_CACHEDIR" "$tmpdir"
  echo "pulling $IMAGE_REF -> $SIF"
  if ! APPTAINER_TMPDIR="$tmpdir" apptainer -q pull "$part" "$IMAGE_REF"; then
    rm -f "$part"
    echo "_env.sh: pulling $IMAGE_REF failed" >&2
    return 1
  fi
  mv -f "$part" "$SIF"
}

require_env() {
  [ -f "$SIF" ] || { echo "_env.sh: no image at $SIF; build the environment first: scripts/sherlock setup" >&2; exit 1; }
  # A regular file: .venv/bin/python links into the image, so it dangles on the host.
  [ -f "$PROJECT/.venv/pyvenv.cfg" ] ||
    { echo "_env.sh: no venv at $PROJECT/.venv; build the environment first: scripts/sherlock setup" >&2; exit 1; }
}

# Versions to $RUN_DIR/env.txt. Array tasks share it: write a private copy, then move it into place.
write_env_txt() {
  local tmp="$RUN_DIR/.env.txt.${SLURM_JOB_ID:-$$}"
  # shellcheck disable=SC2016  # expanded inside the image
  {
    echo "IMAGE_REF=$IMAGE_REF"
    echo "SIF=$SIF"
    in_image bash -c 'head -n 1 /etc/os-release; ldd --version | head -n 1; python -V; uv --version
                      uv pip freeze --python "$PROJECT/.venv/bin/python"'
  } >"$tmp" 2>&1 || echo "_env.sh: recording versions failed; see $RUN_DIR/env.txt" >&2
  mv -f "$tmp" "$RUN_DIR/env.txt"
}

if [ "${CREATE_ENV:-0}" != 1 ]; then
  require_env
  write_env_txt
fi
