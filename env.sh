export OBS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export XDG_CACHE_HOME="$OBS_ROOT/cache"
export TMPDIR="$OBS_ROOT/cache/tmp"
export TORCH_HOME="$OBS_ROOT/cache/torch"
export MPLCONFIGDIR="$OBS_ROOT/cache/matplotlib"
export QZCLI_HOME="$OBS_ROOT/cache/qz"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
