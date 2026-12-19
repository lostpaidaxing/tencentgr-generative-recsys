# Shared by the two entrypoints. No dependency or GPU provisioning.
root="$PWD"
if command -v cygpath >/dev/null; then root="$(cygpath -m "$PWD")"; fi
export PYTHONPATH="$root/src"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XDG_CACHE_HOME="$root/work/runtime/$ROLE"
export TEMP="$XDG_CACHE_HOME/tmp" TMP="$XDG_CACHE_HOME/tmp" TMPDIR="$XDG_CACHE_HOME/tmp"
export HF_HOME="$XDG_CACHE_HOME/hf" TORCH_HOME="$XDG_CACHE_HOME/torch"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
mkdir -p "$TMP" "$NUMBA_CACHE_DIR" "$CUDA_CACHE_PATH"
