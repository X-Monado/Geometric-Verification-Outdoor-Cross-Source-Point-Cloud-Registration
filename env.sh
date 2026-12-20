base="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$base:$base/core:$base/outdoor_registration/vendor"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE MAX_JOBS=2
export PYTHONDONTWRITEBYTECODE=1
export TORCH_EXTENSIONS_DIR="$base/.build/extensions"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.4}"
export PATH="$CUDA_HOME/bin:$PATH"
cd "$base"
