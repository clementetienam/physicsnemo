#!/usr/bin/env bash
# Source this to run NVRS-CUDA from the Linux build copy:  source scripts/nvrs_env.sh
NVRS_BUILD_DIR="${NVRS_BUILD_DIR:-$HOME/nvrs_build}"
PATH="$(printf '%s' "$PATH" | tr ':' '\n' | grep -v '^/mnt/' | paste -sd: -)"; export PATH
[[ -x /usr/local/cuda/bin/nvcc ]] && export PATH=/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda
for e in full_reservoir_simulator/Mixed_precision/hypre_env.sh full_reservoir_simulator/amgx-install/amgx_env.sh \
         full_reservoir_simulator/ginkgo-install/ginkgo_env.sh; do
  # shellcheck disable=SC1090
  [[ -f "$NVRS_BUILD_DIR/$e" ]] && source "$NVRS_BUILD_DIR/$e" >/dev/null 2>&1
done
export MPICXX=/usr/bin/mpicxx OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
export NVRS_CUDA_DIR="$NVRS_BUILD_DIR/full_reservoir_simulator/GPU_reservoir_simulator/cuda"
