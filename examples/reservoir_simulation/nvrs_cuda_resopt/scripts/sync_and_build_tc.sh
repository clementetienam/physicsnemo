#!/usr/bin/env bash
# Sync the reservoir_simulator sources into the Linux build copy and rebuild only the
# Tensor Core binary + its test (fast iteration on the TC path).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM="$(cd "$HERE/../../reservoir_simulator" && pwd)"
# shellcheck source=/dev/null
source "$HERE/nvrs_env.sh"
rsync -a --exclude 'results/' --exclude 'runs/' --exclude '*-install/' --exclude 'opm-*/' --exclude 'build*/' \
  --exclude '*.o' --exclude '*.d' --exclude 'nvrs_cuda' --exclude 'nvrs_cuda_*' --exclude 'dataset/' \
  --exclude 'cutlass/' --exclude 'hypre/' --exclude 'amgx/' --exclude 'ginkgo*/' \
  "$SIM/full_reservoir_simulator/GPU_reservoir_simulator/cuda/src/" "$NVRS_CUDA_DIR/src/"
rsync -a "$SIM/full_reservoir_simulator/GPU_reservoir_simulator/cuda/include/" "$NVRS_CUDA_DIR/include/"
rsync -a "$SIM/full_reservoir_simulator/GPU_reservoir_simulator/cuda/tests/" "$NVRS_CUDA_DIR/tests/"
find "$NVRS_CUDA_DIR/src" "$NVRS_CUDA_DIR/include" "$NVRS_CUDA_DIR/tests" -type f -exec sed -i 's/\r$//' {} +
cd "$NVRS_CUDA_DIR"
make -j"$(nproc)" TENSORCORE=1 CUTLASS_DIR="$NVRS_CUDA_DIR/../../cutlass" > /tmp/tc_build.log 2>&1 || { grep -n "error" /tmp/tc_build.log | head -20; exit 1; }
echo "built nvrs_cuda_tc"
bash "$HERE/test_tensorcore.sh"
