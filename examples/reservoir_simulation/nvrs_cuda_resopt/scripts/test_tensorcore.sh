#!/usr/bin/env bash
# Build and run NVRS-CUDA's Tensor Core Jacobian check (README: "Test the factorisation").
#   bash scripts/test_tensorcore.sh            -> runs tf32 and fp32 on GPU 0
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "$HERE/nvrs_env.sh"
cd "$NVRS_CUDA_DIR"
make -j"$(nproc)" TENSORCORE=1 CUTLASS_DIR="$NVRS_CUDA_DIR/../../cutlass" test_tc_jacobian > /tmp/tctest_build.log 2>&1 \
  || { echo "BUILD FAILED"; tail -20 /tmp/tctest_build.log; exit 1; }
for p in tf32 fp32; do
  echo "=== test_tc_jacobian $p"
  CUDA_VISIBLE_DEVICES="${GPU:-0}" ./test_tc_jacobian "$p" 2>&1 | tail -15
done
