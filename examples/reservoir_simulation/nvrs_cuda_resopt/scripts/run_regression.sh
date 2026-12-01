#!/usr/bin/env bash
# Norne precision regression through reservoir_simulator/run_compar_tensor_core.sh, in the Linux build copy.
#   bash scripts/run_regression.sh [DECK] [REPEATS] [GPU]
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "$HERE/nvrs_env.sh"
DECK="${1:-NORNE}"; REPEATS="${2:-1}"; GPU="${3:-0}"
OUT="$HERE/../runs/regression"; mkdir -p "$OUT"
cd "$NVRS_BUILD_DIR"
CUDA_VISIBLE_DEVICES="$GPU" NVRS_IN_CONTAINER=1 REPEATS="$REPEATS" ./run_compar_tensor_core.sh "$DECK"
rc=$?
cp -f "$NVRS_CUDA_DIR/benchmark/runs/amgx_compare/summary_${DECK}.txt" "$OUT/" 2>/dev/null
cp -f "$NVRS_CUDA_DIR/benchmark/runs/amgx_compare/${DECK}"_*.log "$OUT/" 2>/dev/null
exit $rc
