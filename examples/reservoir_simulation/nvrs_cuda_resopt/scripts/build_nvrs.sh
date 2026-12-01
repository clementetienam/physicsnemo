#!/usr/bin/env bash
# build_nvrs.sh — build NVRS-CUDA and its solver stack from a patched Linux-side copy.
#
#   bash scripts/build_nvrs.sh            # build what is missing
#   FORCE=1 bash scripts/build_nvrs.sh    # re-sync, re-patch and resume the install
#
# The repository on the Windows drive is never modified: it is rsync'd to
# NVRS_BUILD_DIR (ext4, default ~/nvrs_build), line endings are normalised, the
# resopt patch (pressure prior + comparison-script check) is applied there, and
# the simulator's own benchmark/nvrs.sh install builds HYPRE, AmgX, Ginkgo,
# OPM Flow, Nsight and nvrs_cuda (+ _tc with TENSORCORE=1, + _fp64) for this GPU.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SIM="$(cd "$HERE/../reservoir_simulator" && pwd)"
BUILD="${NVRS_BUILD_DIR:-$HOME/nvrs_build}"
CUDA_DIR="$BUILD/full_reservoir_simulator/GPU_reservoir_simulator/cuda"
# WSL appends the Windows PATH (with spaces, parentheses and a Windows nvcc.exe); keep it out of the build.
PATH="$(printf '%s' "$PATH" | tr ':' '\n' | grep -v '^/mnt/' | paste -sd: -)"; export PATH
[[ -x /usr/local/cuda/bin/nvcc ]] && export PATH=/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda
# OpenMPI's wrapper finds its configuration from the path it is called by.  Called as
# /bin/mpicxx (Ubuntu's /bin -> /usr/bin symlink) it looks under the wrong prefix and nvcc
# fails with "Failed to preprocess host compiler properties", so name /usr/bin explicitly.
[[ -z "${MPICXX:-}" && -x /usr/bin/mpicxx ]] && export MPICXX=/usr/bin/mpicxx

have_all() { for b in nvrs_cuda nvrs_cuda_tc nvrs_cuda_fp64; do [[ -x "$CUDA_DIR/$b" ]] || return 1; done; }
if have_all && [[ -z "${FORCE:-}" ]]; then echo "[build] all binaries present in $CUDA_DIR"; exit 0; fi

echo "[build] sync $SIM -> $BUILD"
mkdir -p "$BUILD"
# Files the resopt patch creates: remove them so the patch re-applies cleanly onto the fresh sync.
rm -f "$CUDA_DIR/include/pressure_prior.hpp" "$CUDA_DIR/src/pressure_prior.cu" 2>/dev/null || true
rsync -a --exclude 'results/' --exclude 'runs/' --exclude '*-install/' --exclude 'opm-*/' \
  --exclude '*.o' --exclude '*.d' --exclude 'nvrs_cuda' --exclude 'nvrs_cuda_*' "$SIM/" "$BUILD/"
find "$BUILD" -type f \( -name '*.sh' -o -name '*.cu' -o -name '*.cpp' -o -name '*.hpp' -o -name '*.h' \
  -o -name '*.cuh' -o -name 'Makefile' -o -name '*.py' -o -name '*.DATA' -o -name '*.cmake' \) \
  -exec sed -i 's/\r$//' {} +
find "$BUILD" -name '*.sh' -exec chmod +x {} +
if ( cd "$BUILD" && patch -p1 -N --dry-run --silent < "$HERE/patches/nvrs_cuda_resopt.patch" >/dev/null 2>&1 ); then
  ( cd "$BUILD" && patch -p1 -N --silent < "$HERE/patches/nvrs_cuda_resopt.patch" ) && echo "[build] patch applied"
else
  echo "[build] patch already applied"
fi
echo "[build] TENSORCORE=1 ./nvrs.sh install"
cd "$CUDA_DIR/benchmark" && NVRS_IN_CONTAINER=1 TENSORCORE=1 ./nvrs.sh install
rc=$?
for b in nvrs_cuda nvrs_cuda_tc nvrs_cuda_fp64; do
  [[ -x "$CUDA_DIR/$b" ]] && echo "[build] OK      $b" || echo "[build] MISSING $b"
done
exit $rc
