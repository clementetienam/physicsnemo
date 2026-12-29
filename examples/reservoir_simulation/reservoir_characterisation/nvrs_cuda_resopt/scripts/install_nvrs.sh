#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2024 - 2027 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Clement Etienam

# install_nvrs.sh -- build resopt's NVRS-CUDA (simulator/) and its solver stack under $RESOPT_HOME.
#
#   bash scripts/install_nvrs.sh                  # build what is missing
#   FORCE=1 bash scripts/install_nvrs.sh          # re-copy simulator/ and resume the build
#   TENSORCORE=0 bash scripts/install_nvrs.sh     # skip the Tensor Core binary (and CUTLASS)
#
# The simulator's source is part of resopt (simulator/).  It is copied to an ext4 build tree,
# $RESOPT_HOME/nvrs (line endings normalised: a checkout on a Windows drive has CRLF), and the
# simulator's own installer, benchmark/nvrs.sh install, builds HYPRE, AmgX, Ginkgo, OPM Flow
# (from source), Nsight Systems and nvrs_cuda, nvrs_cuda_fp64 and (TENSORCORE=1) nvrs_cuda_tc
# for this GPU.  It resumes after a failure; re-running it is cheap.
#
# Environment
#   RESOPT_HOME        where the build goes             (default ~/.resopt)
#   RESOPT_NVRS_HOME   the build tree                   (default $RESOPT_HOME/nvrs)
#   NVRS_SRC           simulator source                 (default simulator/ of this folder)
#   TENSORCORE         1 (default) or 0
set -uo pipefail

# RESOPT_HOME: inside this folder (gitignored), or ~/.resopt for a checkout on a Windows drive (WSL)
_R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; case "$_R" in /mnt/*) _H="$HOME/.resopt" ;; *) _H="$_R/.resopt" ;; esac
RESOPT_HOME="${RESOPT_HOME:-$_H}"
NVRS_HOME="${RESOPT_NVRS_HOME:-$RESOPT_HOME/nvrs}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NVRS_SRC="${NVRS_SRC:-$ROOT/simulator}"
TENSORCORE="${TENSORCORE:-1}"
CUDA_DIR="$NVRS_HOME/full_reservoir_simulator/GPU_reservoir_simulator/cuda"

say()  { echo "[nvrs] $*"; }
die()  { echo "[nvrs] ERROR: $*" >&2; exit 1; }

# WSL appends the Windows PATH (spaces, parentheses, a Windows nvcc.exe): keep it out of the build.
PATH="$(printf '%s' "$PATH" | tr ':' '\n' | grep -v '^/mnt/' | paste -sd: -)"; export PATH
[[ -x /usr/local/cuda/bin/nvcc ]] && export PATH=/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda
# Open MPI's wrapper finds its configuration from the path it is called by.  Called as
# /bin/mpicxx (Ubuntu's /bin -> /usr/bin link) it looks under the wrong prefix and nvcc fails
# with "Failed to preprocess host compiler properties", so name /usr/bin explicitly.
[[ -z "${MPICXX:-}" && -x /usr/bin/mpicxx ]] && export MPICXX=/usr/bin/mpicxx

command -v nvidia-smi >/dev/null || die "nvidia-smi not found: no GPU driver visible"
command -v nvcc >/dev/null       || die "nvcc not found: install the CUDA toolkit or use an NVIDIA HPC SDK container"
command -v mpicxx >/dev/null     || die "mpicxx not found: install Open MPI (apt install libopenmpi-dev openmpi-bin) or use the HPC SDK"
mkdir -p "$RESOPT_HOME"

# ---- 1. source: copy simulator/ into the build tree ---------------------------
[[ -d "$NVRS_SRC/full_reservoir_simulator" ]] || die "NVRS_SRC=$NVRS_SRC is not a simulator folder"
STAMP="$NVRS_HOME/.resopt_synced"
if [[ ! -f "$STAMP" || -n "${FORCE:-}" || -n "$(find "$NVRS_SRC" -newer "$STAMP" -type f -print -quit)" ]]; then
  [[ -L "$NVRS_HOME" ]] && rm -f "$NVRS_HOME"
  say "copy $NVRS_SRC -> $NVRS_HOME"
  mkdir -p "$NVRS_HOME"
  rsync -a --exclude 'results/' --exclude 'runs/' --exclude '*-install/' --exclude 'opm-*/' \
    --exclude '*.o' --exclude '*.d' --exclude 'nvrs_cuda' --exclude 'nvrs_cuda_*' "$NVRS_SRC/" "$NVRS_HOME/"
  find "$NVRS_HOME" -type f \( -name '*.sh' -o -name '*.cu' -o -name '*.cpp' -o -name '*.hpp' -o -name '*.h' \
    -o -name '*.cuh' -o -name 'Makefile' -o -name '*.py' -o -name '*.DATA' -o -name '*.cmake' \) \
    -exec sed -i 's/\r$//' {} +
  find "$NVRS_HOME" -name '*.sh' -exec chmod +x {} +
  touch "$STAMP"; SYNCED=1
else
  say "source in $NVRS_HOME is up to date with $NVRS_SRC"
fi

# ---- 2. build ----------------------------------------------------------------
want=(nvrs_cuda nvrs_cuda_fp64); [[ "$TENSORCORE" == 1 ]] && want+=(nvrs_cuda_tc)
missing=0; for b in "${want[@]}"; do [[ -x "$CUDA_DIR/$b" ]] || missing=1; done
if [[ $missing == 0 && -z "${SYNCED:-}" && -z "${FORCE:-}" ]]; then
  say "all binaries present in $CUDA_DIR"
else
  say "benchmark/nvrs.sh install  (TENSORCORE=$TENSORCORE; resumes after a failure)"
  ( cd "$CUDA_DIR/benchmark" && NVRS_IN_CONTAINER=1 TENSORCORE="$TENSORCORE" bash ./nvrs.sh install )
fi

rc=0
for b in "${want[@]}"; do
  if [[ -x "$CUDA_DIR/$b" ]]; then say "OK      $CUDA_DIR/$b"; else say "MISSING $b"; rc=1; fi
done
exit $rc
