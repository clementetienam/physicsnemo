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

# Source this to run NVRS-CUDA from resopt's install:   source scripts/nvrs_env.sh
# Sets NVRS_CUDA_DIR (the folder holding nvrs_cuda) and the AmgX / HYPRE / Ginkgo libraries.
# RESOPT_HOME: inside this folder (gitignored), or ~/.resopt for a checkout on a Windows drive (WSL)
_R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; case "$_R" in /mnt/*) _H="$HOME/.resopt" ;; *) _H="$_R/.resopt" ;; esac
RESOPT_HOME="${RESOPT_HOME:-$_H}"; export RESOPT_HOME
# A simulator already built in simulator/ (by nvrs.sh install) is used as it is, instead of a second build.
_cu=full_reservoir_simulator/GPU_reservoir_simulator/cuda/nvrs_cuda
if [[ -z "${RESOPT_NVRS_HOME:-}" && ! -x "$RESOPT_HOME/nvrs/$_cu" && -x "$_R/simulator/$_cu" ]]; then RESOPT_NVRS_HOME="$_R/simulator"; fi
NVRS_HOME="${RESOPT_NVRS_HOME:-${RESOPT_NVRS_BUILD:-$RESOPT_HOME/nvrs}}"
export RESOPT_NVRS_HOME="$NVRS_HOME"   # the Python stages run the same build
PATH="$(printf '%s' "$PATH" | tr ':' '\n' | grep -v '^/mnt/' | paste -sd: -)"; export PATH
[[ -x /usr/local/cuda/bin/nvcc ]] && export PATH=/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda
for e in full_reservoir_simulator/Mixed_precision/hypre_env.sh full_reservoir_simulator/amgx-install/amgx_env.sh \
         full_reservoir_simulator/ginkgo-install/ginkgo_env.sh; do
  # shellcheck disable=SC1090
  [[ -f "$NVRS_HOME/$e" ]] && source "$NVRS_HOME/$e" >/dev/null 2>&1
done
[[ -x /usr/bin/mpicxx ]] && export MPICXX=/usr/bin/mpicxx
unset SLURM_PROCID   # else PhysicsNeMo waits for other tasks of the Slurm job (torchrun sets its own ranks)
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
export NVRS_CUDA_DIR="$NVRS_HOME/full_reservoir_simulator/GPU_reservoir_simulator/cuda"
