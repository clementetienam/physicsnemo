#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2024 - 2026 NVIDIA CORPORATION & AFFILIATES.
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

#SBATCH --job-name=nvrs-cuda
#SBATCH --nodes=4                 # multi-node
#SBATCH --ntasks-per-node=4       # 4 GPUs (GB200) per node → 4 ranks/node
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --exclusive
# Authors: Clement Etienam, Tsubasa Onishi, Oleg Ovcharenko,
#          Nick Luiken, Issam Said
#
# slurm_multinode.sh — NVRS-CUDA across N nodes × G GPUs.  Total ranks =
# nodes*ntasks-per-node; each rank binds one GPU and owns one K-slab of the
# reservoir.  HYPRE's BoomerAMG pressure solve runs distributed over all ranks.
#
#   sbatch scripts/slurm_multinode.sh decks/RESERVOIR.DATA
set -euo pipefail

DECK="${1:-decks/RESERVOIR.DATA}"
EXE="${EXE:-build/nvrs_cuda}"

module load cuda openmpi 2>/dev/null || true
if [[ -n "${HYPRE_FP32_DIR:-}" ]]; then
  export LD_LIBRARY_PATH="$HYPRE_FP32_DIR/lib:$HYPRE_FP32_DIR/lib64:${LD_LIBRARY_PATH:-}"
fi

# One rank per GPU; map ranks to GPUs round-robin (handled in main.cu too).
export NCCL_DEBUG=WARN
srun --mpi=pmix --gpu-bind=closest "$EXE" "$DECK"
