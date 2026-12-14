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
#
# nvrs_multi_gpu.sh -- NVRS-CUDA on several GPUs with MPI.  One rank per GPU: the grid is split
# between the ranks, and each rank binds itself to its own GPU on the node.
#
#   bash workflow/nvrs_multi_gpu.sh                    # Norne on every GPU of the node
#   bash workflow/nvrs_multi_gpu.sh my/DECK.DATA 4     # any deck, 4 GPUs
#
# Several nodes (4 GPUs each, 2 nodes): the same binary under your launcher,
#   mpirun -n 8 --hostfile hosts --map-by ppr:4:node $NVRS_CUDA_DIR/nvrs_cuda DECK.DATA
#   srun -N 2 --ntasks-per-node=4 --gpus-per-node=4 $NVRS_CUDA_DIR/nvrs_cuda DECK.DATA
#
# Output goes to runs/nvrs_<N>gpu/.
STAGE=nvrs_mgpu; source "$(dirname "$0")/env.sh"
DECK=$(realpath "${1:-$RESOPT_HOME/decks/NORNE.DATA}"); N=${2:-$NGPU}
banner "NVRS-CUDA, $N GPUs (MPI): $DECK" "Norne is small; multi-GPU pays off from about 1M cells"
OUT="$R/runs/nvrs_${N}gpu"; mkdir -p "$OUT"; cd "$OUT"
section "run"
run mpirun -n $N "$NVRS_CUDA_DIR/nvrs_cuda" "$DECK"
