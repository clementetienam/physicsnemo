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
# nvrs_single_gpu.sh -- NVRS-CUDA on its own, one GPU, one MPI rank.
#
#   bash workflow/nvrs_single_gpu.sh                 # the Norne deck
#   bash workflow/nvrs_single_gpu.sh my/DECK.DATA    # any deck
#   CUDA_VISIBLE_DEVICES=2 bash workflow/nvrs_single_gpu.sh
#
# Output (fields, well rates, plots, nvrs.log) goes to runs/nvrs_1gpu/.
STAGE=nvrs_1gpu; source "$(dirname "$0")/env.sh"
DECK=$(realpath "${1:-$RESOPT_HOME/decks/NORNE.DATA}")
banner "NVRS-CUDA, 1 GPU: $DECK" "~40 s for Norne on one Ada"
OUT="$R/runs/nvrs_1gpu"; mkdir -p "$OUT"; cd "$OUT"
section "run"
run env CUDA_VISIBLE_DEVICES=$GPU0 mpirun -n 1 "$NVRS_CUDA_DIR/nvrs_cuda" "$DECK"
