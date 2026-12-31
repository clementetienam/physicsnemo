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
# fast_solver.sh -- the fast solver of the label-free code on its own, one GPU.  No networks, no training.
#
#   bash nvrs_wf.sh fast                              # the deck of surrogate/src/conf/DECK_CONFIG.yaml (Norne)
#   bash nvrs_wf.sh fast A/FIELD.DATA B/FIELD.DATA --run-deck RUN.DATA     # your decks, run together
#   bash nvrs_wf.sh fast --help                       # all options
#
# It is approximate; NVRS-CUDA (bash nvrs_wf.sh nvrs) is the reference.
# Output (rates.csv, states, a page) goes to runs/fast_solver/ unless --out says otherwise.
STAGE=fast_solver; source "$(dirname "$0")/env.sh"
banner "fast solver, 1 GPU" "~20 s for Norne on one Ada, plus start-up"
section "run"
run env CUDA_VISIBLE_DEVICES=$GPU0 python "$SRC/physics_only/simulate.py" --out "$R/runs/fast_solver" "$@"
