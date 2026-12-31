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
# 4_wells.sh -- the well models: the 13 candidates (CCR variants, LSTM, FNO, analytical, per-well),
# the per-quantity hybrid chosen from them, and HM_MODELS.joblib for history matching. The CCR variants
# are spread over the GPUs, the rest runs on the first.
#
#   bash nvrs_wf/4_wells.sh
STAGE=wells; source "$(dirname "$0")/env.sh"
banner "13 well models + per-quantity hybrid" "Norne: 1-2 h on one Ada"
section "storage"
storage_setup
for _d in "$R/surrogate/data" "$R/surrogate/MODELS/PINO"; do
  [[ -n "$(ls -A "$_d" 2>/dev/null)" ]] || { say "STOPPED: $_d is empty (never made, or on a /tmp that was emptied)."
    say "  Run the earlier steps first:  bash nvrs_wf.sh label train"; exit 1; }
done
need_gb "$R/surrogate" 2 "the well models"                          # CCR folders, LSTMs, run logs: under 1 GB
section "wells"
cd "$SRC"
# the four CCR variants run side by side when there are several GPUs; every other step uses the first
run env NORNE_WELL_GPUS=${NORNE_WELL_GPUS:-$CUDA_VISIBLE_DEVICES} NTRAIN=$NTRAIN CUDA_VISIBLE_DEVICES=$GPU0 python moe_ccr.py $ARGS custom.model_Distributed=2
page ccr
