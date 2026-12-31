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
# 6_allsteps.sh -- the same comparison on every report step (247 on Norne): well rates (WOPR, WWPR, WGPR) and
# accuracy at every step; maps stay at the 10 trained steps (one GPU).  The compare page is rebuilt
# with the 247-step rates.
#
# 5_compare.sh does this too; run it alone to redo the 247-step part only.
#
#   bash nvrs_wf/6_allsteps.sh
STAGE=allsteps; source "$(dirname "$0")/env.sh"
banner "surrogate vs NVRS-CUDA, every report step" "Norne: ~15 min on one Ada"
section "allsteps"
bash "$H/clear_logs.sh" allsteps                                     # earlier all-steps logs to stale_logs/
cd "$SRC"
run env CUDA_VISIBLE_DEVICES=$GPU0 NORNE_ALL_STEPS=1 NORNE_COMPARE_PAGE=1 python inference.py $ARGS custom.model_Distributed=2
page allsteps
page compare
