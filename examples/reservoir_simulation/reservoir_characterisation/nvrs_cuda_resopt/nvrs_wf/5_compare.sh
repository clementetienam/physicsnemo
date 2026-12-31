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
# 5_compare.sh -- the surrogate against NVRS-CUDA on one member: well rates and accuracy on every report step
# (247 on Norne), pressure and saturation maps and movies at the 10 trained steps (one GPU).
#
#   bash nvrs_wf/5_compare.sh
STAGE=compare; source "$(dirname "$0")/env.sh"
banner "surrogate vs NVRS-CUDA, every report step" "Norne: ~10 min on one Ada"
export NORNE_INFER_MEMBER=${NORNE_INFER_MEMBER:-$((RANDOM % (NTRAIN - NVAL)))}   # the same rock in both parts
say "  rock        : $NORNE_INFER_MEMBER (NORNE_INFER_MEMBER chooses another)"
section "maps at the trained steps"
bash "$H/clear_logs.sh" compare                                      # earlier compare logs to stale_logs/
cd "$SRC"
run env CUDA_VISIBLE_DEVICES=$GPU0 NORNE_COMPARE_PAGE=1 python inference.py $ARGS custom.model_Distributed=2
section "well rates on every report step"
run env CUDA_VISIBLE_DEVICES=$GPU0 NORNE_ALL_STEPS=1 NORNE_COMPARE_PAGE=1 python inference.py $ARGS custom.model_Distributed=2
page allsteps
page compare
mkdir -p "$R/nvrs_wf/.done"; touch "$R/nvrs_wf/.done/6_allsteps"                                  # done here: "all" does not repeat it
