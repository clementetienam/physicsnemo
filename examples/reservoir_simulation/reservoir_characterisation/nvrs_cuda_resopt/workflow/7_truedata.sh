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
# 7_truedata.sh -- the observed data: the true model run in NVRS-CUDA, its WOPR, WWPR and WGPR
# saved for history matching (one GPU).  An earlier true run is reused if present.
#
#   bash workflow/7_truedata.sh
STAGE=truedata; source "$(dirname "$0")/env.sh"
banner "observed rates from the true model" "a few minutes"
section "true data"
REUSE=0; [[ -f "$R/surrogate/TRUE_MODEL_NVRS/FULLNORNE.UNSMRY" ]] && REUSE=1
run env NORNE_TRUE_REUSE=$REUSE CUDA_VISIBLE_DEVICES=$GPU0 python "$H/make_true_data.py"
