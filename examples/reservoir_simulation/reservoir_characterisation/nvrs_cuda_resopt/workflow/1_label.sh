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
# 1_label.sh -- the training data.  NVRS-CUDA runs NTRAIN prior members (default 110), NVRS_PER_GPU at
# a time on each GPU, and the results are packed into surrogate/data (the last NVAL are held out).
#
#   bash workflow/1_label.sh
STAGE=label; source "$(dirname "$0")/env.sh"
banner "$NTRAIN NVRS-CUDA runs -> surrogate/data" "Norne: ~25 min for 110 on one Ada, faster with more GPUs"
SLOTS=""; for g in ${CUDA_VISIBLE_DEVICES//,/ }; do SLOTS="$SLOTS $g:$NVRS_PER_GPU"; done
section "label"
cd "$SRC"
run env NVRS_SLOTS="${SLOTS# }" NVRS_JOBS=$((NGPU * NVRS_PER_GPU)) NORNE_KEEP_RUNS=val \
    python extract_data.py custom.numerical_solver=nvrs custom.enter=No custom.interest=Yes custom.ntrain=$NTRAIN
say "== label done $(date)"
