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
# 5_compare.sh -- the surrogate against NVRS-CUDA on one member at the 10 trained steps: pressure
# and saturation maps, movies and accuracy (one GPU).
#
#   bash nvrs_wf/5_compare.sh
STAGE=compare; source "$(dirname "$0")/env.sh"
banner "surrogate vs NVRS-CUDA, 10 trained steps" "Norne: ~5 min on one Ada"
section "compare"
bash "$H/clear_logs.sh" compare                                      # earlier compare logs to stale_logs/
cd "$SRC"
run env CUDA_VISIBLE_DEVICES=$GPU0 python inference.py $ARGS custom.model_Distributed=2
page compare
