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
# 8_hm.sh -- history matching: aREKI with the 110 rocks of Ensemble_size on the surrogate, sharded over every GPU with
# torchrun, on every report step, assimilated up to ASSIM_STEPS (200); the champions are checked in NVRS-CUDA.
#
#   bash nvrs_wf.sh hm                             # every GPU on the node (torchrun)
#   bash nvrs_wf.sh hm --gpus 1                    # one GPU (plain python)
STAGE=hm; source "$(dirname "$0")/env.sh"
banner "history matching on $NGPU GPU(s)" "Norne: ~1.3 h on one Ada"
cd "$SRC"

source "$R/nvrs_wf/model_error.sh"                                    # the error of the forecast against NVRS-CUDA, measured once

section "history matching"
# HM_METHODS="aREKI,ESMDA": these methods start from the same rocks and compete; the best, checked in NVRS-CUDA, goes to placement
M=()
if [[ -n "${HM_METHODS:-}" ]]; then
  M=("++custom.INVERSE_PROBLEM.competition_settings.entrants=\"$HM_METHODS\"")
  P="$H/reports/hm.html"; [[ -f "$P" ]] && cp -p "$P" "$H/reports/hm_$(date -r "$P" +%m%d_%H%M).html"     # the page of the earlier match stays
fi
if [[ $NGPU -gt 1 ]]; then
  run env OMP_NUM_THREADS=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1 torchrun --standalone --nproc_per_node=$NGPU \
      run_inverse.py $ARGS custom.model_Distributed=1 "${M[@]+"${M[@]}"}" \
  || { say "  multi-GPU history matching failed: again on GPU $GPU0 alone"
       run env CUDA_VISIBLE_DEVICES=$GPU0 python run_inverse.py $ARGS custom.model_Distributed=2 "${M[@]+"${M[@]}"}"; }
else
  run env CUDA_VISIBLE_DEVICES=$GPU0 python run_inverse.py $ARGS custom.model_Distributed=2 "${M[@]+"${M[@]}"}"
fi
page hm
