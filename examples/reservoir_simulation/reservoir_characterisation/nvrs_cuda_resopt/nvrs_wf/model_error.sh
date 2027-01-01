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
# model_error.sh -- the error of the forecast against NVRS-CUDA, needed by the history match. 8_hm.sh sources it; the app runs it:
#   bash nvrs_wf/model_error.sh
[[ -n "${STAGE:-}" ]] || { STAGE=hm; source "$(dirname "$0")/env.sh"; }
cd "$SRC"
# The match corrects the forecast by its measured error against NVRS-CUDA (competition_settings.model_error). That error comes from the
# held-out rocks of the labelling when their runs are there (runs/norne_wf/val_runs), else from ME_RUNS (10) new NVRS-CUDA runs. It is
# measured once and kept in surrogate/RESULTS/MODEL_ERROR until the networks, the well models, the forecast code, the settings or the
# data to match change; an earlier file is moved aside, not deleted.
ME="$R/surrogate/RESULTS/MODEL_ERROR"; HMR="$R/surrogate/RESULTS/HM_RESULTS"
if ! grep -E '^ *competition_settings:' conf/DECK_CONFIG.yaml | grep -qiE 'model_error: *"?no'; then
  made_for=$( { echo "${TRAIN_MODE:-yaml} ${NORNE_LABEL_FREE_FORWARD:-yaml}"; grep -E '^ *(training_mode|weights|forward|folder|noise_relative|competition_settings):' conf/DECK_CONFIG.yaml
                stat -c '%n %Y' "$R/surrogate/simulator_data/Flow.xlsx" "$R"/surrogate/MODELS/PINO/checkpoints_*/*.pth "$R"/surrogate/MODELS/PHYSICS_ONLY/checkpoints/*/last.pth \
                     "$R"/surrogate/ML_MACHINE*/clustersizescost.mat 2>/dev/null || true
                cat utils/well_hybrid.py utils/well_open_mask.py utils/ccr_utils.py utils/well_analytic.py physics_only/*.py label_free_service.py \
                    "$H"/well_models_*/well_model_choice.json 2>/dev/null || true; } | cksum )
  if [[ ! -f "$ME/model_error.npz" || "$(cat "$ME/made_for.txt" 2>/dev/null)" != "$made_for" ]]; then
    section "error of the forecast against NVRS-CUDA"
    if ls "$R"/surrogate/RESULTS/OOT/oot_d*_m1[0-9][0-9]/allsteps/RESULTS/True_Flow/*.UNSMRY > /dev/null 2>&1; then nruns=0
    else
      export NORNE_ME_HELDOUT="${NORNE_ME_HELDOUT:-$H/val_runs/Realisation*}"
      nruns=0; [[ $(ls $NORNE_ME_HELDOUT/*.UNSMRY 2>/dev/null | wc -l) -ge 3 ]] || nruns=${ME_RUNS:-10}
    fi
    [[ $nruns -gt 0 ]] && say "  no held-out runs on disk: $nruns NVRS-CUDA runs are made first"
    [[ -f "$ME/model_error.npz" ]] && mv "$ME" "${ME}_before_$(date +%m%d_%H%M%S)"
    C="++custom.INVERSE_PROBLEM.competition_settings"
    run env NORNE_ME_ONLY=1 NVRS_CHECK_GPUS=$CUDA_VISIBLE_DEVICES NVRS_CHECK_PER_GPU=$NVRS_PER_GPU CUDA_VISIBLE_DEVICES=$GPU0 python run_inverse.py $ARGS custom.model_Distributed=2 custom.INVERSE_PROBLEM.assimilation=SMC \
        custom.INVERSE_PROBLEM.competition=No custom.INVERSE_PROBLEM.Ensemble_size=20 $C.model_error_runs=$nruns
    [[ -f "$ME/model_error.npz" ]] || { say "  the error of the forecast was not measured: see $LOG"; exit 1; }
    echo "$made_for" > "$ME/made_for.txt"
    [[ -d "$HMR" ]] && mv "$HMR" "$ME/run_$(date +%m%d_%H%M%S)"          # what this step wrote there; the match starts clean
  fi
fi
true
