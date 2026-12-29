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
# Clean restart of the Norne chain from training on the labelled data (norne110.sh SKIP_LABEL=1 skips
# its own clean-start block, so it is done here first):
#   deleted:  GUI pages and their images, MLflow runs, forward results
#   moved to stale/before_retrain_<stamp>: the surrogate (MODELS/PINO), the per-well models, the CCR
#             machines, well_models_110, HM results, and the chain logs (the GUI then shows nothing old)
# The labelled data (surrogate/data) is kept.  Then norne110.sh runs train.py and post_train.sh (Ada).
set -uo pipefail
R=/mnt/g/NVIDIA/DevTech_work/physicsnemo_src/examples/reservoir_simulation/nvrs_cuda_resopt
H=$R/runs/norne_wf
B=$H/stale/before_retrain_$(date +%Y%m%d_%H%M)
mkdir -p "$B/MODELS" "$B/logs"
rm -rf "$H/reports"/*.html "$H/reports/_fig" "$R/surrogate/src/mlruns" "$R/surrogate/RESULTS/FORWARD_RESULTS"
rm -f "$R/surrogate/MODELS/learned_loss_weights.pt"
for f in PINO PERWELL; do [[ -e "$R/surrogate/MODELS/$f" ]] && mv "$R/surrogate/MODELS/$f" "$B/MODELS/"; done
for f in ML_MACHINE ML_MACHINE_gp ML_MACHINE_rock_gp ML_MACHINE_rock_xgb; do
  [[ -e "$R/surrogate/$f" ]] && mv "$R/surrogate/$f" "$B/"
done
[[ -e "$H/well_models_110" ]] && mv "$H/well_models_110" "$B/"
[[ -e "$R/surrogate/RESULTS/HM_RESULTS" ]] && mv "$R/surrogate/RESULTS/HM_RESULTS" "$B/"
for f in "$H"/*.log; do [[ -e "$f" ]] && mv "$f" "$B/logs/"; done
echo "cleaned; old models, results and logs in $B"
cd "$H" && SKIP_LABEL=1 exec bash norne110.sh
