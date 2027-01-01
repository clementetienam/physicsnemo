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
# run_all.sh -- the whole workflow, from one command.
#
#   bash nvrs_wf/run_all.sh                       # every stage not finished yet
#   TRAIN_MODE=physics bash nvrs_wf/run_all.sh    # no labels: without label, metrics and wells
#   NORNE_WALL_H=3.6 bash nvrs_wf/run_all.sh      # 4-hour sessions: training pauses, rerun to go on
#   START=4 bash nvrs_wf/run_all.sh               # from stage 4 (wells) on
#   rm nvrs_wf/.done/8_hm                         # to run stage 8 again
#
# Stages, in order (each is also its own script, see the README):
#   1_label 2_train 3_metrics 4_wells 5_compare 6_allsteps 7_truedata 8_hm 9_place
# A finished stage is marked in nvrs_wf/.done and skipped next time, so after a time limit or a
# failure the same command carries on where it stopped.
set -uo pipefail
D="$(cd "$(dirname "$0")" && pwd)"; mkdir -p "$D/.done"
CASE_NAME=$(grep -m1 '^ *DECK:' "$D/../surrogate/src/conf/DECK_CONFIG.yaml" | sed 's/.*\///; s/\.DATA.*//')
STAGES=(1_label 2_train 3_metrics 4_wells 5_compare 6_allsteps 7_truedata 8_hm 9_place)
source "$D/mode.sh"; check_mode all || exit 2
export TRAIN_MODE=${TRAIN_MODE:-$(sed -n 's/^ *training_mode: *"\{0,1\}\([a-z_]*\).*/\1/p' "$D/../surrogate/src/conf/DECK_CONFIG.yaml" | head -1)}
# the equations alone: nothing to label, no metrics page of a labelled training, no well models
[[ "$TRAIN_MODE" == physics ]] && STAGES=(2_train 5_compare 6_allsteps 7_truedata 8_hm 9_place)
echo "=============================================================================="
echo " Workflow: $CASE_NAME   learns from: $TRAIN_MODE"
for s in "${STAGES[@]}"; do
  [[ -f "$D/.done/$s" ]] && echo "   [done] $s" || echo "   [    ] $s"
done
echo "   start at    : stage ${START:-1}"
echo "   wall limit  : ${NORNE_WALL_H:-none} h (training)"
[[ "$TRAIN_MODE" == physics ]] && _b="Norne training, equations alone: about 4 to 5 h on one Ada, 1 to 2 h on 4 GB200" || _b="Norne training up to ~15 h on one Ada, ~3-4 h on 4 GB200 or VR NVL72"
echo "   budget      : $_b; the other steps a few hours"
echo "   started     : $(date)"
echo "=============================================================================="
# training data on a /tmp that was emptied: simulate again rather than fail in training
if [[ "$TRAIN_MODE" != physics && -f "$D/.done/1_label" && ! -f "$D/.done/2_train" && ! -s "$D/../surrogate/data/conversions.mat" ]]; then
  echo "== the training data are gone: stage 1 runs again"; rm -f "$D/.done/1_label"
fi
for s in "${STAGES[@]}"; do
  [[ ${s%%_*} -lt ${START:-1} || -f "$D/.done/$s" ]] && continue
  bash "$D/$s.sh"; rc=$?
  if [[ $s == 2_train ]] && tail -n 200 "$D/../runs/norne_wf/logs/train.log" | grep -q "wall-clock limit"; then
    echo "== training paused at NORNE_WALL_H: run the same command in the next session"; exit 0
  fi
  [[ $rc -ne 0 ]] && { echo "== $s FAILED (exit $rc): runs/norne_wf/logs/"; exit $rc; }
  touch "$D/.done/$s"
done
echo "== all stages done $(date)"
echo "   result pages: $(cd "$D/.." && pwd)/runs/norne_wf/reports/"
ls -1 "$D/../runs/norne_wf/reports/"*.html 2>/dev/null | sed 's/^/     /'
