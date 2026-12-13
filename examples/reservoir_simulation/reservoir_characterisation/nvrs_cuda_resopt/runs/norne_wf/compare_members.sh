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
# The comparison pages on a training member and on a held-out member, 10 report steps and all
# 247, each run filed under surrogate/RESULTS/COMPARE_SAVED/<compare|allsteps>_<train|test> for
# section_reports.py, which puts the training member first and the held-out member second.
#   TRAIN_MEMBER=9 TEST_MEMBER=105 bash compare_members.sh
set -u
WF="$(cd "$(dirname "$0")" && pwd)"
SUR="$WF/../../surrogate"
TRAIN_MEMBER="${TRAIN_MEMBER:-9}"
TEST_MEMBER="${TEST_MEMBER:-105}"
source "${NORNE_VENV:-/root/physicsnemo_venv}/bin/activate"
export MPLBACKEND=Agg CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}" NVRS_GPU=1 \
       MLFLOW_ALLOW_FILE_STORE=true PYTHONUNBUFFERED=1 RESOPT_NVRS_HOME="${RESOPT_NVRS_HOME:-/root/nvrs_build}" \
       NORNE_VAL_FRAC="${NORNE_VAL_FRAC:-0.0909091}" NORNE_WELL_HEAD_LAYOUT="${NORNE_WELL_HEAD_LAYOUT:-fixed}"
OV="custom.fno_type=PINO custom.ntrain=110 custom.interest=No custom.enter=No custom.file_response=no custom.reset_models=No custom.model_Distributed=2"
CR="$SUR/RESULTS/FORWARD_RESULTS/RESULTS/COMPARE_RESULTS"
SAVED="$SUR/RESULTS/COMPARE_SAVED"
mkdir -p "$SAVED" "$WF/stale_logs"
# ONLY=allsteps runs just the every-report-step comparison (the trained-step pages stay as they are)
# bash "$WF/clear_logs.sh" compare allsteps
if [ "${ONLY:-}" = allsteps ]; then bash "$WF/clear_logs.sh" allsteps; else bash "$WF/clear_logs.sh" compare allsteps; fi

file_run() {  # $1 = compare|allsteps, $2 = train|test : copy the run's results into SAVED
  local dst="$SAVED/$1_$2"
  [ -d "$dst" ] && mv "$dst" "$SUR/RESULTS/stale/$(basename "$dst")_$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$SUR/RESULTS/stale"
  if [ "$1" = compare ]; then
    mkdir -p "$dst" && (cd "$CR" && tar --exclude='ALL_STEPS_*' -cf - .) | (cd "$dst" && tar -xf -)
  else
    src=$(ls -d "$CR"/PINO/ALL_STEPS_*/RESULTS/COMPARE_RESULTS 2>/dev/null | tail -1)
    [ -n "$src" ] && cp -r "$src" "$dst"
  fi
  echo "== filed $1 $2 -> $dst ($(date))"
}

cd "$SUR/src"
for st in train test; do
  [ "${ONLY:-}" = allsteps ] && continue
  m=$TRAIN_MEMBER; [ "$st" = test ] && m=$TEST_MEMBER
  echo "== 10-step comparison, $st member $m ($(date))"
  NORNE_INFER_MEMBER=$m python inference.py $OV > "$WF/inference_compare_$st.log" 2>&1; echo "   exit $?"
  file_run compare $st
done
for st in train test; do
  # SETS="test" (or "train") redoes one member only
  [ -n "${SETS:-}" ] && [[ " $SETS " != *" $st "* ]] && continue
  m=$TRAIN_MEMBER; [ "$st" = test ] && m=$TEST_MEMBER
  echo "== 247-step comparison, $st member $m ($(date))"
  NORNE_INFER_MEMBER=$m NORNE_ALL_STEPS=1 NORNE_ALL_STEPS_N=${NORNE_ALL_STEPS_N:-} python inference.py $OV > "$WF/inference_allsteps_$st.log" 2>&1; echo "   exit $?"
  file_run allsteps $st
done
# cd "$WF" && python section_reports.py compare | tail -1 && python section_reports.py allsteps | tail -1
cd "$WF" && { [ "${ONLY:-}" = allsteps ] || python section_reports.py compare | tail -1; } && python section_reports.py allsteps | tail -1
echo "== compare_members done ($(date))"
