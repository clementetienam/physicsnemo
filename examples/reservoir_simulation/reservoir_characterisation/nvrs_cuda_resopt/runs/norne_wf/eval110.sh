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
# The trained PINO on the labelled data exactly as training fed it (NORNE_EVAL_ONLY): closed-loop
# rollout from the true initial state on every member; the last NORNE_VAL_FRAC were held out.  One GPU:
# the first of CUDA_VISIBLE_DEVICES (default 1, the Ada of the workstation).  Runs from any folder, with
# the python that called it (EVAL_PYTHON) or the one on the path.
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; R="$(cd "$H/../.." && pwd)"
PY=${EVAL_PYTHON:-$(command -v python || command -v python3)}
[ -n "$PY" ] || { echo "eval110: no python found" >&2; exit 1; }
export NORNE_VAL_FRAC=${NORNE_VAL_FRAC:-0.0909091}   # default: 10 held out of 110, members 100-109
GPU=${CUDA_VISIBLE_DEVICES:-1}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU%%,*} MLFLOW_ALLOW_FILE_STORE=true PYTHONUNBUFFERED=1
OUT="$H/well_models_110"; mkdir -p "$OUT" || exit 1
export NORNE_EVAL_ONLY=1 NORNE_EVAL_OUT="${NORNE_EVAL_OUT:-$OUT/eval110_rollout.csv}"
cd "$R/surrogate/src" || exit 1
"$PY" train.py custom.fno_type=PINO custom.ntrain="${NTRAIN:-110}" custom.interest=No custom.enter=No \
  custom.file_response=no custom.reset_models=No custom.model_Distributed=1 batch_size.grid_fno=4 \
  > "$OUT/eval110.log" 2>&1
rc=$?
echo "== eval110 exit $rc ($(date))" >> "$OUT/eval110.log"
[ $rc -eq 0 ] || { echo "eval110 failed ($rc); last lines of $OUT/eval110.log:"; tail -n 25 "$OUT/eval110.log"; }
exit $rc
