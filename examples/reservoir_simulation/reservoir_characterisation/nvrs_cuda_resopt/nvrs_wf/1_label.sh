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
#   bash nvrs_wf/1_label.sh
STAGE=label; source "$(dirname "$0")/env.sh"
banner "$NTRAIN NVRS-CUDA runs -> surrogate/data" "Norne: ~25 min for 110 on one Ada, faster with more GPUs"
SLOTS=""; for g in ${CUDA_VISIBLE_DEVICES//,/ }; do SLOTS="$SLOTS $g:$NVRS_PER_GPU"; done
section "storage"
storage_setup; runs_setup
section "label"
cd "$SRC"
# a progress line every minute: the Python side prints only now and then while the simulations run
MARK="$H/logs/.label_start"; touch "$MARK"
( while sleep "${LABEL_PROGRESS_S:-60}"; do
    logs=$(find "$R/surrogate/RUNS" -maxdepth 2 -name nvrs.log -newer "$MARK" 2>/dev/null || true)
    [[ -n "$logs" ]] || continue
    n=$(printf '%s\n' "$logs" | tr '\n' '\0' | xargs -0 grep -al 'simulation finished in' 2>/dev/null | wc -l || true)
    say "  $(date +%T)  simulations finished: $n of $NTRAIN   running now: $(pgrep -xc nvrs_cuda || true)"
    [[ "$n" -lt "$NTRAIN" ]] || break
  done ) &
PROG=$!; trap 'kill $PROG 2>/dev/null || true' EXIT
unset NVRS_GPU                                                       # labelling spreads runs over NVRS_SLOTS instead
run env NVRS_SLOTS="${SLOTS# }" NVRS_JOBS=$((NGPU * NVRS_PER_GPU)) NORNE_KEEP_RUNS=val \
    MASTER_ADDR=127.0.0.1 MASTER_PORT=${MASTER_PORT:-12355} TRITON_JIT=0 \
    python extract_data.py custom.numerical_solver=nvrs custom.enter=No custom.interest=Yes custom.ntrain=$NTRAIN
section "check"
for f in conversions.mat data_train.pkl.gz data_test.pkl.gz data_train_peaceman.pkl.gz data_test_peaceman.pkl.gz \
         static.pkl.gz time_train.pkl.gz; do
  [[ -f "$R/surrogate/data/$f" ]] || { say "LABELLING FAILED: surrogate/data/$f missing"; exit 1; }
done
say "== label done $(date): surrogate/data complete"
