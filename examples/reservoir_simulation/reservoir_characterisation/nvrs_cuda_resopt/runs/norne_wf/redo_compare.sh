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
# Redo the forward comparisons with the norne_compare-style field panels: the 10-step test
# (inference.py) and the all-steps stress test (NORNE_ALL_STEPS=1), on the same members as
# post_train.sh's run (MEMBER10, MEMBERALL), with post_train.sh's environment, then rebuild
# the GUI's section pages.  Log: runs/norne_wf/redo_compare.log
set -uo pipefail
H=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
R=$(cd "$H/../.." && pwd)
source /root/physicsnemo_venv/bin/activate
export MPLBACKEND=Agg  # no Tk: it aborts inference at exit from a worker thread
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 NVRS_GPU=1 MLFLOW_ALLOW_FILE_STORE=true PYTHONUNBUFFERED=1
export RESOPT_NVRS_HOME=/root/nvrs_build
export NORNE_VAL_FRAC=${NORNE_VAL_FRAC:-0.0909091}
export NORNE_UFNO_HEADS=${NORNE_UFNO_HEADS:-} NORNE_MAXP_BAR=${NORNE_MAXP_BAR:-600}
OV="custom.fno_type=PINO custom.ntrain=${NTRAIN:-110} custom.interest=No custom.enter=No custom.file_response=no custom.reset_models=No custom.model_Distributed=2"
cd "$R/surrogate/src" || exit 1
echo "== compare (10 steps) start ($(date))"
[[ -n "${ONLYALL:-}" ]] || { NORNE_INFER_MEMBER=${MEMBER10:-21} python inference.py $OV; echo "== compare exit $? ($(date))"; }
echo "== allsteps start ($(date))"
[[ -n "${ONLY10:-}" ]] || NORNE_INFER_MEMBER=${MEMBERALL:-46} NORNE_ALL_STEPS=1 NORNE_ALL_STEPS_N=${NORNE_ALL_STEPS_N:-} python inference.py $OV; echo "== allsteps exit $? ($(date))"
cd "$H" && python section_reports.py compare && python section_reports.py allsteps
echo "== redo_compare done ($(date))"
