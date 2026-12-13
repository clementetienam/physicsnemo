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
# The trained PINO on the labelled 110 data exactly as training fed it (NORNE_EVAL_ONLY): closed-loop
# rollout from the true initial state, members 0-99 trained on, 100-109 held out.  Ada only.
R=/mnt/g/NVIDIA/DevTech_work/physicsnemo_src/examples/reservoir_simulation/nvrs_cuda_resopt
H=$R/runs/norne_wf
source /root/physicsnemo_venv/bin/activate
export NORNE_VAL_FRAC=0.0909091   # 10 held out: members 100-109, as norne110.sh trained
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 MLFLOW_ALLOW_FILE_STORE=true PYTHONUNBUFFERED=1
export NORNE_EVAL_ONLY=1 NORNE_EVAL_OUT=$H/well_models_110/eval110_rollout.csv
cd "$R/surrogate/src"
python train.py custom.fno_type=PINO custom.ntrain=110 custom.interest=No custom.enter=No \
  custom.file_response=no custom.reset_models=No custom.model_Distributed=1 batch_size.grid_fno=4 \
  > "$H/well_models_110/eval110.log" 2>&1
echo "== eval110 exit $? ($(date))" >> "$H/well_models_110/eval110.log"
