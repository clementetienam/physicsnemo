#!/usr/bin/env bash
# 2026-12-13: relabel the same 110 rocks (data/static.pkl.gz) with NVRS-CUDA and the fixed extraction
# (each run on its own ACTNUM, no resize); the run folders are kept (surrogate/RUNS)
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
# Norne, step 1 (the Norne folder's extract_data.py): 200 initial members (100 sgsim.out + 100
# NorneInitialEnsemble), each run on the corner-point FULLNORNE deck by NVRS-CUDA on the Ada only,
# 3 at a time (NVRS_SLOTS="1:3"; 6 at a time saturated the GPU, 158 s a member, no gain).  Runs on
# the A6000 at the same time halved the Ada's speed under WSL (225 s a member against 113 s alone),
# so the A6000 is not used for forwarding.  RUNS is on the Linux disk (label200.sh), so NVRS writes
# its output in place (NVRS_SCRATCH=none).
set -uo pipefail
exec > >(tee -a /mnt/g/NVIDIA/DevTech_work/physicsnemo_src/examples/reservoir_simulation/nvrs_cuda_resopt/runs/norne_wf/relabel110.log) 2>&1
R=/mnt/g/NVIDIA/DevTech_work/physicsnemo_src/examples/reservoir_simulation/nvrs_cuda_resopt
source /root/physicsnemo_venv/bin/activate
export RESOPT_NVRS_HOME=/root/nvrs_build
source "$R/scripts/nvrs_env.sh"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 NVRS_SLOTS="${NVRS_SLOTS:-1:3}" NVRS_JOBS=${NVRS_JOBS:-3} NVRS_SCRATCH=${NVRS_SCRATCH:-none}
unset NVRS_GPU
export NORNE_KEEP_RUNS=1 MLFLOW_ALLOW_FILE_STORE=true MASTER_ADDR=127.0.0.1 MASTER_PORT=12355 TRITON_JIT=0 PYTHONUNBUFFERED=1
cd "$R/surrogate/src"
nvidia-smi -L
python extract_data.py \
  custom.numerical_solver=nvrs custom.enter=No custom.interest=No custom.ntrain=110
