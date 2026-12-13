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
# Norne, 110 members with the NVRS-CUDA build that has the capillary transition-zone fix:
#   1. label 110 members (Ada, 3 at a time); the 10 held-out members' NVRS runs are kept in val_runs
#   2. train.py (PINO), DDP on A6000 + Ada, 100 training members and 10 held out, at most 300 epochs
#   3. post_train.sh: curves, CCR well models, inference (10 and 247 steps), true data, the history-
#      matching competition and well placement (Ada only)
# The previous 200-member data and models are moved aside first, never deleted.
set -uo pipefail
R=/mnt/g/NVIDIA/DevTech_work/physicsnemo_src/examples/reservoir_simulation/nvrs_cuda_resopt
H=$R/runs/norne_wf
exec > >(tee -a "$H/norne110.log") 2>&1
NTRAIN=110
export NORNE_VAL_FRAC=0.0909091   # round(0.0909091 x 110) = 10 held out: members 100-109
STAMP=$(date +%Y%m%d_%H%M)

if [[ "${SKIP_LABEL:-0}" != "1" ]]; then
  echo "== keep the 200-member data and models aside ($(date))"
  B=$H/before_norne110_$STAMP; mkdir -p "$B/data" "$B/MODELS"
  for f in "$R"/surrogate/data/*; do [[ -e "$f" ]] && mv "$f" "$B/data/"; done
  # time_train.pkl.gz: extract_data.py writes it at the newly drawn report steps (no copy of the old one)
  for f in PINO LSTM RATE_PROXY learned_loss_weights.pt; do
    [[ -e "$R/surrogate/MODELS/$f" ]] && mv "$R/surrogate/MODELS/$f" "$B/MODELS/"
  done
  # rule (2026-12-11): a new retrain starts clean.  The GUI pages and their images and the MLflow runs
  # are deleted; the CCR machines, well-model results and HM results (every ensemble) are archived in $B.
  echo "== clean start: GUI reports, images, MLflow deleted; well models and HM results archived in $B ($(date))"
  rm -rf "$H/reports"/*.html "$H/reports/_fig" "$R/surrogate/src/mlruns" "$R/surrogate/RESULTS/FORWARD_RESULTS"
  for f in ML_MACHINE ML_MACHINE_gp ML_MACHINE_rock_gp ML_MACHINE_rock_xgb; do
    [[ -e "$R/surrogate/$f" ]] && mv "$R/surrogate/$f" "$B/"
  done
  [[ -e "$H/well_models_110" ]] && mv "$H/well_models_110" "$B/"
  [[ -e "$R/surrogate/RESULTS/HM_RESULTS" ]] && mv "$R/surrogate/RESULTS/HM_RESULTS" "$B/"
  rm -rf "$H/val_runs"
  LRUNS=/root/norne_runs/RUNS
  rm -rf "$R/surrogate/RUNS" "$LRUNS"; mkdir -p "$LRUNS"; ln -s "$LRUNS" "$R/surrogate/RUNS"
  echo "== label $NTRAIN members, NVRS-CUDA $(readlink -f /root/nvrs_build) ($(date))"
  # NORNE_KEEP_RUNS=val NTRAIN=$NTRAIN LABEL_LOG=label110.log bash "$H/label.sh"
  NORNE_KEEP_RUNS=${NORNE_KEEP_RUNS:-val} NTRAIN=$NTRAIN LABEL_LOG=label110.log bash "$H/label.sh"  # held-out runs only (val_runs): the rest are heavy
  for f in conversions.mat data_train.pkl.gz data_test.pkl.gz data_train_peaceman.pkl.gz data_test_peaceman.pkl.gz static.pkl.gz time_train.pkl.gz; do
    [[ -f "$R/surrogate/data/$f" ]] || { echo "LABELLING FAILED: surrogate/data/$f missing"; exit 1; }
  done
  echo "== labelling finished ($(date)); held-out runs: $(ls $H/val_runs 2>/dev/null | tr '\n' ' ')"
fi

source /root/physicsnemo_venv/bin/activate
cd "$R/surrogate/src"
if [[ "${SKIP_TRAIN:-0}" != "1" ]]; then
  rm -f "$R/surrogate/MODELS/learned_loss_weights.pt"
  (
    # rule (2026-12-11): train on the Ada alone (NORNE_SINGLE_GPU=0 brings back DDP on A6000 + Ada)
    if [[ "${NORNE_SINGLE_GPU:-1}" == "1" ]]; then GPUS=1; NPROC=1; else GPUS=0,1; NPROC=2; fi
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPUS MLFLOW_ALLOW_FILE_STORE=true PYTHONUNBUFFERED=1
    export NCCL_CUMEM_ENABLE=0 NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1
    export NORNE_TIME_BUDGET_H=0 NORNE_CKPT_EVERY=25 NORNE_LOG_EVERY=1
    export NORNE_MAX_STEPS=300 NORNE_PATIENCE=${NORNE_PATIENCE:-50} NORNE_MIN_DELTA=${NORNE_MIN_DELTA:-0.01}
    echo "== train: GPU(s) $GPUS ($NPROC process(es)), $NTRAIN members (100 train, 10 held out), max 300 epochs ($(date))"
    torchrun --standalone --nproc_per_node=$NPROC train.py custom.fno_type=PINO custom.ntrain=$NTRAIN \
      custom.interest=No custom.enter=No custom.file_response=no custom.reset_models=No \
      custom.model_Distributed=1 batch_size.grid_fno=4
  )
  rc=$?
  echo "== train exit $rc ($(date))"
  [[ $rc -eq 0 ]] || { echo "== STOPPED at training"; exit $rc; }
fi

# everything after training, in order (post_train.sh): curves, CCR well models, inference (10 steps and all
# 247), the true data from the true Norne model, the history-matching competition, well placement
echo "== norne110 training stage done ($(date)); post_train.sh next"
NTRAIN=$NTRAIN bash "$H/post_train.sh"
rc=$?
[[ $rc -eq 0 ]] || { echo "== STOPPED in post_train.sh"; exit $rc; }
echo "== norne110 done ($(date))"
