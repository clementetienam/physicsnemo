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
# 2_train.sh -- train the surrogate (pressure, water, oil, gas networks with the physics loss, and
# the well head) on every visible GPU with DDP.
#
#   bash nvrs_wf.sh train                          # every GPU on the node (torchrun, DDP)
#   bash nvrs_wf.sh train --gpus 1                 # one GPU (plain python, no torchrun)
#   bash nvrs_wf.sh train --gpus 2                 # two GPUs (torchrun, DDP)
#   TRAIN_MODE=data bash nvrs_wf.sh train         # simulator runs only, no physics loss
#   TRAIN_MODE=physics bash nvrs_wf.sh train      # the equations alone, no simulator runs (up to 4 GPUs)
#   NORNE_WALL_H=3.6 bash nvrs_wf/2_train.sh      # 4-hour sessions: stop cleanly before 3.6 h
#
# It always resumes from the last checkpoint (saved every 5 epochs and when it stops), so running it
# again in the next session continues the same training.  To start from scratch, move
# surrogate/MODELS/PINO aside first.
STAGE=train; source "$(dirname "$0")/env.sh"
export NORNE_MAX_STEPS=${NORNE_MAX_STEPS:-300} NORNE_PATIENCE=50 NORNE_MIN_DELTA=0.01
export NORNE_TRAIN_SEED=${NORNE_TRAIN_SEED:-1}                          # starting weights and batch order; another number: another start
export NORNE_CKPT_EVERY=5 NORNE_LOG_EVERY=1 NORNE_WALL_H=${NORNE_WALL_H:-0}
MODE=${TRAIN_MODE:-$(sed -n 's/^ *training_mode: *"\{0,1\}\([a-z_]*\).*/\1/p' "$SRC/conf/DECK_CONFIG.yaml" | head -1)}
if [[ "$MODE" == physics ]]; then
  banner "training on the equations alone, no simulator runs" \
         "$([[ "$NORNE_WALL_H" == 0 ]] && echo "no time limit" || echo "pauses after $NORNE_WALL_H h")"
else
banner "surrogate training on $NGPU GPU(s) ($([[ $NGPU -gt 1 ]] && echo torchrun DDP || echo single GPU)), up to $NORNE_MAX_STEPS epochs, wall limit ${NORNE_WALL_H} h (0 = none)" \
       "Norne: ~175 s per epoch on one Ada; divide by the GPU count"
fi
if [[ "$MODE" == physics ]]; then      # the equations alone: no simulator runs, one rock of a batch of four per GPU, forecast and page included
  section "storage"
  storage_setup
  _po="$R/surrogate/MODELS/PHYSICS_ONLY"; mkdir -p "$_po"; _po=$(cd "$_po" && pwd -P)
  _gb=24; ls "$_po"/checkpoints/*/last.pth > /dev/null 2>&1 && _gb=12   # four stages of 2.4 GB, and a checkpoint with its optimiser
  need_gb "$_po" $_gb "the label-free networks"
  [[ "$_po" == /tmp/* ]] && say "  WARNING     : $_po is emptied when this session ends; a permanent disk keeps the training"
  cd "$SRC"
  export TRAIN_MODE=physics NGPU
  printf '  $ %s\n' "TRAIN_MODE=physics NGPU=$NGPU python train.py $ARGS custom.model_Distributed=2" >> "$LOG"
  python train.py $ARGS custom.model_Distributed=2 2>&1 | tee -a "$LOG"; [[ ${PIPESTATUS[0]} == 0 ]] || exit 1
  _last=$(python -c "import yaml; c = yaml.safe_load(open('conf/DECK_CONFIG.yaml', encoding='utf-8'))['custom']['physics_only']; print(c['folder'] + '/checkpoints/' + list(c['stages'])[-1])")
  if [[ -f "$_last/finished" ]]; then                                 # the last stage of the yaml
    printf '  $ %s\n' "TRAIN_MODE=physics python inference.py $ARGS custom.model_Distributed=2" >> "$LOG"
    CUDA_VISIBLE_DEVICES=$GPU0 python inference.py $ARGS custom.model_Distributed=2 2>&1 | tee -a "$LOG"; [[ ${PIPESTATUS[0]} == 0 ]] || exit 1
  fi
  say "== train finished or paused $(date)"
  say "   Next, in the same mode:  TRAIN_MODE=physics bash nvrs_wf.sh compare allsteps truedata hm place"
  say "   (no wells stage: the rates come from the equations; history matching may be slow, it says how long first)"
  exit 0
fi
export TRAIN_MODE=${MODE:-data_physics}
section "storage"
storage_setup
[[ -s "$R/surrogate/data/data_train.pkl.gz" && -s "$R/surrogate/data/data_train_peaceman.pkl.gz" && -s "$R/surrogate/data/conversions.mat" ]] || {
  say "STOPPED: no training data in surrogate/data (never made, or on a /tmp that was emptied)."
  say "  Make them first:  bash nvrs_wf.sh label train"; exit 1; }
mkdir -p "$R/surrogate/MODELS/PINO"
_gb=12; ls "$R"/surrogate/MODELS/PINO/checkpoints_*/*.pt* > /dev/null 2>&1 && _gb=3   # the networks: ~10 GB
need_gb "$(cd "$R/surrogate/MODELS/PINO" && pwd -P)" $_gb "the trained networks"
_real=$(cd "$R/surrogate/MODELS/PINO" && pwd -P)
if [[ "$_real" == /tmp/* || "$_real" == "${TMPDIR:-/tmp}"/* ]]; then
  say "  WARNING     : the checkpoints are in $_real, which is emptied when this session ends."
  say "                A paused training would then start again from epoch 1. To resume in another"
  say "                session, set NVRS_WORK to a permanent disk, or copy that folder before the end."
fi
section "train"
if ! ls "$R"/surrogate/MODELS/PINO/checkpoints_*/*.pt* > /dev/null 2>&1; then
  say "  no checkpoint: a fresh start (learned loss weights reset)"
  rm -f "$R/surrogate/MODELS/learned_loss_weights.pt"
fi
# enter=Yes loads the saved checkpoints (networks, optimisers, learning rate, epoch); with none it starts at epoch 1
ARGS=${ARGS/custom.enter=No/custom.enter=Yes}
cd "$SRC"
if [[ $NGPU -gt 1 ]]; then
  run torchrun --standalone --nproc_per_node=$NGPU \
      train.py $ARGS custom.model_Distributed=1 batch_size.grid_fno=4
else
  run env CUDA_VISIBLE_DEVICES=$GPU0 python train.py $ARGS custom.model_Distributed=2 batch_size.grid_fno=4
fi
say "== train finished or paused $(date)"
page train
