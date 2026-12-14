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
#   bash workflow/2_train.sh                       # all GPUs (torchrun)
#   NGPU=1 bash workflow/2_train.sh                # one GPU (still torchrun, one process)
#   NORNE_WALL_H=3.6 bash workflow/2_train.sh      # 4-hour sessions: stop cleanly before 3.6 h
#
# It always resumes from the last checkpoint (saved every 5 epochs and when it stops), so running it
# again in the next session continues the same training.  To start from scratch, move
# surrogate/MODELS/PINO aside first.
STAGE=train; source "$(dirname "$0")/env.sh"
export NORNE_MAX_STEPS=${NORNE_MAX_STEPS:-300} NORNE_PATIENCE=50 NORNE_MIN_DELTA=0.01
export NORNE_CKPT_EVERY=5 NORNE_LOG_EVERY=1 NORNE_WALL_H=${NORNE_WALL_H:-0}
banner "surrogate training, DDP over $NGPU GPU(s), up to $NORNE_MAX_STEPS epochs, wall limit ${NORNE_WALL_H} h (0 = none)" \
       "Norne: ~175 s per epoch on one Ada; divide by the GPU count"
section "train"
cd "$SRC"
run torchrun --standalone --nproc_per_node=$NGPU \
    train.py $ARGS custom.model_Distributed=1 batch_size.grid_fno=4
say "== train finished or paused $(date)"
page train
