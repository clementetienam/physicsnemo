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
# 9_place.sh -- well placement on the history-matched model, then the best plan checked once in
# NVRS-CUDA (one GPU).
#
#   bash nvrs_wf/9_place.sh
#   PLACE_CHECK=1 bash nvrs_wf/9_place.sh         # the last searches' plans, NVRS-CUDA check and page only
#   PLACE_MODEL=P50 bash nvrs_wf/9_place.sh       # AUTO (best R2, default), P10, P50, P90, BEST, MEAN
STAGE=place; source "$(dirname "$0")/env.sh"
export TRAIN_MODE=${TRAIN_MODE:-$(sed -n 's/^ *training_mode: *"\{0,1\}\([a-z_]*\).*/\1/p' "$SRC/conf/DECK_CONFIG.yaml" | head -1)}
banner "well placement on the ${PLACE_MODEL:-AUTO} matched model" "$([[ "$TRAIN_MODE" == physics ]] && echo "Norne: about 10 min on four GB200" || echo "Norne: ~1 h on one Ada")"
section "matched model -> deck"
run env CUDA_VISIBLE_DEVICES=$GPU0 python "$H/hm_to_deck.py" --which "${PLACE_MODEL:-AUTO}"
section "placement"
cd "$R" && run python "$H/placement_competition.py"                 # GPU: PLACE_GPU (env.sh)
page place
