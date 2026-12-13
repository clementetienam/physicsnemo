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
# Clear the GUI log panels of the given steps before a restart: marks the chain log
# (norne110.log) so the GUI shows nothing of the earlier run, and moves inference reruns
# started by hand (inference_*.log) into stale_logs/.  Nothing is deleted.
#   bash clear_logs.sh compare allsteps hm place      (steps: train metrics ccr compare allsteps truedata hm place)
cd "$(dirname "$0")"
mkdir -p stale_logs
for s in "$@"; do
  echo "== log cleared: $s ($(date))" >> norne110.log
  case "$s" in
    compare)  for f in inference_*.log; do [[ -e "$f" && "$f" != *allsteps* ]] && mv "$f" stale_logs/; done ;;
    allsteps) for f in inference_allsteps*.log; do [[ -e "$f" ]] && mv "$f" stale_logs/; done ;;
  esac
done
exit 0
