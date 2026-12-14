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
# workflow.sh -- the whole workflow, or any one step, from the command line.  Run it from this folder.
# The reservoir model is the one in surrogate/src/conf/DECK_CONFIG.yaml (Norne as shipped).
#
#   bash workflow.sh install          install everything (once)
#   bash workflow.sh all              every step not finished yet, in order; rerun to continue
#   bash workflow.sh <step>           one step:
#                                       label train metrics wells compare allsteps truedata hm place
#   bash workflow.sh list             which steps are finished, and the result pages
#   bash workflow.sh reset <step>     run that step again next time (no data deleted)
#   bash workflow.sh nvrs [DECK]      the simulator alone, one GPU
#   bash workflow.sh nvrs-mpi [DECK] [N]   the simulator alone, N GPUs with MPI
#
# Each step is a script in workflow/ that prints the exact command it runs (python, torchrun or
# mpirun), so it can also be run, read or copied on its own.
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; W="$R/workflow"; mkdir -p "$W/.done"
declare -A S=([label]=1_label [train]=2_train [metrics]=3_metrics [wells]=4_wells [compare]=5_compare
              [allsteps]=6_allsteps [truedata]=7_truedata [hm]=8_hm [place]=9_place)
ORDER=(label train metrics wells compare allsteps truedata hm place)
case "${1:-help}" in
  install)  bash "$W/0_install.sh" ;;
  all)      bash "$W/run_all.sh" ;;
  nvrs)     shift; bash "$W/nvrs_single_gpu.sh" "$@" ;;
  nvrs-mpi) shift; bash "$W/nvrs_multi_gpu.sh" "$@" ;;
  list|status)
    for s in "${ORDER[@]}"; do [[ -f "$W/.done/${S[$s]}" ]] && echo "  [done] $s" || echo "  [    ] $s"; done
    echo "  result pages (runs/norne_wf/reports/):"; ls -1 "$R/runs/norne_wf/reports/"*.html 2>/dev/null | sed 's/^/    /' ;;
  reset)
    shift; for s in "$@"; do rm -f "$W/.done/${S[$s]:-none}"; done; echo "will run again: $*" ;;
  help|-h|--help) sed -n '20,33p' "$0" ;;
  *)
    for s in "$@"; do [[ -n "${S[$s]:-}" ]] || { echo "unknown step: $s  (bash workflow.sh help)" >&2; exit 2; }; done
    for s in "$@"; do
      bash "$W/${S[$s]}.sh" || exit $?
      if [[ $s == train ]] && tail -n 200 "$R/runs/norne_wf/logs/train.log" | grep -q "wall-clock limit"; then
        echo "== training paused at NORNE_WALL_H: run the same command again to continue"; exit 0
      fi
      touch "$W/.done/${S[$s]}"
    done ;;
esac
