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
# The Norne steps running on this machine, one line each: "PID COMMAND [NORNE_ALL_STEPS]".
# The GUI calls it to show steps started outside the page (norne110.sh, post_train.sh).
# for p in $(pgrep -f '(extract_data|train|moe_ccr|inference|run_inverse|make_true_data)\.py'); do
# placement.ps1 added 2026-12-15: placement runs through powershell.exe, the GUI showed it as finished
# for p in $(pgrep -f '((extract_data|train|moe_ccr|inference|run_inverse|make_true_data)\.py|placement\.ps1)'); do
# the well-control adjoint check (its own build, nvrs_adj) added 2026-12-16
for p in $(pgrep -f '((extract_data|train|moe_ccr|inference|run_inverse|make_true_data)\.py|placement\.ps1|nvrs_adj/cuda/nvrs_cuda)'); do
  [[ "$p" == "$$" ]] && continue
  a=$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null) || continue
  case "$a" in *pgrep*|*torchrun*|*norne_ps.sh*|"") continue ;; esac
  e=""
  tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | grep -q '^NORNE_ALL_STEPS=1' && e=" NORNE_ALL_STEPS"
  # the out-of-time test's inference.py (oot_extrapolate.py sets NORNE_DUMP_STATES): tagged first, before the cut
  tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | grep -q '^NORNE_DUMP_STATES=' && a="oot_extrapolate.py $a"
  # placement.ps1 sits past column 200 of the powershell.exe command line: tagged first (2026-12-15)
  case "$a" in *placement.ps1*) a="placement.ps1 $a" ;; esac
  case "$a" in *nvrs_adj/cuda/nvrs_cuda*) a="adjoint_check $a" ;; esac
  echo "$p $a$e" | cut -c1-200
done
exit 0
