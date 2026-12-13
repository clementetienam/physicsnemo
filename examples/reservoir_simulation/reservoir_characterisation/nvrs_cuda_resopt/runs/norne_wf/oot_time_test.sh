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
# Out-of-time-step-distribution stress test.
# The surrogate was trained on report steps up to day 3312 (1 Dec 2006). This copies the deck to
# simulator_data_oot (the original FULLNORNE.DATA and NORPT_NOKH.SCH are never touched), adds 11 report
# steps from 1 Jan 2007 to 4 Nov 2007 (day 3650, the placement horizon) with the last well controls
# held, then runs the all-steps compare on it: NVRS-CUDA vs the surrogate over every step, the last 11
# outside the time range the surrogate ever saw. Report: COMPARE_RESULTS/<model>/ALL_STEPS_258.
set -u
R=$(cd "$(dirname "$0")/../.." && pwd)
SRC=$R/surrogate/simulator_data
OOT=$R/surrogate/simulator_data_oot
rm -rf "$OOT" && mkdir -p "$OOT"
for f in "$SRC"/*; do
  case "$(basename "$f")" in Flow_before_*|*.RSM|*.UNRST|*.SMSPEC|*.UNSMRY) continue;; esac
  cp -r "$f" "$OOT"/
done
python3 - "$OOT/NORPT_NOKH.SCH" <<'PY'
import sys
p = sys.argv[1]
s = open(p, newline="").read()
nl = "\r\n" if "\r\n" in s else "\n"
i = s.rstrip().rfind("END")
assert i > 0 and s[i:].strip() == "END", "schedule does not end with END"
dates = ["1 'JAN' 2007", "1 'FEB' 2007", "1 'MAR' 2007", "1 'APR' 2007", "1 'MAY' 2007", "1 'JUN' 2007",
         "1 'JUL' 2007", "1 'AUG' 2007", "1 'SEP' 2007", "1 'OCT' 2007", "4 'NOV' 2007"]
add = nl.join(["-- out-of-time stress test: 11 report steps past day 3312, last controls held", ""] +
              [f"DATES{nl} {d} /{nl}/{nl}" for d in dates])
open(p, "w", newline="").write(s[:i] + add + nl + "END" + nl)
print("schedule extended:", len(dates), "steps to 4 NOV 2007 (day 3650)")
PY
cd "$R/surrogate/src" || exit 1
export MPLBACKEND=Agg CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 NVRS_GPU=1 MLFLOW_ALLOW_FILE_STORE=true \
       RESOPT_NVRS_HOME=/root/nvrs_build NORNE_VAL_FRAC=0.0909091 NORNE_WELL_HEAD_LAYOUT=fixed NORNE_INFER_MEMBER=${MEMBER:-9}
export NORNE_ALL_STEPS=1 NORNE_ALL_STEPS_N=258
# NVRS-CUDA's Norne template ends the run at TEND 3312: run it to day 3650 (appended; the template's own line stays)
export NVRS_EXTRA="TEND      3650"
# one NVRS-CUDA reference for all modes: the first mode saves its output, the others copy it in
export NORNE_SAVE_REF_DIR=$OOT/ref_run NORNE_REUSE_REF_DIR=$OOT/ref_run
# pressure / saturation maps at the 10 trained steps and the 11 steps past day 3312 (21, not 258: RAM);
# R2/L2 are still computed at every step
export NORNE_COMPARE_PLOT_STEPS=1,20,26,49,94,110,147,195,225,247,248,249,250,251,252,253,254,255,256,257,258
C=../RESULTS/FORWARD_RESULTS/RESULTS/COMPARE_RESULTS
# run 1: as trained, time past day 3312 fed as it is (extrapolation)
# run 2: the 11 forecast steps shifted back 340 days into the trained time range (NORNE_T_SHIFT_AFTER_DAYS)
# run 3 (2026-12-13): restart at day 3312, the last trained step: its states are T = 0 of a forward run with
# anchors past it (>= 60 days apart) and the restart clock t - 3312 (inference.py / ccr_utils NORNE_OOT_RESTART_DAY)
# for mode in no_shift shift340; do
for mode in ${OOT_MODES:-restart_hold no_shift}; do
  unset NORNE_T_SHIFT_DAYS NORNE_T_SHIFT_AFTER_DAYS NORNE_OOT_RESTART_DAY
  if [[ $mode == shift340 ]]; then export NORNE_T_SHIFT_DAYS=340 NORNE_T_SHIFT_AFTER_DAYS=3312; fi
  # restart (clock t - 3312), restart_hold (time input held at 3312), restart_abs (true day): anchors past 3312 in all
  if [[ $mode == restart* ]]; then export NORNE_OOT_RESTART_DAY=3312 NORNE_OOT_DT_MIN=60; fi
  case $mode in restart) export NORNE_OOT_CLOCK=restart;; restart_hold) export NORNE_OOT_CLOCK=hold;;
                restart_abs) export NORNE_OOT_CLOCK=absolute;; esac
  echo "== out-of-time stress test, $mode ($(date))"
  python inference.py custom.fno_type=PINO custom.ntrain=${NTRAIN:-110} custom.interest=No custom.enter=No \
    custom.file_response=no custom.reset_models=No custom.model_Distributed=2 \
    custom.file_location=../simulator_data_oot custom.DECK=../simulator_data_oot/FULLNORNE.DATA
  echo "== $mode exit $?"
  for d in $C/*/ALL_STEPS_258; do [[ -d $d ]] && rm -rf "${d}_OOT_$mode" && mv "$d" "${d}_OOT_$mode"; done
done
ls -d $C/*/ALL_STEPS_258_OOT_* 2>/dev/null
