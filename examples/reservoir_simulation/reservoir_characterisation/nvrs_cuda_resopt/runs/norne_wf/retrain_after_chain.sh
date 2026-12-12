#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: Clement Etienam
#
# Waits for the running post_train.sh to finish ("== post_train done" in norne110.log), then retrains the
# whole surrogate (U-FNO states + the per-well 1-D FNO well head, one AR pipeline) on the labelled 110
# members and runs everything after it again (norne110.sh SKIP_LABEL=1).  The finished run's models, CCR
# machines, well-model results, HM results, placement runs, GUI pages and MLflow runs are moved aside first
# into before_perwell_retrain_<stamp>, never deleted.  Nothing starts if the running chain stops.
set -uo pipefail
R=/mnt/g/NVIDIA/DevTech_work/physicsnemo_src/examples/reservoir_simulation/nvrs_cuda_resopt
H=$R/runs/norne_wf
L=$H/norne110.log
N0=$(wc -l < "$L")
until tail -n +"$N0" "$L" | grep -aq "== post_train done\|== STOPPED"; do sleep 120; done
if tail -n +"$N0" "$L" | grep -aq "== STOPPED"; then
  echo "== per-well retrain not started: the running chain stopped ($(date))" >> "$L"; exit 1
fi
sleep 60
B=$H/before_perwell_retrain_$(date +%Y%m%d_%H%M); mkdir -p "$B/MODELS" "$B/reports"
for f in PINO LSTM RATE_PROXY PERWELL learned_loss_weights.pt; do
  [[ -e "$R/surrogate/MODELS/$f" ]] && mv "$R/surrogate/MODELS/$f" "$B/MODELS/"
done
for f in ML_MACHINE ML_MACHINE_gp ML_MACHINE_rock_gp ML_MACHINE_rock_xgb; do
  [[ -e "$R/surrogate/$f" ]] && mv "$R/surrogate/$f" "$B/"
done
[[ -e "$R/surrogate/src/mlruns" ]] && mv "$R/surrogate/src/mlruns" "$B/mlruns"
[[ -e "$H/well_models_110" ]] && mv "$H/well_models_110" "$B/"
[[ -e "$R/surrogate/RESULTS/HM_RESULTS" ]] && mv "$R/surrogate/RESULTS/HM_RESULTS" "$B/"
for d in "$R"/runs/optimise "$R"/runs/optimise_perwell "$R"/runs/optimise_crm; do
  [[ -e "$d" ]] && mv "$d" "$B/"
done
for f in "$H"/reports/*.html "$H/reports/_fig"; do [[ -e "$f" ]] && mv "$f" "$B/reports/"; done
echo "== per-well retrain: the finished run moved aside to $B; norne110.sh SKIP_LABEL=1 next ($(date))" >> "$L"
SKIP_LABEL=1 NORNE_WELL_HEAD_LAYOUT=perwell bash "$H/norne110.sh"
