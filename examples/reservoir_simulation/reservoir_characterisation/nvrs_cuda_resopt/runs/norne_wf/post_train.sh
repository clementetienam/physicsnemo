#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: Clement Etienam
#
# Norne after training, every step in order (norne110.sh calls it; it can also run on its own):
#   1. plot_metrics_run.py                 training curves
#   2. moe_ccr.py                          CCR well models
#   3. inference.py                        the 10 trained report steps, one NVRS-CUDA run of a training member
#   4. inference.py, NORNE_ALL_STEPS=1     every report step of the deck (247), autoregressive, on a random
#                                          training member; report ALL_STEPS_247/.../index.html
#   5. make_true_data.py                   the true Norne model, ONE NVRS-CUDA run, its WOPR, WWPR, WGPR at the
#                                          trained report steps -> simulator_data/Flow.xlsx (skipped when
#                                          surrogate/TRUE_MODEL_NVRS already holds that run)
#   6. run_inverse.py                      history matching on the surrogate only: aREKI and ES-MDA as the Norne
#                                          loop runs them, EKI, EnKF, EnRML, IES, IES2, RML; WOPR+WWPR+WGPR, zeros
#                                          removed, Norne row scaling and Cd; best of the best and the champion
#                                          chosen on NVRS-CUDA (one run per method's best member, one per pCN /
#                                          SMC / L-BFGS result; never inside a loop); every ensemble saved
#   7. placement.ps1                       GA+EnOpt well placement on the champion, proxy only inside the search,
#                                          then ONE NVRS-CUDA run of the converged best plan
# SKIP="plot_metrics_run.py ..." leaves steps out; WAIT_FOR_DONE=1 first waits for "== norne110 done" in
# norne110.log (a pipeline already running).  Ada only (GPU 1).
set -uo pipefail
R=/mnt/g/NVIDIA/DevTech_work/physicsnemo_src/examples/reservoir_simulation/nvrs_cuda_resopt
H=$R/runs/norne_wf
L=$H/norne110.log
if [[ "${WAIT_FOR_DONE:-0}" == "1" ]]; then
  N0=$(wc -l < "$L")
  until tail -n +"$N0" "$L" | grep -aq "== norne110 done\|== STOPPED"; do sleep 60; done
  tail -n +"$N0" "$L" | grep -aq "== STOPPED" && { echo "== post_train not started: the pipeline stopped ($(date))" >> "$L"; exit 1; }
fi
exec >> "$L" 2>&1
SKIP=" ${SKIP:-} "
skip() { [[ "$SKIP" == *" $1 "* ]]; }
source /root/physicsnemo_venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 NVRS_GPU=1 MLFLOW_ALLOW_FILE_STORE=true PYTHONUNBUFFERED=1
export RESOPT_NVRS_HOME=/root/nvrs_build
export NORNE_VAL_FRAC=${NORNE_VAL_FRAC:-0.0909091}   # members 100-109 of 110 held out, as trained
export NORNE_UFNO_HEADS=${NORNE_UFNO_HEADS:-pressure,saturation,oil,gas} NORNE_MAXP_BAR=${NORNE_MAXP_BAR:-600}
OV="custom.fno_type=PINO custom.ntrain=${NTRAIN:-110} custom.interest=No custom.enter=No custom.file_response=no custom.reset_models=No custom.model_Distributed=2"
step() {  # name, command...
  local n=$1; shift
  skip "$n" && { echo "== $n skipped"; return 0; }
  echo "== $n start ($(date))"; "$@"; local rc=$?
  echo "== $n exit $rc ($(date))"
  [[ $rc -eq 0 ]] || { echo "== STOPPED at $n"; exit $rc; }
}
cd "$R/surrogate/src"
step plot_metrics_run.py python plot_metrics_run.py $OV
step moe_ccr.py python moe_ccr.py $OV
step inference.py python inference.py $OV
step all_steps env NORNE_ALL_STEPS=1 NORNE_ALL_STEPS_N=247 python inference.py $OV   # a random training member
if [[ -f "$R/surrogate/TRUE_MODEL_NVRS/FULLNORNE.UNSMRY" ]]; then
  echo "== make_true_data.py skipped: surrogate/TRUE_MODEL_NVRS holds the true-model NVRS run behind Flow.xlsx"
else
  step make_true_data.py python "$H/make_true_data.py"
fi
cd "$R/surrogate/src"
step run_inverse.py python run_inverse.py $OV
step placement /mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile -ExecutionPolicy Bypass \
  -File 'G:\NVIDIA\DevTech_work\physicsnemo_src\examples\reservoir_simulation\nvrs_cuda_resopt\runs\norne_wf\placement.ps1'
echo "== post_train done ($(date)); history match: surrogate/RESULTS/HM_RESULTS/COMPETITION/competition.json, placement: runs/optimise/nvrs_check.json"
