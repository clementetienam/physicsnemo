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
#                                          loop runs them, EKI, EnKF, EnRML, IES, IES2, RML, DGN (200 members,
#                                          6 iterations); WOPR+WWPR+WGPR, zeros removed, Norne row scaling and
#                                          Cd; best of the best chosen on NVRS-CUDA (one run per entrant's best
#                                          member), then L-BFGS (<= 100 iterations) and one NVRS run of its
#                                          result; never inside a loop; every ensemble saved
#   7. placement.ps1                       GA+EnOpt well placement on the champion, proxy only inside the search,
#                                          then ONE NVRS-CUDA run of the converged best plan
# SKIP="plot_metrics_run.py ..." leaves steps out; WAIT_FOR_DONE=1 first waits for "== norne110 done" in
# norne110.log (a pipeline already running).  Ada (GPU 1) for everything except the HM surrogate
# inference, which runs on Ada + A6000 (hm_two_gpu below).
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
# every rerun starts with a clean GUI panel for each step it will run (nothing deleted: clear_logs.sh)
_clr=""
skip plot_metrics_run.py || _clr="$_clr metrics"
skip moe_ccr.py          || _clr="$_clr ccr"
skip inference.py        || _clr="$_clr compare"
skip all_steps           || _clr="$_clr allsteps"
skip make_true_data.py   || _clr="$_clr truedata"
skip run_inverse.py      || _clr="$_clr hm"
skip placement           || _clr="$_clr place"
[[ -n "$_clr" ]] && bash clear_logs.sh $_clr
source /root/physicsnemo_venv/bin/activate
export MPLBACKEND=Agg  # no Tk: it aborts inference at exit from a worker thread
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 NVRS_GPU=1 MLFLOW_ALLOW_FILE_STORE=true PYTHONUNBUFFERED=1
export RESOPT_NVRS_HOME=/root/nvrs_build
export NORNE_VAL_FRAC=${NORNE_VAL_FRAC:-0.0909091}   # members 100-109 of 110 held out, as trained
# rule (user, 2026-12-14): the history match always assimilates the 247 report steps of the deck, up to
# step 200, and forecasts the rest (black assimilated/forecast line on the HM plots); never the 10 trained steps
export NORNE_HM_ALL_STEPS=${NORNE_HM_ALL_STEPS:-1} NORNE_HM_ASSIM_STEPS=${NORNE_HM_ASSIM_STEPS:-200}
# state networks, FNO or UFNO: one choice for pressure, one for the saturations (water, oil, gas).
# Only training reads them; inference builds what each head's arch.json records.
export NORNE_PRESSURE_MODEL=${NORNE_PRESSURE_MODEL:-UFNO} NORNE_SATURATION_MODEL=${NORNE_SATURATION_MODEL:-UFNO}
export NORNE_UFNO_HEADS=${NORNE_UFNO_HEADS:-} NORNE_MAXP_BAR=${NORNE_MAXP_BAR:-600}
# the 1-D FNO well head is loaded in the layout it was trained in (per-well or the old fixed 22-column
# head): read from the saved checkpoint, so inference, the well competition and the HM build the same head
WH=$R/surrogate/MODELS/PINO/checkpoints_peacemann/pino_peacemann_forward_model.pth
if [[ -z "${NORNE_WELL_HEAD_LAYOUT:-}" && -f "$WH" ]]; then
  export NORNE_WELL_HEAD_LAYOUT=$(python -c "import torch,sys; sd=torch.load(sys.argv[1], map_location='cuda'); print('perwell' if any(k.split('module.')[-1].startswith('inner.') for k in sd) else 'fixed')" "$WH" 2>/dev/null | tail -1)
  echo "== well head layout from the checkpoint: $NORNE_WELL_HEAD_LAYOUT"
fi
OV="custom.fno_type=PINO custom.ntrain=${NTRAIN:-110} custom.interest=No custom.enter=No custom.file_response=no custom.reset_models=No custom.model_Distributed=2"
# 2026-12-17: extra Hydra overrides for the HM (e.g. custom.INVERSE_PROBLEM.assimilation=SMC custom.INVERSE_PROBLEM.competition=No)
OV="$OV ${HM_OV:-}"
step() {  # name, command...
  local n=$1; shift
  skip "$n" && { echo "== $n skipped"; return 0; }
  echo "== $n start ($(date))"; "$@"; local rc=$?
  echo "== $n exit $rc ($(date))"
  [[ $rc -eq 0 ]] || { echo "== STOPPED at $n"; exit $rc; }
  section_page "$n"
}
# the GUI section page of a finished step (runs/norne_wf/reports/<section>.html), built here so it is ready
# when the tab is opened; a failed build is logged and never stops the chain
section_page() {
  local s=""
  case "$1" in
    plot_metrics_run.py) s=train ;; moe_ccr.py) s=ccr ;; inference.py) s=compare ;; all_steps) s=allsteps ;;
    run_inverse.py) s=hm ;; placement) s=place ;;
  esac
  [[ -z "$s" ]] && return 0
  # the Compare page shows the well rates of the 247-step run: rebuild it after that run too
  [[ "$s" == "allsteps" ]] && ( cd "$H" && python section_reports.py compare > /dev/null 2>&1 ) \
    && echo "== section page compare rebuilt with the 247-step well rates ($(date))"
  ( cd "$H" && python section_reports.py "$s" > /dev/null 2>&1 ) \
    && echo "== section page $s built: runs/norne_wf/reports/$s.html ($(date))" \
    || echo "== section page $s not built ($(date))"
}
cd "$R/surrogate/src"
step plot_metrics_run.py python plot_metrics_run.py $OV
step moe_ccr.py python moe_ccr.py $OV
step inference.py python inference.py $OV
step all_steps env NORNE_ALL_STEPS=1 NORNE_ALL_STEPS_N=${NORNE_ALL_STEPS_N:-} python inference.py $OV   # a random training member
# the true data always at the trained report steps (conversions.mat): an existing true-model NVRS run
# is read again (NORNE_TRUE_REUSE=1), otherwise NVRS-CUDA runs it once
if [[ -f "$R/surrogate/TRUE_MODEL_NVRS/FULLNORNE.UNSMRY" ]]; then
  step make_true_data.py env NORNE_TRUE_REUSE=1 python "$H/make_true_data.py"
else
  step make_true_data.py python "$H/make_true_data.py"
fi
cd "$R/surrogate/src"
# rule (2026-12-11): surrogate inference for the HM (200 members) on the Ada AND the A6000, one torchrun
# rank per GPU (the forward is sharded member-wise; NVRS-CUDA checks on rank 0, GPU 1 = Ada).
# NORNE_HM_GPUS=1 runs it on the Ada alone.  If the two-GPU run fails it is run again on the Ada.
hm_two_gpu() {
  ( export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} CUDA_VISIBLE_DEVICES=${NORNE_HM_GPUS:-0,1} NCCL_CUMEM_ENABLE=0 NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 \
           NVRS_GPU=1 TORCH_NCCL_BLOCKING_WAIT=0 TORCH_NCCL_ASYNC_ERROR_HANDLING=1
    n=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
    echo "== run_inverse.py on GPU(s) $CUDA_VISIBLE_DEVICES ($n rank(s))"
    if [[ $n -gt 1 ]]; then
      torchrun --standalone --nproc_per_node=$n run_inverse.py ${OV/custom.model_Distributed=2/custom.model_Distributed=1}
    else
      python run_inverse.py $OV
    fi ) && return 0
  echo "== run_inverse.py on two GPUs failed: again on the Ada alone ($(date))"
  python run_inverse.py $OV
}
[[ "${SKIP:-}" == *' run_inverse.py '* ]] || env -u STAGE CUDA_VISIBLE_DEVICES=1 NGPU=1 bash "$R/nvrs_wf/model_error.sh" || exit 1   # the forecast's error against NVRS-CUDA, measured once
step run_inverse.py hm_two_gpu
step placement /mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile -ExecutionPolicy Bypass \
  -File 'G:\NVIDIA\DevTech_work\physicsnemo_src\examples\reservoir_simulation\nvrs_cuda_resopt\runs\norne_wf\placement.ps1'
# echo "== post_train done ($(date)); history match: surrogate/RESULTS/HM_RESULTS/COMPETITION/competition.json, placement: runs/optimise/nvrs_check.json"
# DONE_TAG: a partial run (only HM + placement) ends with another tag, so retrain_after_chain.sh (which waits for
# "== post_train done") does not start a retrain
echo "== ${DONE_TAG:-post_train} done ($(date)); history match: surrogate/RESULTS/HM_RESULTS/COMPETITION/competition.json, placement: runs/optimise/nvrs_check.json"
