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
# norne.sh -- the Norne workflow from the command line, on any Linux machine or container
# (x86_64 or aarch64 / GB200).  Run it from nvrs_cuda_resopt/:
#
#   bash norne.sh list                 the steps, in order, and which are finished
#   bash norne.sh <step> [<step> ...]  run those steps (finished or not)
#   bash norne.sh all                  every step not finished yet, in order (resumes across sessions)
#   bash norne.sh reset [<step> ...]   forget that steps finished (no data is deleted)
#
# Steps: label train metrics wells compare allsteps truedata hm place
# Settings are environment variables (README.md, "The Norne workflow from the command line").
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"          # nvrs_cuda_resopt
H="$R/runs/norne_wf"
SRC="$R/surrogate/src"
STATE="$H/.norne_done"; mkdir -p "$STATE" "$H/logs"
STEPS=(label train metrics wells compare allsteps truedata hm place)

say() { echo "== $* ($(date '+%F %T'))"; }

# ── environment ────────────────────────────────────────────────────────────────
if [[ -n "${VENV:-}" ]]; then source "$VENV/bin/activate"
elif [[ -x "$R/.venv/bin/python" ]]; then source "$R/.venv/bin/activate"; fi   # install.sh's venv, else the container's python
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: no GPU visible" >&2; exit 1; }
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((NGPU - 1)))}
export MLFLOW_ALLOW_FILE_STORE=true PYTHONUNBUFFERED=1 MPLBACKEND=Agg
NTRAIN=${NTRAIN:-110}
export NORNE_VAL_FRAC=${NORNE_VAL_FRAC:-0.0909091}                 # 10 of 110 members held out (100-109)
export NORNE_HM_ALL_STEPS=${NORNE_HM_ALL_STEPS:-1} NORNE_HM_ASSIM_STEPS=${NORNE_HM_ASSIM_STEPS:-200}
export NORNE_PRESSURE_MODEL=${NORNE_PRESSURE_MODEL:-UFNO} NORNE_SATURATION_MODEL=${NORNE_SATURATION_MODEL:-UFNO}
export NORNE_MAXP_BAR=${NORNE_MAXP_BAR:-600}
# NVRS-CUDA: built by ./install.sh nvrs under $RESOPT_HOME/nvrs (RESOPT_NVRS_HOME points elsewhere)
source "$R/scripts/nvrs_env.sh" > /dev/null 2>&1 || true
export NVRS_GPU=${NVRS_GPU:-0}
OV="custom.fno_type=PINO custom.ntrain=$NTRAIN custom.interest=No custom.enter=No custom.file_response=no custom.reset_models=No"
OV1="$OV custom.model_Distributed=2"                                 # one process
OVD="$OV custom.model_Distributed=1"                                 # torchrun (DDP)

# the well head is loaded in the layout it was trained in (per-well or fixed), read from the checkpoint
wh_layout() {
  local WH=$R/surrogate/MODELS/PINO/checkpoints_peacemann/pino_peacemann_forward_model.pth
  if [[ -z "${NORNE_WELL_HEAD_LAYOUT:-}" && -f "$WH" ]]; then
    NORNE_WELL_HEAD_LAYOUT=$(python -c "import torch,sys; sd=torch.load(sys.argv[1], map_location='cpu'); print('perwell' if any(k.split('module.')[-1].startswith('inner.') for k in sd) else 'fixed')" "$WH" 2>/dev/null | tail -1)
    export NORNE_WELL_HEAD_LAYOUT
  fi
}

page() { ( cd "$H" && python section_reports.py "$1" > /dev/null 2>&1 ) && say "page runs/norne_wf/reports/$1.html" || true; }

# ── the steps ──────────────────────────────────────────────────────────────────
step_label() {     # NVRS-CUDA labels NTRAIN members, 3 runs per GPU at a time
  local slots=""; for g in $(echo "$CUDA_VISIBLE_DEVICES" | tr ',' ' '); do slots="$slots $g:${NVRS_PER_GPU:-3}"; done
  [[ -x "${NVRS_CUDA_DIR:-}/nvrs_cuda" ]] || { echo "nvrs_cuda not built: ./install.sh nvrs" >&2; return 1; }
  ( cd "$SRC" && unset NVRS_GPU && NVRS_SLOTS="${NVRS_SLOTS:-${slots# }}" NVRS_JOBS=${NVRS_JOBS:-$((NGPU * ${NVRS_PER_GPU:-3}))} \
      NORNE_KEEP_RUNS=${NORNE_KEEP_RUNS:-val} MASTER_ADDR=127.0.0.1 MASTER_PORT=${MASTER_PORT:-12355} \
      python extract_data.py custom.numerical_solver=nvrs custom.enter=No custom.interest=Yes custom.ntrain=$NTRAIN ) || return 1
  for f in conversions.mat data_train.pkl.gz data_test.pkl.gz static.pkl.gz time_train.pkl.gz; do
    [[ -f "$R/surrogate/data/$f" ]] || { echo "labelling incomplete: surrogate/data/$f missing" >&2; return 1; }
  done
}
step_train() {     # DDP over every visible GPU; saves and stops before NORNE_WALL_H, resumes on the next call
  export NORNE_MAX_STEPS=${NORNE_MAX_STEPS:-300} NORNE_PATIENCE=${NORNE_PATIENCE:-50} NORNE_MIN_DELTA=${NORNE_MIN_DELTA:-0.01}
  export NORNE_CKPT_EVERY=${NORNE_CKPT_EVERY:-5} NORNE_LOG_EVERY=1 NORNE_TIME_BUDGET_H=${NORNE_TIME_BUDGET_H:-0}
  export NORNE_WALL_H=${NORNE_WALL_H:-0}
  ( cd "$SRC" && torchrun --standalone --nproc_per_node=$NGPU train.py $OVD batch_size.grid_fno=${BATCH_PER_GPU:-4} ) || return 1
  # stopped for the wall clock: not finished, the next "train" or "all" resumes from the checkpoint
  if tail -n 200 "$H/logs/train.log" | grep -q "wall-clock limit"; then return 3; fi
}
step_metrics()  { wh_layout; ( cd "$SRC" && python plot_metrics_run.py $OV1 ); }
step_wells()    { wh_layout; ( cd "$SRC" && python moe_ccr.py $OV1 ); }
step_compare()  { wh_layout; ( cd "$SRC" && python inference.py $OV1 ); }
step_allsteps() { wh_layout; ( cd "$SRC" && NORNE_ALL_STEPS=1 python inference.py $OV1 ) && page compare; }
step_truedata() {
  if [[ -f "$R/surrogate/TRUE_MODEL_NVRS/FULLNORNE.UNSMRY" ]]; then NORNE_TRUE_REUSE=1 python "$H/make_true_data.py"
  else python "$H/make_true_data.py"; fi
}
step_hm() {        # surrogate-only history matching; the forward is sharded over the GPUs (DDP)
  wh_layout
  if [[ $NGPU -gt 1 ]]; then
    ( cd "$SRC" && OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} torchrun --standalone --nproc_per_node=$NGPU run_inverse.py $OVD )
  else
    ( cd "$SRC" && python run_inverse.py $OV1 )
  fi
}
step_place() {     # well placement on the history-matched model, then one NVRS-CUDA check of the best plan
  wh_layout
  python "$H/hm_to_deck.py" --which "${PLACE_MODEL:-AUTO}" && ( cd "$R" && python "$H/placement_competition.py" )
}
declare -A PAGE=([train]=train [metrics]=train [wells]=ccr [compare]=compare [allsteps]=allsteps [hm]=hm [place]=place)

run_step() {
  local s=$1 rc
  say "$s start"
  "step_$s" 2>&1 | tee -a "$H/logs/$s.log"; rc=${PIPESTATUS[0]}
  if [[ $rc -eq 0 ]]; then
    touch "$STATE/$s"; say "$s done"; [[ -n "${PAGE[$s]:-}" ]] && page "${PAGE[$s]}"
  elif [[ $rc -eq 3 ]]; then
    say "$s paused at the wall-clock limit: run the same command again to resume"
  else
    say "$s FAILED (exit $rc): log runs/norne_wf/logs/$s.log"
  fi
  return $rc
}

case "${1:-list}" in
  list|status)
    for s in "${STEPS[@]}"; do [[ -f "$STATE/$s" ]] && echo "  [done] $s" || echo "  [    ] $s"; done ;;
  reset)
    shift; if [[ $# -eq 0 ]]; then rm -f "$STATE"/*; else for s in "$@"; do rm -f "$STATE/$s"; done; fi
    echo "step markers cleared (no data deleted)" ;;
  all)
    say "norne.sh all on $NGPU GPU(s): $CUDA_VISIBLE_DEVICES"
    for s in "${STEPS[@]}"; do
      [[ -f "$STATE/$s" ]] && { echo "  [done] $s"; continue; }
      [[ "$s" == label && "${SKIP_LABEL:-0}" == 1 ]] && { echo "  [skip] label (SKIP_LABEL=1)"; continue; }
      run_step "$s" || exit $?
    done
    say "workflow finished: pages in runs/norne_wf/reports/" ;;
  *)
    for s in "$@"; do
      [[ " ${STEPS[*]} " == *" $s "* ]] || { echo "unknown step: $s (bash norne.sh list)" >&2; exit 2; }
    done
    for s in "$@"; do run_step "$s" || exit $?; done ;;
esac
