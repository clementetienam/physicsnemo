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
# env.sh -- sourced by every stage script (not run on its own).  It sets the GPUs, the Python
# environment, NVRS-CUDA and MPI, and three helpers:
#   say  "text"          print and append to the stage log
#   section "name"       a "-- name ------" divider
#   run  cmd args ...    print the exact command, then run it, output to the screen and the log
set -eo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"           # nvrs_cuda_resopt
SRC="$R/surrogate/src"; H="$R/runs/norne_wf"; mkdir -p "$H/logs"
LOG="$H/logs/${STAGE:-stage}.log"
case "${STAGE:-}" in train|compare|allsteps|truedata|hm|place) source "$R/nvrs_wf/mode.sh"; check_mode "$STAGE" || exit 2 ;; esac
say()     { printf '%s\n' "$*" | tee -a "$LOG"; }
section() { say ""; say "-- $* $(printf '%*s' $((70 - ${#1})) '' | tr ' ' '-')"; }
run()     { say "  \$ $*"; "$@" 2>&1 | tee -a "$LOG"; return "${PIPESTATUS[0]}"; }

[[ -f "$R/.venv/bin/activate" ]] && source "$R/.venv/bin/activate"   # made by ./install.sh
if ! command -v python > /dev/null && command -v python3 > /dev/null; then   # images with python3 only
  mkdir -p "$R/.resopt/bin" && ln -sf "$(command -v python3)" "$R/.resopt/bin/python" && export PATH="$R/.resopt/bin:$PATH"
fi
source "$R/scripts/nvrs_env.sh" > /dev/null 2>&1 || true            # NVRS_CUDA_DIR, MPI, solver libraries
# On a Slurm node PhysicsNeMo would read SLURM_PROCID and wait for the other tasks of the job, which
# never come: these stages are one process, or start their own processes with torchrun.
unset SLURM_PROCID
# torch.compile builds a small helper with $CC; the HPC SDK's nvc refuses its flags, and the physics loss
# would then run uncompiled (same numbers, slower)
if command -v gcc > /dev/null; then export CC=gcc; command -v g++ > /dev/null && export CXX=g++; fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID MLFLOW_ALLOW_FILE_STORE=true PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export PYTHONPATH="$R:${PYTHONPATH:-}"                            # the resopt package, as startup.sh does
NODE_GPUS=$(nvidia-smi -L | wc -l)
NGPU=${NGPU:-$NODE_GPUS}                                            # GPUs to use (--gpus N; default: every GPU on the node)
(( NGPU >= 1 && NGPU <= NODE_GPUS )) || { echo "asked for $NGPU GPU(s); this node has $NODE_GPUS" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((NGPU - 1)))}
GPU0=${CUDA_VISIBLE_DEVICES%%,*}                                     # the GPU single-GPU stages use
export NVRS_GPU=${NVRS_GPU:-$GPU0}                                   # NVRS-CUDA checks (true data, HM champions); code default is GPU 1
# the label-free forecast of placement shares each population of plans over the visible GPUs of one model: a plan's value shifts a
# little between GPU models, which would decide between close plans
export PLACE_GPUS=${PLACE_GPUS:-$(nvidia-smi --query-gpu=index,name --format=csv,noheader | awk -F', *' -v vis=",$CUDA_VISIBLE_DEVICES," -v one="${PLACE_GPU:-$GPU0}" \
    -v alone="${PLACE_GPU:+1}" '{n[$1]=$2; o[NR]=$1} END {if (alone) {print one; exit} for (k=1;k<=NR;k++) if (index(vis, ","o[k]",") && n[o[k]]==n[one]) s=s (s==""?"":",") o[k]; print s==""?one:s}')}
export PLACE_GPU=${PLACE_GPU:-$GPU0}                                 # placement services and its NVRS-CUDA check
export NVRS_SCRATCH=${NVRS_SCRATCH:-none}                            # simulator output straight into each run folder
                                                                     # (the default, /root/nvrs_scratch, is not writable as a normal user)
# ── THE CASE ─────────────────────────────────────────────────────────────────────────────────────
# The reservoir model (deck, grid, prior, wells) is set in surrogate/src/conf/DECK_CONFIG.yaml
# (DECK:, nx/ny/nz, type_geo, the well lists).  The shipped example is Norne.  For another field,
# point DECK_CONFIG.yaml at its deck and grid, then set these to suit it:
CASE_NAME=${CASE_NAME:-$(grep -m1 '^ *DECK:' "$SRC/conf/DECK_CONFIG.yaml" | sed 's/.*\///; s/\.DATA.*//')}
NTRAIN=${NTRAIN:-110}                       # members simulated for training (the last NVAL are held out)
NVAL=${NVAL:-10}
export NORNE_VAL_FRAC=$(python -c "print($NVAL/$NTRAIN)")           # (the code's knobs keep their NORNE_ prefix)
export NORNE_MAXP_BAR=${MAXP_BAR:-600}                              # pressure scale, bar (the code's default)
# the state networks are FNO or UFNO as DECK_CONFIG.yaml's state_model says; STATE_MODEL overrides it for
# training only (inference always rebuilds what was trained, from MODELS/PINO/checkpoints_*/arch.json)
[[ -n "${STATE_MODEL:-}" ]] && export NORNE_PRESSURE_MODEL=$STATE_MODEL NORNE_SATURATION_MODEL=$STATE_MODEL
export NORNE_HM_ALL_STEPS=1 NORNE_HM_ASSIM_STEPS=${ASSIM_STEPS:-200}   # HM on every report step, assimilate up to this one
NVRS_PER_GPU=${NVRS_PER_GPU:-3}                                     # simulator runs at a time per GPU while labelling
# ─────────────────────────────────────────────────────────────────────────────────────────────────
ARGS="custom.fno_type=PINO custom.ntrain=$NTRAIN custom.interest=No custom.enter=No custom.file_response=no custom.reset_models=No"
# the well head is loaded the way it was trained (per-well or fixed), read from the checkpoint
WH="$R/surrogate/MODELS/PINO/checkpoints_peacemann/pino_peacemann_forward_model.pth"
if [[ -z "${NORNE_WELL_HEAD_LAYOUT:-}" && -f "$WH" ]]; then
  export NORNE_WELL_HEAD_LAYOUT=$(python -c "import torch,sys; sd=torch.load(sys.argv[1], map_location='cuda'); print('perwell' if any(k.split('module.')[-1].startswith('inner.') for k in sd) else 'fixed')" "$WH" | tail -1)
fi

source "$R/nvrs_wf/storage.sh"                                       # where the large files go, and the check for room

page() {     # page NAME: build runs/norne_wf/reports/NAME.html and say where it is
  ( cd "$H" && python section_reports.py "$1" >> "$LOG" 2>&1 ) || { say "  (page $1 not built: see $LOG)"; return 0; }
  say ""
  say "  RESULT PAGE : $H/reports/$1.html"
  say "                one self-contained file (images and movies inside); open it in any browser,"
  say "                or copy it to your laptop: scp <login>:$H/reports/$1.html ."
}

banner() {   # banner "what this stage does" "time estimate"
  say "=============================================================================="
  say " stage: ${STAGE}   case: ${CASE_NAME}"
  say "   does        : $1"
  say "   GPUs        : $NGPU visible [$CUDA_VISIBLE_DEVICES]"
  say "   NVRS-CUDA   : ${NVRS_CUDA_DIR:-not found}/nvrs_cuda"
  say "   python      : $(command -v python)"
  say "   log         : $LOG"
  say "   budget      : $2"
  say "   started     : $(date)"
  say "=============================================================================="
}
