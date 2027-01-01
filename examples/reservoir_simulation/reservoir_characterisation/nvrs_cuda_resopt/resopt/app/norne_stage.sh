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
# One step of the Norne surrogate workflow, as the GUI runs it (one tab per step):
#
#   workflow  every step not finished yet, in order (nvrs_wf.sh all), on TRAIN_GPUS; training_mode in DECK_CONFIG.yaml
#             says what it learns from: data, data_physics or physics (no labelled data, no well models)
#   label     labelled training data: the prior ensemble run in NVRS-CUDA or OPM Flow (extract_data.py)
#   train     the PINO/FNO surrogate (train.py, torchrun DDP); its runs are logged to MLflow
#   metrics   training curves (plot_metrics_run.py)
#   ccr       learned well models, CCR mixture of experts (moe_ccr.py); needs the trained surrogate
#   compare   surrogate against NVRS-CUDA on the trained report steps (inference.py)
#   oot       out-of-time inference to any day past the trained range, every well model ranked (oot_extrapolate.py)
#   allsteps  every report step of the deck, autoregressive, on a random training member (inference.py)
#   truedata  the observed data: one NVRS-CUDA run of the true model (make_true_data.py)
#   hm        history matching on the surrogate (run_inverse.py): the competition, or one method
#   place     well placement on the champion model, then one NVRS-CUDA run of the best plan
#
# Usage: bash norne_stage.sh STEP [KEY=VALUE ...]
#   NTRAIN        members in the labelled ensemble (training + held out), default 110
#   NORNE_VAL_FRAC  fraction of them held out, default 0.0909091 (10 of 110)
#   GPU           GPU for the one-GPU steps, default 1
#   TRAIN_GPUS    GPUs for training, comma separated, default 0,1 (DDP)
#   SOLVER        labelling simulator: nvrs or flow, default nvrs
#   NORNE_PRESSURE_MODEL    pressure network for training: FNO or UFNO, default UFNO
#   NORNE_SATURATION_MODEL  water, oil and gas networks for training: FNO or UFNO, default UFNO
#   FORCE=1       label: label again even though data exist (the old data are moved aside, never deleted)
#                 truedata: run the true model again
# The environment and the Hydra overrides are those of runs/norne_wf/norne110.sh and post_train.sh, so a
# step run here is the same computation as in the full chain.
set -uo pipefail
STEP=${1:?step}; shift
for kv in "$@"; do export "$kv"; done
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
H=$R/runs/norne_wf
NTRAIN=${NTRAIN:-110}
export NORNE_VAL_FRAC=${NORNE_VAL_FRAC:-0.0909091}
GPU=${GPU:-1}
TRAIN_GPUS=${TRAIN_GPUS:-0,1}
VENV=${NORNE_VENV:-/root/physicsnemo_venv}
[[ -f "$VENV/bin/activate" ]] && source "$VENV/bin/activate"
export RESOPT_NVRS_HOME=${RESOPT_NVRS_HOME:-/root/nvrs_build}
export CUDA_DEVICE_ORDER=PCI_BUS_ID MLFLOW_ALLOW_FILE_STORE=true PYTHONUNBUFFERED=1
# state networks, FNO or UFNO: one choice for pressure, one for the saturations (water, oil, gas).
# Only training reads them; inference builds what each head's arch.json records.
export NORNE_PRESSURE_MODEL=${NORNE_PRESSURE_MODEL:-UFNO} NORNE_SATURATION_MODEL=${NORNE_SATURATION_MODEL:-UFNO}
export NORNE_UFNO_HEADS=${NORNE_UFNO_HEADS:-} NORNE_MAXP_BAR=${NORNE_MAXP_BAR:-600}
OV="custom.fno_type=PINO custom.ntrain=$NTRAIN custom.interest=No custom.enter=No custom.file_response=no custom.reset_models=No custom.model_Distributed=2"
cd "$R/surrogate/src" || exit 1

busy() {  # another Norne step already running (the GUI, norne110.sh or post_train.sh)
  pgrep -af '(extract_data|train|moe_ccr|inference|run_inverse|make_true_data)\.py' | grep -v pgrep
}
if [[ "$STEP" != "metrics" && "$STEP" != "preview" ]] && b=$(busy); then
  echo "Another Norne step is running, so this one is not started (it would compete for the GPU and the data):"
  echo "$b" | cut -c1-200
  echo "Wait for it to finish (Jobs tab or its log), or stop it first."
  exit 3
fi
need() { [[ -e "$1" ]] || { echo "Not ready: $2"; echo "(missing $1)"; exit 2; }; }
DATA=$R/surrogate/data/data_train.pkl.gz
MODEL=$R/surrogate/MODELS/PINO/checkpoints_pressure

echo "== $STEP ($(date)); NTRAIN=$NTRAIN, held out $NORNE_VAL_FRAC, NVRS $RESOPT_NVRS_HOME"
case "$STEP" in
workflow)
  export CUDA_VISIBLE_DEVICES=$TRAIN_GPUS NGPU=$(awk -F, '{print NF}' <<< "$TRAIN_GPUS")
  cd "$R" && bash nvrs_wf.sh all ;;
label)
  SOLVER=${SOLVER:-nvrs}
  if [[ -f "$DATA" && "${FORCE:-0}" != "1" ]]; then
    echo "Labelled data already exist (surrogate/data). Labelling takes hours, so it is not repeated."
    echo "Tick 'Label again' to move the current data aside (kept, not deleted) and label from scratch."
    exit 2
  fi
  if [[ -f "$DATA" ]]; then
    B=$H/before_gui_label_$(date +%Y%m%d_%H%M); mkdir -p "$B/data"
    for f in "$R"/surrogate/data/*; do [[ -e "$f" ]] && mv "$f" "$B/data/"; done
    cp "$B/data/time_train.pkl.gz" "$R/surrogate/data/" 2>/dev/null || true
    echo "previous data moved to $B/data"
  fi
  source "$R/scripts/nvrs_env.sh"
  export CUDA_VISIBLE_DEVICES=$GPU NVRS_SLOTS="${NVRS_SLOTS:-$GPU:3}" NVRS_JOBS=${NVRS_JOBS:-3} NVRS_SCRATCH=${NVRS_SCRATCH:-none}
  unset NVRS_GPU
  export NORNE_KEEP_RUNS=${NORNE_KEEP_RUNS:-val} MASTER_ADDR=127.0.0.1 MASTER_PORT=12355 TRITON_JIT=0
  python extract_data.py custom.numerical_solver="$SOLVER" custom.enter=No custom.interest=Yes custom.ntrain="$NTRAIN"
  ;;
train)
  need "$DATA" "label the training data first (Label data tab)"
  NPROC=$(awk -F, '{print NF}' <<< "$TRAIN_GPUS")
  export CUDA_VISIBLE_DEVICES=$TRAIN_GPUS NCCL_CUMEM_ENABLE=0 NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1
  export NORNE_TIME_BUDGET_H=${NORNE_TIME_BUDGET_H:-0} NORNE_CKPT_EVERY=${NORNE_CKPT_EVERY:-25} NORNE_LOG_EVERY=1
  export NORNE_TRAIN_SEED=${NORNE_TRAIN_SEED:-1}                      # starting weights and batch order
  export NORNE_MAX_STEPS=${NORNE_MAX_STEPS:-300} NORNE_PATIENCE=${NORNE_PATIENCE:-50} NORNE_MIN_DELTA=${NORNE_MIN_DELTA:-0.01}
  rm -f "$R/surrogate/MODELS/learned_loss_weights.pt"
  echo "train: GPU(s) $TRAIN_GPUS ($NPROC process(es)), at most $NORNE_MAX_STEPS epochs"
  torchrun --standalone --nproc_per_node="$NPROC" train.py custom.fno_type=PINO custom.ntrain="$NTRAIN" \
    custom.interest=No custom.enter=No custom.file_response=no custom.reset_models=No \
    custom.model_Distributed=1 batch_size.grid_fno=4
  ;;
preview)  # the training image and three realisations of the MPS prior (CPU, a few seconds)
  python -m data_extract.mps_prior --preview ;;
metrics)
  export CUDA_VISIBLE_DEVICES=$GPU NVRS_GPU=$GPU
  python plot_metrics_run.py $OV ;;
ccr)
  need "$MODEL" "train the surrogate first (Train surrogate tab)"
  export CUDA_VISIBLE_DEVICES=$GPU NVRS_GPU=$GPU
  python moe_ccr.py $OV ;;
compare)
  need "$MODEL" "train the surrogate first (Train surrogate tab)"
  need "$R/surrogate/ML_MACHINE" "build the well models first (Well models tab)"
  export CUDA_VISIBLE_DEVICES=$GPU NVRS_GPU=$GPU
  export NORNE_INFER_MEMBER=${NORNE_INFER_MEMBER:-$((RANDOM % 90))}   # the same rock in both parts
  python inference.py $OV && NORNE_ALL_STEPS=1 python inference.py $OV ;;   # maps at the trained steps, then rates on every report step
allsteps)
  need "$MODEL" "train the surrogate first (Train surrogate tab)"
  need "$R/surrogate/ML_MACHINE" "build the well models first (Well models tab)"
  export CUDA_VISIBLE_DEVICES=$GPU NVRS_GPU=$GPU NORNE_ALL_STEPS=1 NORNE_ALL_STEPS_N=${NORNE_ALL_STEPS_N:-}
  python inference.py $OV ;;
oot)  # out-of-time inference: the surrogate and every well model past the trained time range
  need "$MODEL" "train the surrogate first (Train surrogate tab)"
  need "$R/surrogate/ML_MACHINE" "build the well models first (Well models tab)"
  export CUDA_VISIBLE_DEVICES=$GPU NVRS_GPU=$GPU
  python "$H/oot_extrapolate.py" --end-day "${OOT_END_DAY:-3650}" --dt "${OOT_DT:-30}" --member "${OOT_MEMBER:-105}" --gpu "$GPU" ;;
truedata)
  if [[ -f "$R/surrogate/TRUE_MODEL_NVRS/FULLNORNE.UNSMRY" && "${FORCE:-0}" != "1" ]]; then
    echo "surrogate/TRUE_MODEL_NVRS already holds the true-model NVRS-CUDA run behind Flow.xlsx; nothing to do."
    exit 0
  fi
  need "$H/make_true_data.py" "runs/norne_wf/make_true_data.py is not in this checkout"
  export CUDA_VISIBLE_DEVICES=$GPU NVRS_GPU=$GPU
  python "$H/make_true_data.py" ;;
hm)
  need "$MODEL" "train the surrogate first (Train surrogate tab)"
  need "$R/surrogate/ML_MACHINE" "build the well models first (Well models tab)"
  export CUDA_VISIBLE_DEVICES=$GPU NVRS_GPU=$GPU
  # python run_inverse.py $OV ;;
  # 2026-12-17 (user): the HM forward's well models (HM_FORWARD inside|ai), then any Bayesian samplers from the
  # prior (HM_SAMPLERS, e.g. SMC or SMC,pCN,MCMC; none by default) on the same forward
  WC="$H/well_models_110/well_model_choice_oot_${HM_FORWARD:-inside}.json"
  [[ -f "$WC" ]] && export NORNE_WELL_CHOICE="$WC" && echo "== HM forward: well models $(basename "$WC")"
  env -u STAGE CUDA_VISIBLE_DEVICES=$GPU NGPU=1 bash "$R/nvrs_wf/model_error.sh" || exit 1   # the forecast's error against NVRS-CUDA, measured once
  python run_inverse.py $OV || exit $?
  if [[ -n "${HM_SAMPLERS:-}" && "${HM_SAMPLERS}" != "none" ]]; then
    echo "== Bayesian samplers from the prior: ${HM_SAMPLERS//,/ }"
    BAYES_METHODS="${HM_SAMPLERS//,/ }" bash "$H/bayes_hm.sh" > "$H/bayes_hm.log" 2>&1
  fi
  [[ "${HM_ADJOINT:-0}" == "1" ]] && echo "== adjoint refinement on: run it in the Adjoint HM tab; placement then takes the best matched model (AUTO)" \
    || echo "== adjoint refinement off: placement takes the aREKI mean" ;;
place)  # outside Windows; on Windows the GUI runs runs/norne_wf/placement.ps1 itself
  need "$R/surrogate/RESULTS/HM_RESULTS/CHAMPION_RESERVOIR_MODEL" "run the history match first (History matching tab)"
  # python "$H/hm_to_deck.py" --which CHAMPION || exit $?
  python "$H/hm_to_deck.py" --which "$([[ "${HM_ADJOINT:-0}" == "1" ]] && echo CHAMPION || echo MEAN)" || exit $?  # 2026-12-17
  (cd "$R" && python -m resopt.pipeline deck --config "$H/placement.yaml") || exit $?
  python "$H/placement_nvrs_check.py" ;;
*) echo "unknown step $STEP"; exit 1 ;;
esac
rc=$?
echo "== $STEP exit $rc ($(date))"
exit $rc
