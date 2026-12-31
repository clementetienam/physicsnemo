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

# run_nvrs.sh -- run one realisation folder with NVRS-CUDA instead of OPM Flow.
#
#   cd RUNS/Realisation7 && bash run_nvrs.sh FULLNORNE.DATA [GPU]
#
# Called by extract_data.py and inference.py when DECK_CONFIG.yaml sets
# numerical_solver: "nvrs".  The folder holds a copy of simulator_data/ with this
# realisation's permx.dat / porosity.dat / multflt.dat.  NVRS reads that corner-point
# deck through FIELDDECK, and its fluid, saturation and solver settings from resopt's
# decks/NORNE.DATA; OUTDIR is the folder itself and CASENAME the deck's stem, so the
# FULLNORNE.UNSMRY / .SMSPEC / .UNRST the extractor reads land where Flow would put them.
#
# GPU: the second argument, else NVRS_GPU, else a free slot from NVRS_SLOTS, else realisation
# number modulo the GPU count.  NVRS_SLOTS="1:3 0:3" (PCI index:concurrent runs, tried in order)
# shares the ensemble over several GPUs: each run holds a flock on one slot while it simulates,
# so a faster GPU takes more runs and every GPU stays busy until the end.
# The run learns its Newton start online (ONLINEPRIOR, on by default) and writes the
# accepted substeps to dt_sequence.txt for the ML timestep model.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESOPT="$(cd "$HERE/../.." && pwd)"
DECK="${1:?usage: run_nvrs.sh DECK.DATA [GPU]}"
# shellcheck source=/dev/null
source "$RESOPT/scripts/nvrs_env.sh"
[[ -x "$NVRS_CUDA_DIR/nvrs_cuda" ]] || { echo "nvrs_cuda not built: run ./install.sh nvrs" >&2; exit 1; }

RUN="$(pwd)"
STEM="$(basename "$DECK" .DATA)"
SLOT_FD=""
if [[ -n "${2:-}" ]]; then GPU="$2"
elif [[ -n "${NVRS_GPU:-}" ]]; then GPU="$NVRS_GPU"
elif [[ -n "${NVRS_SLOTS:-}" ]]; then
  GPU=""
  while [[ -z "$GPU" ]]; do
    for gs in $NVRS_SLOTS; do
      g=${gs%%:*}; n=${gs##*:}
      for ((s = 0; s < n; s++)); do
        exec {fd}>"/tmp/nvrs_slot_gpu${g}_${s}.lock"
        if flock -n "$fd"; then GPU=$g; SLOT_FD=$fd; break 2; fi
        exec {fd}>&-
      done
    done
    [[ -z "$GPU" ]] && sleep 2
  done
else
  NG=$(nvidia-smi -L 2>/dev/null | wc -l); NG=$(( NG > 0 ? NG : 1 ))
  K=$(basename "$RUN" | tr -dc '0-9'); GPU=$(( ${K:-0} % NG ))
fi

# Output goes to a scratch folder on the Linux disk (NVRS_SCRATCH, default /root/nvrs_scratch) and
# is moved into the run folder once at the end: writing the 267 MB UNRST step by step straight
# onto a Windows drive (/mnt/...) cost ~41 s of a 113 s Norne run.  NVRS_SCRATCH=none writes
# into the run folder as before.
SCR_ROOT="${NVRS_SCRATCH:-/root/nvrs_scratch}"
if [[ "$SCR_ROOT" != "none" ]]; then
  OUT="$SCR_ROOT/$(basename "$RUN")_$$"; rm -rf "$OUT"; mkdir -p "$OUT"
else
  OUT="$RUN"
fi
sed -e 's/\r$//' \
    -e "s#^FIELDDECK .*#FIELDDECK  $RUN/$DECK#" \
    -e "s#^OUTDIR .*#OUTDIR   $OUT#" \
    -e "s#^CASENAME .*#CASENAME $STEM#" \
    "$RESOPT/decks/NORNE.DATA" > "$RUN/NVRS_$STEM.DATA"
printf '\n%s\n' "${NVRS_EXTRA:-}" >> "$RUN/NVRS_$STEM.DATA"

# --bind-to none: Open MPI ties a one-rank run to the first CPU core, so runs side by side would all share it
export NVRS_AUTOPLOT=0
# NVRS_PROGRESS=<seconds>: while the run goes, print its latest report step to stdout every that
# many seconds (the HM sets 30, so its log shows the NVRS-CUDA check moving); 0 or unset: quiet as before
if [[ "${NVRS_PROGRESS:-0}" =~ ^[0-9]+$ && "${NVRS_PROGRESS:-0}" -gt 0 ]]; then
  CUDA_VISIBLE_DEVICES="$GPU" mpirun --bind-to none -n 1 "$NVRS_CUDA_DIR/nvrs_cuda" "$RUN/NVRS_$STEM.DATA" > "$OUT/nvrs.log" 2>&1 &
  npid=$!
  while kill -0 "$npid" 2>/dev/null; do
    for ((k = 0; k < NVRS_PROGRESS; k++)); do kill -0 "$npid" 2>/dev/null || break 2; sleep 1; done   # leaves as soon as the run ends
    l=$(grep -a -E '^ +[0-9]+/[0-9]+ +[0-9.]+ ' "$OUT/nvrs.log" 2>/dev/null | tail -1)
    [[ -n "$l" ]] && echo "$l" | awk '{w="?"; for (i = 3; i <= NF; i++) if ($i ~ /^\[/) { w = $(i-1); break }
      printf "    NVRS-CUDA running: report step %s, day %s, %s s\n", $1, $2, w; fflush() }'
  done
  wait "$npid"; rc=$?
else
  CUDA_VISIBLE_DEVICES="$GPU" mpirun --bind-to none -n 1 "$NVRS_CUDA_DIR/nvrs_cuda" "$RUN/NVRS_$STEM.DATA" > "$OUT/nvrs.log" 2>&1
  rc=$?
fi
[[ -n "$SLOT_FD" ]] && exec {SLOT_FD}>&-
if [[ "$OUT" != "$RUN" ]]; then
  cp -a "$OUT"/. "$RUN"/ && rm -rf "$OUT"
fi
echo "GPU $GPU" >> "$RUN/nvrs.log"
# a run that completed every report step and wrote its results, but whose process ended badly while shutting down, is a good run
if [[ $rc -ne 0 && -s "$RUN/$STEM.UNSMRY" && -s "$RUN/$STEM.UNRST" ]] && grep -aq 'simulation finished in' "$RUN/nvrs.log" \
   && ! grep -aqE '^\[rank [0-9]+\] error' "$RUN/nvrs.log"; then
  echo "NVRS finished all report steps; exit code $rc came from the shutdown and is ignored" | tee -a "$RUN/nvrs.log"
  rc=0
fi
grep -a -o 'simulation finished in [0-9.]* s' "$RUN/nvrs.log" || echo "NVRS failed in $RUN (rc=$rc); see nvrs.log" >&2
exit $rc
