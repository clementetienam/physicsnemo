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
# big100m.sh -- one 100-million-cell reservoir on four GPUs, solved twice:
#
#   mixed   nvrs_cuda       FP32 preconditioner inside an FP64 solver
#   full    nvrs_cuda_fp64  the same solver with every number in FP64
#
#   ./big100m.sh NAME              both, two rounds
#   ROUNDS=1 ./big100m.sh NAME     a quick look
#   DRY=1 ./big100m.sh NAME        write the deck and stop
#
# NAME labels the machine. Run ./nvrs.sh install once before this.
# Kept in   timings/NAME-100m/           summary.csv, difference.txt, environment.txt, logs.tar.gz
# Not kept  /tmp/nvrs_big100m_UID/NAME/  the output, about 12 GB
#
# The model is decks/MILLION.DATA on a finer grid and repeated 4 x 4 times:
# 1000 x 1000 x 100 cells of 40 x 40 x 5 ft, 128 injectors, 128 producers.
# An untimed mixed run comes first. It chooses the time steps, and every timed
# run then takes those same steps, so the two differ in precision only.
#
# One GPU holds at most 34 million cells (32-bit matrix indices), so this model
# needs three GPUs or more. GPUS=N changes the number, NX, NY, NZ the grid,
# DAYS the simulated time. TIMINGS_DIR=PATH puts the output elsewhere.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_DIR="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$CUDA_DIR/../.." && pwd)"
NAME="${1:-}"
[[ "$NAME" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "usage: ./big100m.sh NAME" >&2; exit 1; }
ROUNDS="${ROUNDS:-2}"; GPUS="${GPUS:-4}"; DAYS="${DAYS:-100}"
NX="${NX:-1000}"; NY="${NY:-1000}"; NZ="${NZ:-100}"
WORK="${TIMINGS_DIR:-/tmp/nvrs_big100m_$(id -u)}/$NAME"; KEEP="$HERE/timings/$NAME-100m"
mkdir -p "$WORK" "$KEEP" || exit 1

# The deck: MILLION.DATA with its grid, wells and output settings replaced.
BASE="$WORK/base.DATA"
awk '/^WELLS/ {exit} {sub(/\r$/, ""); print}' "$CUDA_DIR/decks/MILLION.DATA" |
  grep -vE '^[[:space:]]*(TITLE|CASENAME|OUTDIR|NX|NY|NZ|DX|DY|DZ|DTREPORT|TEND|RESTART|EMULATE|MIXED|LINSOLVER|ECLOUT|MAKECSV|MAKESUMMARY|AUTOPLOT|DTSEQFILE|ONLINEPRIOR)[[:space:]]' > "$BASE"
cat >> "$BASE" <<DECK
TITLE $((NX * NY * NZ)) CELLS
CASENAME BIG
NX $NX
NY $NY
NZ $NZ
DX 40
DY 40
DZ $(awk "BEGIN{print 500/$NZ}")
DTREPORT 100
TEND $DAYS
RESTART 20
EMULATE 0
ONLINEPRIOR 0
LINSOLVER AMGX
ECLOUT 0
MAKECSV 0
MAKESUMMARY 0
AUTOPLOT 0
DECK
# The 16-well pattern of MILLION.DATA (10,000 ft square) on every 250 x 250 cells.
{ echo WELLS
  awk -v nx="$NX" -v ny="$NY" 'BEGIN {
    n = split("43 43 125 43 208 43 43 125 208 125 43 208 125 208 208 208", a, " ")
    m = split("84 84 166 84 84 166 166 166 125 125 125 84 84 125 166 125", b, " ")
    for (y = 0; y + 250 <= ny; y += 250) for (x = 0; x + 250 <= nx; x += 250) {
      for (i = 1; i < n; i += 2) printf "%d %d  1 20000 0.5 0.0 2750 all I%d\n", x + a[i], y + a[i+1], ++ni
      for (i = 1; i < m; i += 2) printf "%d %d -1 -1 0.5 0.0 2750 all P%d\n", x + b[i], y + b[i+1], ++np
    }
    print "/" }'
} > "$WORK/wells.txt"
deck() { # NAME KEY VALUE ...
  local n="$1"; shift; mkdir -p "$WORK/$n"
  { cat "$BASE"; echo "OUTDIR $WORK/$n"; printf '%s %s\n' "$@"; cat "$WORK/wells.txt"; } > "$WORK/$n.DATA"
}
SEQ="$WORK/steps.txt"
deck first MIXED 1
deck mixed MIXED 1 DTSEQFILE "$SEQ"
deck full  MIXED 0 DTSEQFILE "$SEQ"
[[ "${DRY:-0}" == 1 ]] && { echo "decks written to $WORK"; exit 0; }

for e in "$ROOT/Mixed_precision/hypre_env.sh" "${AMGX_PREFIX:-$ROOT/amgx-install}/amgx_env.sh" \
         "${GINKGO_PREFIX:-$ROOT/ginkgo-install}/ginkgo_env.sh"; do
  set +u; [[ -f "$e" ]] && . "$e" >/dev/null 2>&1; set -u
done
EXE="${NVRS_EXE:-$CUDA_DIR/nvrs_cuda}"; EXE64="${NVRS_EXE64:-${EXE}_fp64}"
[[ -x "$EXE" ]] || { echo "no $EXE; run ./nvrs.sh install first" >&2; exit 1; }
if [[ ! -x "$EXE64" ]]; then
  echo "building nvrs_cuda_fp64"
  ( cd "$CUDA_DIR" && make -j"$(nproc)" FP64_PRECOND=1 TENSORCORE=0 ) > "$WORK/build_fp64.log" 2>&1
  [[ -x "$EXE64" ]] || { tail -5 "$WORK/build_fp64.log" >&2; echo "could not build nvrs_cuda_fp64; see $WORK/build_fp64.log" >&2; exit 1; }
fi
for x in "$EXE" "$EXE64"; do
  # Without AmgX the simulator falls back to HYPRE and the times mean something else.
  [[ "$(ldd "$x" 2>/dev/null | grep -ci amgx)" -gt 0 || "$(grep -aci amgx "$x")" -gt 0 ]] || \
    { echo "$x has no AmgX; run ./nvrs.sh install again" >&2; exit 1; }
done
# Three output folders, each with the rock and one state per 100 days.
need=$(( 3 * (NX * NY * NZ / 1000000) * (8 + 16 * (DAYS / 100 + 2)) )); have=$(( $(df -Pk "$WORK" | awk 'NR==2{print $4}') / 1000 ))
[[ "$have" -gt "$need" ]] || { echo "$WORK has $have MB free and needs $need; set TIMINGS_DIR" >&2; exit 1; }

export CUDA_DEVICE_ORDER=PCI_BUS_ID NVRS_AUTOPLOT=0 AUTOPLOT=0 HWLOC_COMPONENTS="${HWLOC_COMPONENTS:--gl}"
export CUDA_CACHE_DISABLE=0 CUDA_CACHE_PATH="$WORK/.jitcache" CUDA_CACHE_MAXSIZE=4294967296
# The same multigrid whatever the number of GPUs.
export NVRS_AMGX_ALGO=AGGREGATION
MPI=("${MPIRUN:-mpirun}")
"${MPIRUN:-mpirun}" --version 2>&1 | grep -qiE "open[ -]?mpi|openrte" && MPI+=(--allow-run-as-root --oversubscribe)
# How AmgX talks between GPUs: GPU memory straight to MPI where that works.
. "$HERE/fast_comm.sh"; mkdir -p "$HERE/runs"; nvrs_fast_comm "$EXE" "$HERE/runs" "$CUDA_DIR"
{ echo "name: $NAME"; date; uname -srm; echo "cells: $NX x $NY x $NZ on $GPUS GPUs, $DAYS days"
  nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all} NVRS_AMGX_COMM=${NVRS_AMGX_COMM:-MPI}"
  lscpu | grep -E "^Model name|^CPU\(s\)"; free -g | head -2
  echo "output on: $(df -hT "$WORK" | tail -1)"; nvcc --version | tail -2; md5sum "$EXE" "$EXE64"; } > "$KEEP/environment.txt" 2>&1

num() { grep -oE "$1" "$2" | tail -1 | grep -oE '[0-9]+(\.[0-9]+)?' | head -1; }
run() { # NAME ROUND
  local l="$WORK/$1-$2.log" x="$EXE" t0 t1 rc w s io
  [[ "$1" == full ]] && x="$EXE64"
  ( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 2; done ) > "$WORK/mem" 2>/dev/null & w=$!
  t0=$(date +%s.%N)
  ( cd "$CUDA_DIR" && timeout "${RUN_TIMEOUT:-3600}" "${MPI[@]}" -np "$GPUS" "$x" "$WORK/$1.DATA" ) > "$l" 2>&1 < /dev/null; rc=$?
  t1=$(date +%s.%N); kill "$w" 2>/dev/null; wait "$w" 2>/dev/null
  s="$(num 'finished in [0-9.]+' "$l")"; io="$(num 'step output [0-9.]+' "$l")"
  echo "$1,$2,$rc,$(awk "BEGIN{printf \"%.2f\", ${s:-0}-${io:-0}}"),${s:-},${io:-},$(awk "BEGIN{printf \"%.0f\", $t1-$t0}"),$(num '[0-9]+ accepted substeps' "$l"),$(num '[0-9.]+ Newton per accepted' "$l"),$(num '\([0-9]+ applies' "$l"),$(num '[0-9.]+ ms each\), operator' "$l"),$(sort -n "$WORK/mem" | tail -1)"
  [[ $rc == 0 ]] || { echo "  $1 failed; last lines of $l:"; tail -8 "$l"; } >&2
  return $rc
}
H="run,round,exit,solve_s,simulator_s,output_s,wall_s,time_steps,newton_per_step,multigrid_cycles,ms_per_cycle,peak_gpu_mb"
echo "first run, mixed precision, chooses the time steps (not timed)"
echo "$H"; run first 0 || exit 1
cp "$WORK/first/dt_sequence.txt" "$SEQ" || { echo "the first run wrote no time steps" >&2; exit 1; }
echo "$H" > "$KEEP/summary.csv"; bad=0
for r in $(seq "$ROUNDS"); do for n in mixed full; do run "$n" "$r" | tee -a "$KEEP/summary.csv"; [[ ${PIPESTATUS[0]} == 0 ]] || bad=1; done; done
# The two answers, cell by cell at the last day.
python3 - "$WORK" "$((NX * NY * NZ))" "$((DAYS / 100))" > "$KEEP/difference.txt" 2>&1 <<'PY'
import sys
import numpy as np
w, n, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
a, b = (np.memmap("%s/%s/state_%04d.bin" % (w, r, k), np.float32, "r").reshape(4, n) for r in ("mixed", "full"))
print("mixed against full precision at the last day, %d cells" % n)
for i, q in enumerate(("pressure (psi)", "water saturation", "oil saturation", "gas saturation")):
    d = np.abs(a[i].astype(np.float64) - b[i])
    print("%-17s mean difference %.3g   largest %.3g   range %.4g to %.4g" % (q, d.mean(), d.max(), b[i].min(), b[i].max()))
PY
cat "$KEEP/difference.txt"
( cd "$WORK" && tar czf "$KEEP/logs.tar.gz" ./*.log ./*.DATA steps.txt )
chmod -R a+rX "$KEEP" 2>/dev/null
awk -F, 'NR>1 && $3==0 {t[$1]+=$4; n[$1]++} END{if (n["mixed"] && n["full"]) {a=t["mixed"]/n["mixed"]; b=t["full"]/n["full"]
  printf "\nmixed precision %.1f s, full precision %.1f s: full takes %.2f times as long\n", a, b, b/a}}' "$KEEP/summary.csv"
echo "results: $KEEP"
[[ $bad == 0 ]] || { echo "at least one run failed; its log is in logs.tar.gz" >&2; exit 1; }
