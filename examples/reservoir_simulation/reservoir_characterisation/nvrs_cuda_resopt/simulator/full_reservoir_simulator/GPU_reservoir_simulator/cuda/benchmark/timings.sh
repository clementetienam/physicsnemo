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
# timings.sh -- Norne and SPE10 on one GPU, with the settings of the published
# timings, and the results in one small folder that can be committed.
#
#   ./timings.sh NAME              Norne and SPE10, three rounds
#   ./timings.sh NAME SPE10        one case
#   ROUNDS=1 ./timings.sh NAME     a quick look
#   DRY=1 ./timings.sh NAME        write the decks and stop
#
# NAME labels the machine. Run ./nvrs.sh install once before this.
# Kept in   timings/NAME/       summary.csv, environment.txt, logs.tar.gz
# Not kept  /tmp/nvrs_timings_UID/NAME/  the full output of every run
#
# A Norne run writes about 700 MB. On a network drive that can take longer than
# the simulation, so the output goes to the node's own disk. TIMINGS_DIR=PATH
# puts it elsewhere. The io_s column is the writing time inside simulator_s.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_DIR="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$CUDA_DIR/../.." && pwd)"
NAME="${1:-}"
[[ "$NAME" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "usage: ./timings.sh NAME [NORNE] [SPE10]" >&2; exit 1; }
shift
CASES="${*:-NORNE SPE10}"
for c in $CASES; do [[ "$c" == NORNE || "$c" == SPE10 ]] || { echo "unknown case: $c" >&2; exit 1; }; done
ROUNDS="${ROUNDS:-3}"
WORK="${TIMINGS_DIR:-/tmp/nvrs_timings_$(id -u)}/$NAME"; KEEP="$HERE/timings/$NAME"
mkdir -p "$WORK" "$KEEP" || exit 1

for e in "$ROOT/Mixed_precision/hypre_env.sh" "${AMGX_PREFIX:-$ROOT/amgx-install}/amgx_env.sh" \
         "${GINKGO_PREFIX:-$ROOT/ginkgo-install}/ginkgo_env.sh"; do
  set +u; [[ -f "$e" ]] && . "$e" >/dev/null 2>&1; set -u
done
EXE="${NVRS_EXE:-}"
for c in "$CUDA_DIR/build/nvrs_cuda" "$CUDA_DIR/nvrs_cuda"; do
  [[ -z "${NVRS_EXE:-}" && -x "$c" ]] && { [[ -z "$EXE" || "$c" -nt "$EXE" ]] && EXE="$c"; }
done

# deck CASE LABEL KEY=VALUE...: the shipped deck with those keywords replaced
deck() {
  local src="$CUDA_DIR/decks/NORNE.DATA" d="$WORK/$1_$2.DATA" kv
  [[ "$1" == SPE10 ]] && src="$CUDA_DIR/decks/SPE10_MATCHED.DATA"
  mkdir -p "$WORK/$1_$2"
  tr -d '\r' < "$src" > "$d"; echo >> "$d"
  for kv in "${@:3}" "ONLINEDT=0" "OUTDIR=$WORK/$1_$2"; do
    sed -i -E "/^[[:space:]]*${kv%%=*}[[:space:]]/d" "$d"
    echo "${kv%%=*} ${kv#*=}" >> "$d"
  done
}
STRICT="MBTOL=1e-7 MBTOLRELAXED=1e-6 CNVTOL=1e-2 CNVRELAXED=1.0 LINESEARCH=0"
RUNS=""
for c in $CASES; do
  if [[ $c == NORNE ]]; then
    deck NORNE deck    LINTOL=1e-2 LINFORCINGMAX=1e-2 ONLINEPRIOR=0
    deck NORNE strict  LINTOL=1e-2 LINFORCINGMAX=1e-2 ONLINEPRIOR=0 OSCDAMP=1 $STRICT
    RUNS+=" NORNE_deck NORNE_strict"
  else
    deck SPE10 before  LINTOL=3e-2 LINFORCING=1 LINFORCINGMAX=3e-2 ONLINEPRIOR=0
    deck SPE10 nols    LINTOL=3e-2 LINFORCING=1 LINFORCINGMAX=3e-2 ONLINEPRIOR=0 LINESEARCH=0
    deck SPE10 strict  LINTOL=1e-2 LINFORCING=1 LINFORCINGMAX=1e-2 ONLINEPRIOR=0 $STRICT
    deck SPE10 fast    LINTOL=1e-1 LINFORCING=1 LINFORCINGMAX=1e-1 ONLINEPRIOR=1 LINESEARCH=0
    deck SPE10 keep16  LINTOL=1e-1 LINFORCING=1 LINFORCINGMAX=1e-1 ONLINEPRIOR=1 LINESEARCH=0 AMGKEEP=16
    deck SPE10 strictkeep8 LINTOL=1e-2 LINFORCING=1 LINFORCINGMAX=1e-2 ONLINEPRIOR=0 $STRICT AMGKEEP=8
    RUNS+=" SPE10_before SPE10_nols SPE10_strict SPE10_fast SPE10_keep16 SPE10_strictkeep8"
  fi
done
[[ "${DRY:-0}" == 1 ]] && { echo "decks written to $WORK"; exit 0; }

[[ -n "$EXE" && -x "$EXE" ]] || { echo "no nvrs_cuda; run ./nvrs.sh install first" >&2; exit 1; }
# Without AmgX the simulator falls back to HYPRE and the times mean something else.
[[ "$(ldd "$EXE" 2>/dev/null | grep -ci amgx)" -gt 0 || "$(grep -aci amgx "$EXE")" -gt 0 ]] || \
  { echo "this nvrs_cuda has no AmgX; run ./nvrs.sh install again" >&2; exit 1; }
if ldd "$EXE" 2>/dev/null | grep -q "not found"; then
  export LD_LIBRARY_PATH="${HYPRE_FP32_LIB:-}:${AMGX_DIR:-}/lib:${GINKGO_DIR:-}/lib:${LD_LIBRARY_PATH:-}"
  ldd "$EXE" | grep "not found" && { echo "libraries above are missing" >&2; exit 1; }
fi
# The datasets: nvrs.sh fetches or converts them, once.
for c in $CASES; do
  if [[ $c == NORNE ]]; then f="$CUDA_DIR/dataset/NORNE/NORNE_ATW2013.DATA"; else f="$HERE/runs/SPE10/SPE10_OPM.DATA"; fi
  [[ -f "$f" ]] && continue
  if [[ $c == NORNE ]]; then bash "$HERE/get_norne.sh"; else
    mkdir -p "$HERE/runs/SPE10"; ( cd "$HERE" && python3 make_spe10_opm.py runs/SPE10/SPE10_OPM.DATA ); fi
  [[ -f "$f" ]] || { echo "could not prepare $c" >&2; exit 1; }
done

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export NVRS_AUTOPLOT=0 AUTOPLOT=0 HWLOC_COMPONENTS="${HWLOC_COMPONENTS:--gl}"
# On a GPU newer than the compiler the driver translates the kernels at first
# use. Keep that translation, and let one untimed run pay for it.
export CUDA_CACHE_DISABLE=0 CUDA_CACHE_PATH="$WORK/.jitcache" CUDA_CACHE_MAXSIZE=4294967296
MPI=("${MPIRUN:-mpirun}" -np 1)
"${MPIRUN:-mpirun}" --version 2>&1 | grep -qiE "open[ -]?mpi|openrte" && MPI+=(--allow-run-as-root)
{ echo "name: $NAME"; date; uname -srm
  nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
  echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"; lscpu | grep -E "^Model name|^CPU\(s\)"
  echo "output on: $(df -hT "$WORK" | tail -1)"; nvcc --version | tail -2; md5sum "$EXE"; md5sum "$CUDA_DIR"/src/*.c* | md5sum; } > "$KEEP/environment.txt" 2>&1

run() { # NAME ROUND
  local l="$WORK/$1-$2.log" t0 t1 rc
  t0=$(date +%s.%N)
  ( cd "$CUDA_DIR" && timeout "${RUN_TIMEOUT:-900}" "${MPI[@]}" "$EXE" "$WORK/$1.DATA" ) > "$l" 2>&1 < /dev/null; rc=$?
  t1=$(date +%s.%N)
  echo "$1,$2,$rc,$(grep -oE 'finished in [0-9.]+' "$l" | grep -oE '[0-9.]+$' | tail -1),$(awk "BEGIN{printf \"%.2f\", $t1-$t0}"),$(grep -oE '[0-9]+ accepted substeps' "$l" | tail -1 | cut -d' ' -f1),$(grep -oE '[0-9.]+ Newton per accepted' "$l" | tail -1 | cut -d' ' -f1),$(grep -oE 'step output [0-9.]+' "$l" | tail -1 | cut -d' ' -f3)"
  cp "$WORK/$1/RSM_FVM.csv" "$WORK/$1.rates.csv" 2>/dev/null
  cp "$WORK/$1/meta.json" "$WORK/$1-$2.meta.json" 2>/dev/null
}
echo "warm-up (not timed)"
for c in $CASES; do
  if [[ $c == NORNE ]]; then w=NORNE_deck; else w=SPE10_nols; fi
  run "$w" warmup
done
echo "run,round,exit,simulator_s,wall_s,time_steps,newton_per_step,io_s" | tee "$KEEP/summary.csv"
for r in $(seq "$ROUNDS"); do for n in $RUNS; do run "$n" "$r" | tee -a "$KEEP/summary.csv"; done; done
( cd "$WORK" && tar czf "$KEEP/logs.tar.gz" ./*.log ./*.DATA ./*.rates.csv ./*.meta.json )
chmod -R a+rX "$KEEP" 2>/dev/null
echo; echo "results: $KEEP"; du -sh "$KEEP" | cut -f1
awk -F, 'NR>1 && $3!=0 {b=1} END{exit b}' "$KEEP/summary.csv" || { echo "at least one run failed; its log is in logs.tar.gz" >&2; exit 1; }
