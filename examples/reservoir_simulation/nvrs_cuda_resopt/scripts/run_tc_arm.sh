#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2024 - 2026 NVIDIA CORPORATION & AFFILIATES.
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

# One arm of the precision regression, exactly as run_compar_tensor_core.sh sets it up.
#   bash scripts/run_tc_arm.sh [tc|mixed|fp64] [TAG] [GPU]
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "$HERE/nvrs_env.sh"
arm="${1:-tc}"; tag="${2:-$arm}"; gpu="${3:-0}"
cd "$NVRS_CUDA_DIR"
OUT="$NVRS_CUDA_DIR/benchmark/runs/amgx_compare"; mkdir -p "$OUT"
case $arm in
  mixed) exe=nvrs_cuda;      extra=$'MIXED 1\n' ;;
  fp64)  exe=nvrs_cuda_fp64; extra=$'MIXED 0\nEMULATE 0\n' ;;
  tc)    exe=nvrs_cuda_tc;   extra=$'MIXED 1\nJACOBIAN TENSORCORE\nTCPRECISION TF32\nTCVALIDATE 0\n' ;;
esac
# EXTRA: further deck lines, e.g. EXTRA="DTSEQFILE /path/dt_sequence.txt"
[ -n "${EXTRA:-}" ] && extra="${extra}${EXTRA}"$'
'
d="$OUT/NORNE_${tag}.DATA"; log="$OUT/NORNE_${tag}.log"
cp decks/NORNE.DATA "$d"
printf '\nOUTDIR %s/OUTPUT_%s\nLINSOLVER AMGX\n%s' "$OUT" "$tag" "$extra" >> "$d"
CUDA_VISIBLE_DEVICES="$gpu" mpirun -n 1 "./$exe" "$d" > "$log" 2>&1
grep -o 'GPU 0 of 1 ([^)]*)' "$log" | head -1
grep 'simulation finished in\|Rates *:' "$log"
grep '\[tc\]' "$log"
mkdir -p "$HERE/../runs/regression" && cp -f "$log" "$HERE/../runs/regression/"
