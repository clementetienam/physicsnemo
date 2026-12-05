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

# Small NVRS-CUDA Norne ensemble for the ML timestep / pressure-prior experiment.
#
#   bash scripts/norne_ensemble.sh N GPU_LIST          e.g.  bash scripts/norne_ensemble.sh 10 "0 1"
#
# Member k multiplies PERMX/PERMY/PERMZ by a log-normal factor f_k (sigma 0.35) and PORO by
# g_k (sigma 0.08) through MULTIPLY records added to the GRID section of a copy of the Equinor
# Norne deck ($RESOPT_HOME/data/NORNE, ./install.sh data), written beside the original so its INCLUDE paths still resolve.  Each member
# runs the full 3312-day history with the default solver (AmgX, mixed precision); runs are
# spread round-robin over the GPUs.  Output: runs/ensemble/M<k>/ (log, dt_sequence.txt, UNRST).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "$HERE/nvrs_env.sh"
N="${1:-10}"; GPUS=(${2:-0 1})
CUDA="$NVRS_CUDA_DIR"; DS="$RESOPT_HOME/data/NORNE"; RESOPT="$(cd "$HERE/.." && pwd)"
OUT="$(cd "$HERE/.." && pwd)/runs/ensemble"; mkdir -p "$OUT"
[[ -f "$DS/NORNE_ATW2013.DATA" ]] || { echo "Norne data missing: ./install.sh data"; exit 1; }

python3 - "$N" "$DS" "$RESOPT" "$OUT" <<'PY'
import math, random, re, sys, pathlib
N, ds, resopt, out = int(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), pathlib.Path(sys.argv[4])
rng = random.Random(7)
base = (ds / "NORNE_ATW2013.DATA").read_text(errors="replace")
nvrs = (resopt / "decks" / "NORNE.DATA").read_text(errors="replace")
m = re.search(r"^EDIT\s*$", base, re.M) or re.search(r"^PROPS\s*$", base, re.M)
rows = []
for k in range(N):
    f = math.exp(rng.gauss(0, 0.35)); g = math.exp(rng.gauss(0, 0.08))
    edit = ("\nMULTIPLY\n" + "".join(f"  '{a}' {f:.6f} /\n" for a in ("PERMX", "PERMY", "PERMZ"))
            + f"  'PORO' {g:.6f} /\n/\n\n")
    (ds / f"NORNE_M{k:02d}.DATA").write_text(base[:m.start()] + edit + base[m.start():])
    d = out / f"M{k:02d}"; d.mkdir(parents=True, exist_ok=True)
    deck = re.sub(r"^FIELDDECK\s+\S+", f"FIELDDECK  {ds}/NORNE_M{k:02d}.DATA", nvrs, flags=re.M)
    deck = re.sub(r"^OUTDIR\s+\S+", f"OUTDIR   {d}/OUTPUT", deck, flags=re.M)
    deck = re.sub(r"^CASENAME\s+\S+", f"CASENAME NORNE_M{k:02d}", deck, flags=re.M)
    (d / "CASE.DATA").write_text(deck)
    rows.append(f"M{k:02d} {f:.6f} {g:.6f}")
(out / "members.txt").write_text("# member perm_factor poro_factor\n" + "\n".join(rows) + "\n")
print(f"wrote {N} member decks")
PY

# Simulator output goes to the Linux filesystem (SCRATCH): under WSL, writing the
# per-step state files to /mnt/<drive> made a 55 s Norne run take 140-390 s.  Only
# what the ML stages read is copied back.  NVRS_AUTOPLOT=0 skips the GIF rendering.
SCRATCH="${SCRATCH:-$HOME/resopt_ensemble}"
export NVRS_AUTOPLOT=0
run_member() {
  local k="$1" gpu="$2" d m; m="$(printf 'M%02d' "$k")"; d="$OUT/$m"
  [[ -f "$d/OUTPUT/dt_sequence.txt" ]] && { echo "$m already done"; return; }
  local s="$SCRATCH/$m"; rm -rf "$s"; mkdir -p "$s" "$d/OUTPUT"
  sed "s|^OUTDIR .*|OUTDIR   $s/OUTPUT|" "$d/CASE.DATA" > "$s/CASE.DATA"
  ( cd "$CUDA" && CUDA_VISIBLE_DEVICES="$gpu" mpirun -n 1 ./nvrs_cuda "$s/CASE.DATA" > "$d/nvrs.log" 2>&1 )
  cp -f "$s"/OUTPUT/dt_sequence.txt "$s"/OUTPUT/*.UNRST "$s"/OUTPUT/*.EGRID "$s"/OUTPUT/*.INIT         "$s"/OUTPUT/*.SMSPEC "$s"/OUTPUT/*.UNSMRY "$d/OUTPUT/" 2>/dev/null
  echo "$m on GPU $gpu: $(grep -o 'simulation finished in [0-9.]* s' "$d/nvrs.log" || echo FAILED)"
}
i=0
for ((k = 0; k < N; k++)); do
  run_member "$k" "${GPUS[$((i % ${#GPUS[@]}))]}" &
  i=$((i + 1))
  if (( i % ${#GPUS[@]} == 0 )); then wait; fi
done
wait
echo "ENSEMBLE_DONE"
