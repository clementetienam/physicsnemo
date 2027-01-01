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

# =============================================================================
# install.sh -- everything resopt needs, from nothing but this folder.
# =============================================================================
#
#     ./install.sh               # every part; only what is missing
#     ./install.sh python        # just one part: python | surrogate | nvrs | data | check
#     ./install.sh nvrs data     # several parts, in this order
#
# Parts
#   python     .venv with PyTorch (CUDA 12.8 wheels) and requirements.txt
#   surrogate  PhysicsNeMo and the Norne surrogate's packages, into the same .venv
#              (scripts/install_physicsnemo.sh)
#   nvrs     NVRS-CUDA from simulator/, built with HYPRE, AmgX, Ginkgo and
#            OPM Flow from source (scripts/install_nvrs.sh; 30-90 min the first time)
#   data     Equinor's open Norne model (scripts/get_norne.sh, about 50 MB) and a
#            runnable copy of decks/NORNE.DATA in $RESOPT_HOME/decks
#   check    what is ready: GPUs, compilers, binaries, data, Python packages
#
# Everything fetched or built goes under RESOPT_HOME (default ~/.resopt); this folder
# is only read.  Safe to re-run after a failure: each part resumes.
#
# Environment: RESOPT_HOME, RESOPT_NVRS_HOME, NVRS_SRC, TENSORCORE,
#              TORCH_INDEX (default https://download.pytorch.org/whl/cu128)
# =============================================================================
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# RESOPT_HOME: inside this folder (gitignored), or ~/.resopt for a checkout on a Windows drive (WSL)
_R="$(cd "$(dirname "${BASH_SOURCE[0]}")/." && pwd)"; case "$_R" in /mnt/*) _H="$HOME/.resopt" ;; *) _H="$_R/.resopt" ;; esac
export RESOPT_HOME="${RESOPT_HOME:-$_H}"
# A simulator already built in simulator/ (by nvrs.sh install) is used as it is, instead of a second build.
_cu=full_reservoir_simulator/GPU_reservoir_simulator/cuda/nvrs_cuda
if [[ -z "${RESOPT_NVRS_HOME:-}" && ! -x "$RESOPT_HOME/nvrs/$_cu" && -x "$ROOT/simulator/$_cu" ]]; then RESOPT_NVRS_HOME="$ROOT/simulator"; fi
NVRS_HOME="${RESOPT_NVRS_HOME:-$RESOPT_HOME/nvrs}"
CUDA_DIR="$NVRS_HOME/full_reservoir_simulator/GPU_reservoir_simulator/cuda"
VENV="${RESOPT_VENV:-$ROOT/.venv}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
# A container whose own python3 already has PyTorch and PhysicsNeMo is used as it is: no .venv is made.
SYS=0; PYBIN="$VENV/bin/python"
if [[ ! -e "$VENV" ]] && python3 -c "import torch, physicsnemo" >/dev/null 2>&1; then SYS=1; PYBIN="$(command -v python3)"; fi

G='\033[0;32m'; Y='\033[1;33m'; R='\033[0;31m'; C='\033[0;36m'; B='\033[1m'; N='\033[0m'
ok()   { echo -e "${G}[OK]${N}    $*"; }
warn() { echo -e "${Y}[WARN]${N}  $*"; }
err()  { echo -e "${R}[ERROR]${N} $*" >&2; }
head_() { echo; echo -e "${B}${C}== $* ==${N}"; }

PARTS=("$@"); [[ ${#PARTS[@]} -eq 0 ]] && PARTS=(python surrogate nvrs data check)
for p in "${PARTS[@]}"; do
  case "$p" in python|surrogate|nvrs|data|check) ;; -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
    *) err "unknown part '$p' (python | surrogate | nvrs | data | check)"; exit 2 ;; esac
done

part_python() {
  head_ "Python environment ($VENV)"
  command -v python3 >/dev/null || { err "python3 not found"; return 1; }
  if [[ $SYS == 1 ]]; then ok "using this container's own Python ($PYBIN), which has PyTorch and PhysicsNeMo"; return 0; fi
  if [[ ! -f "$VENV/bin/activate" ]]; then
    python3 -m venv "$VENV" || { err "python3 -m venv failed (apt install python3-venv)"; return 1; }
  fi
  "$VENV/bin/pip" install -q --upgrade pip || return 1
  if "$VENV/bin/python" -c "import torch" 2>/dev/null; then
    ok "torch $("$VENV/bin/python" -c 'import torch; print(torch.__version__)') already installed"
  else
    "$VENV/bin/pip" install -q torch torchvision --index-url "$TORCH_INDEX" || { err "torch install failed"; return 1; }
  fi
  "$VENV/bin/pip" install -q -r "$ROOT/requirements.txt" || { err "requirements install failed"; return 1; }
  ok "$("$VENV/bin/python" --version), packages from requirements.txt"
}

part_surrogate() {
  head_ "PhysicsNeMo and the Norne surrogate's packages ($VENV)"
  if [[ $SYS == 1 ]]; then
    local miss; miss="$("$PYBIN" - <<'PY'
import importlib.util as u
P = {"hydra": "hydra-core", "omegaconf": "omegaconf", "gpytorch": "gpytorch", "sklearn": "scikit-learn", "xgboost": "xgboost", "mpslib": "scikit-mps",
     "pyDOE": "pyDOE", "kneed": "kneed", "FyeldGenerator": "FyeldGenerator", "gstools": "gstools", "mlflow": "mlflow", "skimage": "scikit-image",
     "openpyxl": "openpyxl", "joblib": "joblib", "pandas": "pandas", "scipy": "scipy", "matplotlib": "matplotlib", "PIL": "pillow", "cpuinfo": "py-cpuinfo",
     "filelock": "filelock", "fastapi": "fastapi", "uvicorn": "uvicorn", "ruamel": "ruamel.yaml", "yaml": "pyyaml", "h5py": "h5py", "pyvista": "pyvista"}
print(" ".join(p for m, p in P.items() if u.find_spec(m) is None))
PY
)"
    if [[ -n "$miss" ]]; then "$PYBIN" -m pip install -q $miss || { err "could not add: $miss"; return 1; }; ok "added to the container's Python: $miss"
    else ok "every package is already in the container's Python"; fi
    return 0
  fi
  [[ -f "$VENV/bin/activate" ]] || part_python || return 1
  if "$VENV/bin/python" -c "import torchvision, hydra, gstools, mlflow, mpslib; from physicsnemo.models.fno import FNO" >/dev/null 2>&1; then
    ok "physicsnemo $("$VENV/bin/python" -c 'import physicsnemo; print(physicsnemo.__version__)') already installed"
    return 0
  fi
  PHYSICSNEMO_VENV="$VENV" bash "$ROOT/scripts/install_physicsnemo.sh"
}

part_nvrs() {
  head_ "NVRS-CUDA and solver stack ($NVRS_HOME)"
  if [[ "$NVRS_HOME" == "$ROOT/simulator" && -x "$CUDA_DIR/nvrs_cuda" ]]; then
    # make compiles again only what a git pull changed
    local was log="$CUDA_DIR/rebuild.log"; was=$(stat -c %Y "$CUDA_DIR/nvrs_cuda")
    if ! ( source "$ROOT/scripts/nvrs_env.sh"; cd "$CUDA_DIR" && make -j"$(nproc)" TENSORCORE=0 ) > "$log" 2>&1; then
      err "NVRS-CUDA did not rebuild from the present source, see $log"; return 1; fi
    if [[ $(stat -c %Y "$CUDA_DIR/nvrs_cuda") == "$was" ]]; then ok "already built in simulator/, up to date"
    else ok "rebuilt in simulator/: its source had changed"; fi
    return 0
  fi
  bash "$ROOT/scripts/install_nvrs.sh"
}

part_data() {
  head_ "Norne data ($RESOPT_HOME/data/NORNE)"
  bash "$ROOT/scripts/get_norne.sh" || return 1
  mkdir -p "$RESOPT_HOME/decks"
  for d in "$ROOT"/decks/*.DATA; do
    sed "s#^FIELDDECK\([[:space:]]\+\)\([^/[:space:]][^[:space:]]*\)#FIELDDECK\1$RESOPT_HOME/data/\2#" "$d" \
      | sed 's/\r$//' > "$RESOPT_HOME/decks/$(basename "$d")"
  done
  ok "runnable decks in $RESOPT_HOME/decks: $(cd "$RESOPT_HOME/decks" && ls *.DATA | tr '\n' ' ')"
}

part_check() {
  head_ "What is ready"
  local rc=0
  if command -v nvidia-smi >/dev/null; then
    while IFS=, read -r i n m c; do ok "GPU $i:$n,$m MiB, compute capability$c"; done \
      < <(nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader)
  else err "nvidia-smi: no GPU driver visible"; rc=1; fi
  command -v nvcc   >/dev/null && ok "nvcc $(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')" || warn "nvcc not on PATH"
  command -v mpirun >/dev/null && ok "mpirun $(mpirun --version 2>/dev/null | head -1)" || warn "mpirun not on PATH"
  for b in nvrs_cuda nvrs_cuda_fp64 nvrs_cuda_tc; do
    [[ -x "$CUDA_DIR/$b" ]] && ok "$b" || warn "$b not built ($CUDA_DIR)"
  done
  [[ -x "$CUDA_DIR/nvrs_cuda" ]] || rc=1
  [[ -s "$RESOPT_HOME/data/NORNE/NORNE_ATW2013.DATA" ]] && ok "Norne data" || { warn "Norne data missing (./install.sh data)"; rc=1; }
  if [[ -x "$PYBIN" ]]; then
    "$PYBIN" - <<'PY' || rc=1
import importlib.util
miss = [m for m in ("torch", "numpy", "scipy", "sklearn", "fastapi", "ruamel.yaml", "physicsnemo", "hydra") if importlib.util.find_spec(m) is None]
import torch
print(f"\033[0;32m[OK]\033[0m    torch {torch.__version__}, CUDA {torch.cuda.is_available()}, {torch.cuda.device_count()} GPU(s)")
if miss:
    print("\033[0;31m[ERROR]\033[0m missing Python packages:", ", ".join(miss)); raise SystemExit(1)
PY
  else warn "no .venv yet (./install.sh python)"; rc=1; fi
  return $rc
}

rc=0
for p in "${PARTS[@]}"; do "part_$p" || { err "part '$p' failed"; rc=1; [[ $p != check ]] && break; }; done
echo
if [[ $rc == 0 ]]; then
  ok "done.  Next:  source .venv/bin/activate && ./startup.sh --gui"
else
  err "not complete; fix the error above and run ./install.sh again (it resumes)"
fi
exit $rc
