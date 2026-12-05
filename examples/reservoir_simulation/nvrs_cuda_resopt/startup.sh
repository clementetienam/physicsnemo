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

# =============================================================================
# startup.sh — NVRS_CUDA_RESOPT: install what is missing, then launch
# =============================================================================
#
#     ./startup.sh                      # install what is missing, then run every stage
#     ./startup.sh --gui                # install what is missing, then open the app (http://127.0.0.1:8770)
#     ./startup.sh regression solvers   # install what is missing, then run only these stages
#     ./startup.sh --list               # what each stage does
#     source ./startup.sh ...           # same, and leave the venv active in this shell
#
# Steps:
#   [1] Install    ./install.sh for whatever is missing: .venv, PhysicsNeMo, NVRS-CUDA (simulator/
#                  built under $RESOPT_HOME/nvrs), the Norne data ($RESOPT_HOME/data/NORNE)
#   [2] Activate   the venv; works whether this file is sourced or executed
#   [3] Launch     resopt pipeline stages, or the browser app
#
# resopt needs nothing beside this folder.  Everything it fetches or builds lives under
# RESOPT_HOME (default ~/.resopt).
#
# Environment: RESOPT_HOME, RESOPT_SKIP_INSTALL=1, RESOPT_PORT=8770 (and install.sh's own)
# =============================================================================

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'
MAGENTA='\033[0;35m'; BOLD='\033[1m'; RESET='\033[0m'
log_info()  { echo -e "${CYAN}[INFO]${RESET}  $*"; }
log_ok()    { echo -e "${GREEN}[OK]${RESET}    $*"; }
log_warn()  { echo -e "${YELLOW}[WARN]${RESET}  $*"; }
log_error() { echo -e "${RED}[ERROR]${RESET} $*" >&2; }
log_step()  { echo -e "${MAGENTA}[STEP]${RESET}  $*"; }
log_section() {
  local line; line=$(printf '%*s' 70 '' | tr ' ' '─')
  echo; echo -e "${BOLD}${CYAN}${line}${RESET}"
  printf "${BOLD}${CYAN}  %-68s${RESET}\n" "$1"
  echo -e "${BOLD}${CYAN}${line}${RESET}"
}

# Sourced or executed: stop with the right verb either way.
(return 0 2>/dev/null) && SOURCED=1 || SOURCED=0
die() { log_error "$1"; if [[ $SOURCED == 1 ]]; then return 1; else exit 1; fi; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# RESOPT_HOME: inside this folder (gitignored), or ~/.resopt for a checkout on a Windows drive (WSL)
_R="$(cd "$(dirname "${BASH_SOURCE[0]}")/." && pwd)"; case "$_R" in /mnt/*) _H="$HOME/.resopt" ;; *) _H="$_R/.resopt" ;; esac
export RESOPT_HOME="${RESOPT_HOME:-$_H}"
NVRS_HOME="${RESOPT_NVRS_HOME:-$RESOPT_HOME/nvrs}"
CUDA_DIR="$NVRS_HOME/full_reservoir_simulator/GPU_reservoir_simulator/cuda"
VENV="${RESOPT_VENV:-$ROOT/.venv}"
T0=$(date +%s)
elapsed() { local s=$(( $(date +%s) - T0 )); printf '%02d:%02d:%02d' $((s/3600)) $((s%3600/60)) $((s%60)); }

GUI=0; STAGES=()
for a in "$@"; do
  case "$a" in
    --gui) GUI=1 ;;
    --list) STAGES=(list) ;;
    -h|--help) sed -n '2,22p' "${BASH_SOURCE[0]}"; [[ $SOURCED == 1 ]] && return 0 || exit 0 ;;
    *) STAGES+=("$a") ;;
  esac
done
[[ ${#STAGES[@]} -eq 0 && $GUI == 0 ]] && STAGES=(all)

log_section "NVRS_CUDA_RESOPT"
log_info "Project     : $ROOT"
log_info "RESOPT_HOME : $RESOPT_HOME"
log_info "Started at  : $(date '+%Y-%m-%d %H:%M:%S')   host $(hostname)"

# ── Step 1: install what is missing ──────────────────────────────────────────
log_section "Step 1 — Install what is missing"
need=()
[[ -f "$VENV/bin/activate" ]] || need+=(python)
"$VENV/bin/python" -c "import physicsnemo, hydra" 2>/dev/null || need+=(surrogate)
[[ -x "$CUDA_DIR/nvrs_cuda" ]] || need+=(nvrs)
[[ -s "$RESOPT_HOME/data/NORNE/NORNE_ATW2013.DATA" && -f "$RESOPT_HOME/decks/NORNE.DATA" ]] || need+=(data)
if [[ -n "${RESOPT_SKIP_INSTALL:-}" ]]; then
  log_warn "RESOPT_SKIP_INSTALL set — skipping."
elif [[ ${#need[@]} -eq 0 ]]; then
  log_ok "venv, nvrs_cuda and the Norne data are present — skipping."
else
  log_step "./install.sh ${need[*]}"
  bash "$ROOT/install.sh" "${need[@]}" || die "install failed; fix the error above and run again (it resumes)"
fi

# ── Step 2: activate ─────────────────────────────────────────────────────────
log_section "Step 2 — Activating"
# shellcheck source=/dev/null
source "$VENV/bin/activate" || die "no venv at $VENV"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
# shellcheck source=/dev/null
source "$ROOT/scripts/nvrs_env.sh"
log_ok "$(python --version) at $(command -v python); NVRS in $NVRS_CUDA_DIR"

# ── Step 3: launch ───────────────────────────────────────────────────────────
log_section "Step 3 — Launch"
cd "$ROOT" || die "cannot cd to $ROOT"
rc=0
if [[ $GUI == 1 ]]; then
  # In the container the app listens on 8765, which build_container.sh publishes as the host's 8770.
  if [[ -n "${NVRS_IN_CONTAINER:-}" ]]; then PORT="${RESOPT_PORT:-8765}"; else PORT="${RESOPT_PORT:-8770}"; fi
  log_step "App on http://127.0.0.1:8770 on this machine  (Ctrl+C to stop)"
  python -m resopt.app.server --port "$PORT"; rc=$?
else
  for st in "${STAGES[@]}"; do
    log_step "python -m resopt.pipeline $st"
    python -m resopt.pipeline "$st"; rc=$?
    [[ $rc -ne 0 ]] && { log_error "stage $st exited with $rc"; break; }
  done
fi

log_section "Done"
[[ $rc -eq 0 ]] && log_ok "All requested stages finished." || log_warn "Finished with errors (rc=$rc)."
log_ok "Total elapsed: $(elapsed)"
[[ $SOURCED == 1 ]] && log_info "The venv is still active in this shell (deactivate to leave)."
[[ $SOURCED == 1 ]] && return $rc || exit $rc
