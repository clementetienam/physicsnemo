#!/usr/bin/env bash
# =============================================================================
# startup.sh — NVRS_CUDA_RESOPT: bootstrap and launch, in one command
# =============================================================================
#
#     ./startup.sh                      # set up what is missing, then run every stage
#     ./startup.sh --gui                # set up, then open the app (http://127.0.0.1:8770)
#     ./startup.sh regression solvers   # set up, then run only these stages
#     ./startup.sh --list               # what each stage does
#     source ./startup.sh ...           # same, and leave the venv active in this shell
#
# Steps:
#   [1] Python environment   .venv with torch (CUDA) and the app's packages — only if missing
#   [2] Activate             works whether this file is sourced or executed
#   [3] NVRS stack           HYPRE, AmgX, Ginkgo, OPM Flow, nvrs_cuda (+tc, +fp64), built on
#                            this machine's GPU with the resopt patch — only what is missing
#   [4] Launch               resopt pipeline stages, or the browser app
#
# Same shape as norne/scripts/docker/startup.sh, with two changes: nothing is rebuilt
# when it is already there (that script rebuilds OPM on every launch), and errors stop
# the script cleanly whether it was sourced or run.
#
# Environment: RESOPT_SKIP_BUILD=1, RESOPT_FORCE_BUILD=1, RESOPT_PORT=8770,
#              NVRS_BUILD_DIR (default ~/nvrs_build: an ext4 copy of the simulator)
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
SIM="$(cd "$ROOT/../reservoir_simulator" 2>/dev/null && pwd)"
NORNE="$(cd "$ROOT/../norne" 2>/dev/null && pwd)"
BUILD="${NVRS_BUILD_DIR:-$HOME/nvrs_build}"
VENV="$ROOT/.venv-linux"
T0=$(date +%s)
elapsed() { local s=$(( $(date +%s) - T0 )); printf '%02d:%02d:%02d' $((s/3600)) $((s%3600/60)) $((s%60)); }
step_time() { local s=$(( $(date +%s) - $1 )); printf '%02d:%02d' $((s/60)) $((s%60)); }

GUI=0; STAGES=()
for a in "$@"; do
  case "$a" in
    --gui) GUI=1 ;;
    --list) STAGES=(list) ;;
    -h|--help) sed -n '2,26p' "${BASH_SOURCE[0]}"; [[ $SOURCED == 1 ]] && return 0 || exit 0 ;;
    *) STAGES+=("$a") ;;
  esac
done
[[ ${#STAGES[@]} -eq 0 && $GUI == 0 ]] && STAGES=(all)

log_section "NVRS_CUDA_RESOPT — Automated Startup"
log_info "Project root : $ROOT"
log_info "Simulator    : ${SIM:-missing}"
log_info "Norne        : ${NORNE:-missing}"
log_info "Started at   : $(date '+%Y-%m-%d %H:%M:%S')   host $(hostname)"

log_section "Validating"
[[ -n "$SIM" && -d "$SIM/full_reservoir_simulator" ]] || die "reservoir_simulator/ not found beside this folder"
[[ -f "$ROOT/patches/nvrs_cuda_resopt.patch" ]] || die "patches/nvrs_cuda_resopt.patch missing"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found: no GPU driver visible"
while IFS=, read -r i n m c; do log_ok "GPU $i:$n,$m MiB, sm_${c// /}"; done \
  < <(nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader | tr -d '.')
command -v nvcc >/dev/null || { [[ -x /usr/local/cuda/bin/nvcc ]] && export PATH=/usr/local/cuda/bin:$PATH; }
command -v nvcc >/dev/null && log_ok "nvcc $(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')" || log_warn "nvcc not found: step 3 will fail"
command -v mpicxx >/dev/null && log_ok "MPI  $(mpicxx --showme:version 2>/dev/null | head -1)" || log_warn "mpicxx not found"

# ── Step 1: Python environment ───────────────────────────────────────────────
log_section "Step 1 — Python environment"
s=$(date +%s)
if [[ -f "$VENV/bin/activate" ]]; then
  log_ok "$(basename "$VENV") exists — skipping."
else
  log_step "Creating $VENV"
  python3 -m venv "$VENV" || die "python3 -m venv failed (apt install python3-venv)"
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cu128 || die "torch install failed"
  "$VENV/bin/pip" install -q -r "$ROOT/requirements.txt" || die "requirements install failed"
fi
log_ok "Step 1 completed in $(step_time $s)"

# ── Step 2: Activate ─────────────────────────────────────────────────────────
log_section "Step 2 — Activating"
# shellcheck source=/dev/null
source "$VENV/bin/activate"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
log_ok "$(python --version) at $(command -v python)"
python -c "import torch; print('       torch', torch.__version__, 'CUDA', torch.cuda.is_available(), torch.cuda.device_count(), 'GPU(s)')"

# ── Step 3: NVRS stack ───────────────────────────────────────────────────────
log_section "Step 3 — NVRS-CUDA stack"
s=$(date +%s)
CUDA_DIR="$BUILD/full_reservoir_simulator/GPU_reservoir_simulator/cuda"
need=0
for b in nvrs_cuda nvrs_cuda_tc nvrs_cuda_fp64; do [[ -x "$CUDA_DIR/$b" ]] || need=1; done
if [[ -n "${RESOPT_SKIP_BUILD:-}" ]]; then
  log_warn "RESOPT_SKIP_BUILD set — skipping."
elif [[ $need == 0 && -z "${RESOPT_FORCE_BUILD:-}" ]]; then
  log_ok "nvrs_cuda, nvrs_cuda_tc, nvrs_cuda_fp64 present in $CUDA_DIR — skipping."
else
  log_step "scripts/build_nvrs.sh  (sync to ext4, apply the resopt patch, nvrs.sh install; resumes after a failure)"
  FORCE="${RESOPT_FORCE_BUILD:-}" NVRS_BUILD_DIR="$BUILD" bash "$ROOT/scripts/build_nvrs.sh" || log_warn "install reported failures; see above"
fi
for b in nvrs_cuda nvrs_cuda_tc nvrs_cuda_fp64; do
  [[ -x "$CUDA_DIR/$b" ]] && log_ok "$b" || log_warn "$b not built"
done
export RESOPT_NVRS="$BUILD"
log_ok "Step 3 completed in $(step_time $s)"

# ── Step 4: Launch ───────────────────────────────────────────────────────────
log_section "Step 4 — Launch"
cd "$ROOT" || die "cannot cd to $ROOT"
rc=0
if [[ $GUI == 1 ]]; then
  log_step "App on http://127.0.0.1:${RESOPT_PORT:-8770}  (Ctrl+C to stop)"
  python -m resopt.app.server --port "${RESOPT_PORT:-8770}"; rc=$?
else
  for st in "${STAGES[@]}"; do
    log_step "python -m resopt.pipeline $st"
    python -m resopt.pipeline "$st"; rc=$?
    [[ $rc -ne 0 ]] && { log_error "stage $st exited with $rc"; break; }
  done
fi

log_section "Startup Complete"
[[ $rc -eq 0 ]] && log_ok "All requested stages finished." || log_warn "Finished with errors (rc=$rc)."
log_ok "Total elapsed: $(elapsed)"
[[ $SOURCED == 1 ]] && log_info "The venv is still active in this shell (deactivate to leave)."
[[ $SOURCED == 1 ]] && return $rc || exit $rc
