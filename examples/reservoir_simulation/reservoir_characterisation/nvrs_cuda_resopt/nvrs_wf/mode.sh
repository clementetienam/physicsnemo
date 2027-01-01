# mode.sh -- sourced by run_all.sh and env.sh.  What the surrogate learns from: TRAIN_MODE in the shell, else
# training_mode in DECK_CONFIG.yaml.  The last mode used is kept in nvrs_wf/.done/.mode, so that a restart without
# TRAIN_MODE stops instead of starting the other training.
check_mode() {
  local top yaml last="" last_yaml="" note
  top="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; note="$top/nvrs_wf/.done/.mode"
  yaml=$(sed -n 's/^ *training_mode: *"\{0,1\}\([a-z_]*\).*/\1/p' "$top/surrogate/src/conf/DECK_CONFIG.yaml" | head -1)
  yaml=${yaml:-data_physics}
  case "${TRAIN_MODE:-$yaml}" in
    data|physics|data_physics) ;;
    *) echo "TRAIN_MODE is \"${TRAIN_MODE:-$yaml}\"; it must be physics, data or data_physics" >&2; return 2 ;;
  esac
  if [[ -z "${TRAIN_MODE:-}" ]]; then
    if [[ -f "$note" ]]; then read -r last last_yaml < "$note" || true
    elif ls "$top"/surrogate/MODELS/PHYSICS_ONLY/checkpoints/*/last.pth > /dev/null 2>&1; then last=physics last_yaml=$yaml; fi
    if [[ -n "$last" && "$last" != "$yaml" && "$last_yaml" == "$yaml" ]]; then
      { echo "STOPPED, nothing was changed: the last run here learned from \"$last\", but DECK_CONFIG.yaml says \"$yaml\"."
        echo "  to go on with the last run :  TRAIN_MODE=$last bash nvrs_wf.sh ${1:-all}"
        echo "  to use the other one       :  TRAIN_MODE=$yaml bash nvrs_wf.sh ${1:-all}"; } >&2
      return 2
    fi
  fi
  mkdir -p "$top/nvrs_wf/.done"; echo "${TRAIN_MODE:-$yaml} $yaml" > "$note"
}
