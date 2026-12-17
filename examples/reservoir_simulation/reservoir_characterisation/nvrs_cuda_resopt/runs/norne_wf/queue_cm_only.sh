#!/usr/bin/env bash
# (user 2026-12-17) model error as C_m only (no bias): SMC (100 members) then aREKI (200 members), Inside
# surrogate, Ada alone; residuals from the 10 held-out members already in RESULTS/MODEL_ERROR (no new NVRS runs).
# Results in HM_RESULTS/SMC_CM and HM_RESULTS/AREKI_CM; bayes.html rebuilt after each.
H="$(cd "$(dirname "$0")" && pwd)"; cd "$H"
ME="++custom.INVERSE_PROBLEM.competition_settings.model_error=Yes ++custom.INVERSE_PROBLEM.competition_settings.model_error_runs=0 ++custom.INVERSE_PROBLEM.competition_settings.model_error_bias=No"
echo "== SMC, C_m only, starts $(date)"
NORNE_HM_GPUS=1 BAYES_METHODS=SMC BAYES_SUFFIX=_CM BAYES_OV="custom.INVERSE_PROBLEM.Ensemble_size=100 $ME" \
  bash "$H/bayes_hm_running_cm.sh" > "$H/bayes_hm_smc_cm.log" 2>&1
echo "== SMC exit $? $(date)"
echo "== aREKI, C_m only, starts $(date)"
NORNE_HM_GPUS=1 BAYES_METHODS=aREKI BAYES_SUFFIX=_CM BAYES_OV="custom.INVERSE_PROBLEM.Ensemble_size=200 $ME" \
  bash "$H/bayes_hm_running_cm.sh" > "$H/bayes_hm_areki_cm.log" 2>&1
echo "== aREKI exit $? $(date)"
