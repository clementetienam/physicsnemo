#!/usr/bin/env bash
# (user 2026-12-17) aREKI with model error, checked in NVRS-CUDA like the aREKI benchmark: competition on with
# aREKI as its only entrant (best member + ensemble mean run in NVRS-CUDA). After queue_cmt1.sh (SMC to t = 1).
#   1. aREKI, C = C_d + 0.05 C_m (no bias)  -> HM_RESULTS/AREKI_CMS
#   2. aREKI, C = C_d + C_m (no bias), again with the checks (the first run had none) -> HM_RESULTS/AREKI_CM
# 200 members, Inside surrogate, Ada alone, held-out residuals on disk (no new NVRS-CUDA runs for C_m).
H="$(cd "$(dirname "$0")" && pwd)"; cd "$H"
echo "== waiting for queue_cmt1.sh $(date)"
while pgrep -f "queue_cm_only.sh|queue_cmt1.sh" > /dev/null; do sleep 30; done
ME="++custom.INVERSE_PROBLEM.competition_settings.model_error=Yes ++custom.INVERSE_PROBLEM.competition_settings.model_error_runs=0 ++custom.INVERSE_PROBLEM.competition_settings.model_error_bias=No"
echo "== aREKI, 0.05 C_m, starts $(date)"
NORNE_HM_GPUS=1 BAYES_METHODS=aREKI BAYES_SUFFIX=_CMS BAYES_OV="custom.INVERSE_PROBLEM.Ensemble_size=200 $ME ++custom.INVERSE_PROBLEM.competition_settings.model_error_scale=0.05" \
  bash "$H/bayes_hm_running_areki_check.sh" > "$H/bayes_hm_areki_cms.log" 2>&1
echo "== aREKI 0.05 C_m exit $? $(date)"
echo "== aREKI, full C_m, with NVRS-CUDA checks, starts $(date)"
NORNE_HM_GPUS=1 BAYES_METHODS=aREKI BAYES_SUFFIX=_CM BAYES_OV="custom.INVERSE_PROBLEM.Ensemble_size=200 $ME" \
  bash "$H/bayes_hm_running_areki_check.sh" > "$H/bayes_hm_areki_cm2.log" 2>&1
echo "== aREKI full C_m exit $? $(date)"
