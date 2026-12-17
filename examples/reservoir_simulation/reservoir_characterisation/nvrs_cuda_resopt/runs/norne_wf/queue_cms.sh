#!/usr/bin/env bash
# (user 2026-12-17) aREKI with a smaller model error, C = C_d + 0.05 C_m (no bias), so it fits tighter than with
# the full C_m (which stopped it after 3 iterations at ~0.3 RMSE). Runs after queue_cmt1.sh (SMC to t = 1).
# 200 members, Inside surrogate, Ada alone, held-out residuals on disk. Results in HM_RESULTS/AREKI_CMS.
H="$(cd "$(dirname "$0")" && pwd)"; cd "$H"
echo "== waiting for queue_cm_only.sh and queue_cmt1.sh $(date)"
while pgrep -f "queue_cm_only.sh|queue_cmt1.sh" > /dev/null; do sleep 30; done
ME="++custom.INVERSE_PROBLEM.competition_settings.model_error=Yes ++custom.INVERSE_PROBLEM.competition_settings.model_error_runs=0 ++custom.INVERSE_PROBLEM.competition_settings.model_error_bias=No ++custom.INVERSE_PROBLEM.competition_settings.model_error_scale=0.05"
echo "== aREKI, 0.05 C_m, starts $(date)"
NORNE_HM_GPUS=1 BAYES_METHODS=aREKI BAYES_SUFFIX=_CMS BAYES_OV="custom.INVERSE_PROBLEM.Ensemble_size=200 $ME" \
  bash "$H/bayes_hm_running_cms.sh" > "$H/bayes_hm_areki_cms.log" 2>&1
echo "== aREKI 0.05 C_m exit $? $(date)"
