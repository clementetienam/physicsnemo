#!/usr/bin/env bash
# (user 2026-12-17) SMC, C_m only, up to 30 temperatures (stops at t = 1); after queue_cm_only.sh (SMC + aREKI) ends.
# 100 members, Inside surrogate, Ada alone, held-out residuals already on disk. Results in HM_RESULTS/SMC_CM30.
H="$(cd "$(dirname "$0")" && pwd)"; cd "$H"
echo "== waiting for queue_cm_only.sh $(date)"
while pgrep -f queue_cm_only.sh > /dev/null; do sleep 30; done
ME="++custom.INVERSE_PROBLEM.competition_settings.model_error=Yes ++custom.INVERSE_PROBLEM.competition_settings.model_error_runs=0 ++custom.INVERSE_PROBLEM.competition_settings.model_error_bias=No ++custom.INVERSE_PROBLEM.competition_settings.smc_temps=30"
echo "== SMC, C_m only, 30 temperatures, starts $(date)"
NORNE_HM_GPUS=1 BAYES_METHODS=SMC BAYES_SUFFIX=_CM30 BAYES_OV="custom.INVERSE_PROBLEM.Ensemble_size=100 $ME" \
  bash "$H/bayes_hm_running_cm30.sh" > "$H/bayes_hm_smc_cm30.log" 2>&1
echo "== SMC 30 temps exit $? $(date)"
