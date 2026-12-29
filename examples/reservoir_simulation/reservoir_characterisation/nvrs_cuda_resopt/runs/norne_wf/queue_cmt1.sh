#!/usr/bin/env bash
# (user 2026-12-17) SMC, C_m only, up to 60 temperatures, i.e. until t = 1 (the full posterior); after queue_cm_only.sh (SMC + aREKI) ends.
# 100 members, Inside surrogate, Ada alone, held-out residuals already on disk. Results in HM_RESULTS/SMC_CMT1.
H="$(cd "$(dirname "$0")" && pwd)"; cd "$H"
echo "== waiting for queue_cm_only.sh $(date)"
while pgrep -f queue_cm_only.sh > /dev/null; do sleep 30; done
ME="++custom.INVERSE_PROBLEM.competition_settings.model_error=Yes ++custom.INVERSE_PROBLEM.competition_settings.model_error_runs=0 ++custom.INVERSE_PROBLEM.competition_settings.model_error_bias=No ++custom.INVERSE_PROBLEM.competition_settings.smc_temps=60"
echo "== SMC, C_m only, to t = 1, starts $(date)"
NORNE_HM_GPUS=1 BAYES_METHODS=SMC BAYES_SUFFIX=_CMT1 BAYES_OV="custom.INVERSE_PROBLEM.Ensemble_size=100 $ME" \
  bash "$H/bayes_hm_running_cmt1.sh" > "$H/bayes_hm_smc_cmt1.log" 2>&1
echo "== SMC to t = 1 exit $? $(date)"
