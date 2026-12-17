#!/usr/bin/env bash
# (user 2026-12-17) SMC with C_m only (no bias), 25 temperatures, 5 pCN moves per temperature, acceptance target
# 0.15 and step floor 0.02, so the late temperatures explore instead of only resampling (the 25-temperature run with
# 2 moves let beta fall to 0.04 and its mean got worse). After queue_areki_cm.sh, before placement.
# 100 members, Inside surrogate, Ada alone, held-out residuals on disk. Results in HM_RESULTS/SMC_CMX.
H="$(cd "$(dirname "$0")" && pwd)"; cd "$H"
echo "== waiting for queue_areki_cm.sh $(date)"
while pgrep -f "queue_cm_only.sh|queue_cmt1.sh|queue_areki_cm.sh" > /dev/null; do sleep 30; done
S="++custom.INVERSE_PROBLEM.competition_settings"
ME="$S.model_error=Yes $S.model_error_runs=0 $S.model_error_bias=No $S.smc_temps=25 $S.smc_moves=5 $S.smc_target=0.15 $S.smc_beta_min=0.02"
echo "== SMC, C_m only, 25 temps x 5 moves, starts $(date)"
NORNE_HM_GPUS=1 BAYES_METHODS=SMC BAYES_SUFFIX=_CMX BAYES_OV="custom.INVERSE_PROBLEM.Ensemble_size=100 $ME" \
  bash "$H/bayes_hm_running_smcx.sh" > "$H/bayes_hm_smc_cmx.log" 2>&1
echo "== SMC 25 x 5 exit $? $(date)"
