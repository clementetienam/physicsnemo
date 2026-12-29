#!/usr/bin/env bash
# (user 2026-12-17) aREKI with model error, after SMC with model error: waits for that run, then starts.
# 200 members and the Inside surrogate like the aREKI HM; results in HM_RESULTS/AREKI_ME; report bayes.html.
H="$(cd "$(dirname "$0")" && pwd)"; cd "$H"
echo "== waiting for SMC with model error to finish $(date)"
while pgrep -f bayes_hm_running_me.sh > /dev/null; do sleep 30; done
echo "== aREKI with model error starts $(date)"
BAYES_METHODS=aREKI BAYES_SUFFIX=_ME \
BAYES_OV="custom.INVERSE_PROBLEM.Ensemble_size=200 ++custom.INVERSE_PROBLEM.competition_settings.model_error=Yes" \
  bash "$H/bayes_hm_running_areki_me.sh" > "$H/bayes_hm_areki_me.log" 2>&1
echo "== aREKI with model error exit $? $(date)"
