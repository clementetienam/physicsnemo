#!/usr/bin/env bash
# 2026-12-17 (user): Bayesian history matching from the prior on the Inside surrogate (well models chosen inside
# the history): tempered SMC with pCN moves, pCN-MCMC and random-walk MCMC, each alone (competition "No"), one
# after the other, with the same data, Cd, permeability floor and NVRS-CUDA check as the aREKI runs.
# Results: surrogate/RESULTS/HM_RESULTS_{SMC,PCN,MCMC}; then bayes_hm_report.py compares them with aREKI.
# BAYES_METHODS picks the methods (default "SMC pCN MCMC"); HM_RESULTS (what placement reads) is kept aside
# and put back at the end.  Log: bayes_hm.log, one log per method bayes_<method>.log
H="$(cd "$(dirname "$0")" && pwd)"; R="$(cd "$H/../.." && pwd)"
cd "$H"; source /root/physicsnemo_venv/bin/activate
S="$R/surrogate/RESULTS"; KEEP="$S/HM_RESULTS_kept_by_bayes"
if [[ -d "$S/HM_RESULTS" && ! -d "$KEEP" ]]; then mv "$S/HM_RESULTS" "$KEEP"; fi
restore() { [[ -d "$S/HM_RESULTS" ]] && mv "$S/HM_RESULTS" "$S/stale_HM_RESULTS_bayes_$(date +%m%d_%H%M)"; [[ -d "$KEEP" ]] && mv "$KEEP" "$S/HM_RESULTS"; }
trap restore EXIT
export NORNE_HM_KMIN=${NORNE_HM_KMIN:-1.0}
export NORNE_OIL_FROM=$(python -c "import json; print(json.load(open('$S/OOT/oil_source.json'))['winner'])" 2>/dev/null || echo head)
echo "== Bayesian HM from the prior on the Inside surrogate, $(date)"
export BAYES_OV="${BAYES_OV:-custom.INVERSE_PROBLEM.Ensemble_size=${BAYES_N:-100}}"   # (user 12-17) 100 particles
for m in ${BAYES_METHODS:-SMC}; do   # (user 2026-12-17: SMC alone; pCN and MCMC optional)
  M=$(echo $m | tr a-z A-Z)${BAYES_SUFFIX:-}   # BAYES_SUFFIX=_ME: SMC with model error -> HM_RESULTS_SMC_ME (user 12-17)
  echo "== $m${BAYES_SUFFIX:-} starts $(date)"; t0=$(date +%s)
  # (user 2026-12-17) each sampler's results live in HM_RESULTS/<method> (HM_RESULTS/SMC, HM_RESULTS/SMC_ME),
  # beside the aREKI results placement reads; while it runs, HM_RESULTS (aREKI) is kept aside in $KEEP
  # [[ -d "$S/HM_RESULTS_$M" ]] && mv "$S/HM_RESULTS_$M" "$S/stale_HM_RESULTS_${M}_$(date +%m%d_%H%M)"
  [[ -d "$KEEP/$M" ]] && mv "$KEEP/$M" "$S/stale_HM_RESULTS_${M}_$(date +%m%d_%H%M)"
  HM_OV="custom.INVERSE_PROBLEM.assimilation=$m custom.INVERSE_PROBLEM.competition=No ${BAYES_OV:-}" \
  NORNE_WELL_CHOICE="$H/well_models_110/well_model_choice_oot_inside.json" DONE_TAG="bayes_$m" \
    SKIP=' plot_metrics_run.py moe_ccr.py inference.py all_steps make_true_data.py placement ' \
    bash "$H/post_train.sh" > "$H/bayes_${m}${BAYES_SUFFIX:-}.log" 2>&1
  rc=$?; t1=$(date +%s)
  echo "== $m${BAYES_SUFFIX:-} exit $rc, wall $((t1 - t0)) s $(date)"
  # [[ -d "$S/HM_RESULTS" ]] && mv "$S/HM_RESULTS" "$S/HM_RESULTS_$M"
  if [[ -d "$S/HM_RESULTS" ]]; then if [[ -d "$KEEP" ]]; then mv "$S/HM_RESULTS" "$KEEP/$M"; else mv "$S/HM_RESULTS" "$S/HM_RESULTS_$M"; fi; fi
done
restore; trap - EXIT
python "$H/bayes_hm_report.py" && echo "== report: runs/norne_wf/reports/bayes.html"
echo "== Bayesian HM done $(date)"
