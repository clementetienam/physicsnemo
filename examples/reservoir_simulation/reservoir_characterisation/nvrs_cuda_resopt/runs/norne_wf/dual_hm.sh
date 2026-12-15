#!/usr/bin/env bash
# Out-of-time on held-out members -> the AI and the analytical HM combos (oot_pick.py) -> two history matches,
# one per combo, one after the other, each timed.  Results: surrogate/RESULTS/HM_RESULTS_{AI,ANALYTIC};
# timings: surrogate/RESULTS/HM_DUAL/timing.json.  Log: dual_hm.log
H="$(cd "$(dirname "$0")" && pwd)"; R="$(cd "$H/../.." && pwd)"
cd "$H"; source /root/physicsnemo_venv/bin/activate
while pgrep -f "oot_members.sh" >/dev/null || pgrep -f "oot_extrapolate.py" >/dev/null; do sleep 20; done
echo "== dual HM starts $(date)"
# python oot_pick.py "${OOT_END_DAY:-3650}" || { echo "== combo pick failed"; exit 1; }
python oot_pool.py "${OOT_END_DAY:-3650}" || { echo "== combo pick failed"; exit 1; }
mkdir -p "$R/surrogate/RESULTS/HM_DUAL"
if [[ -d "$R/surrogate/RESULTS/HM_RESULTS" ]]; then
  mv "$R/surrogate/RESULTS/HM_RESULTS" "$R/surrogate/RESULTS/stale_HM_RESULTS_$(date +%m%d_%H%M)"
fi
T="$R/surrogate/RESULTS/HM_DUAL/timing.tsv"; : > "$T"
for tag in ai analytic; do
  TAG=$(echo $tag | tr a-z A-Z)
  echo "== HM with the $TAG combo starts $(date)"
  t0=$(date +%s)
  NORNE_WELL_CHOICE="$H/well_models_110/well_model_choice_oot_${tag}.json" DONE_TAG="hm_$tag" \
    SKIP=' plot_metrics_run.py moe_ccr.py inference.py all_steps make_true_data.py placement ' \
    bash "$H/post_train.sh" > "$H/hm_${tag}.log" 2>&1
  rc=$?; t1=$(date +%s)
  echo -e "$tag\t$rc\t$t0\t$t1" >> "$T"
  echo "== HM $TAG exit $rc, wall $((t1 - t0)) s $(date)"
  [[ -d "$R/surrogate/RESULTS/HM_RESULTS" ]] && mv "$R/surrogate/RESULTS/HM_RESULTS" "$R/surrogate/RESULTS/HM_RESULTS_$TAG"
  cp "$H/well_models_110/well_model_choice_oot_${tag}.json" "$R/surrogate/RESULTS/HM_RESULTS_$TAG/" 2>/dev/null
done
python "$H/dual_hm_report.py"
echo "== dual HM done $(date)"
