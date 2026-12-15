#!/usr/bin/env bash
# Out-of-time on held-out members -> the AI and the analytical HM combos (oot_pick.py) -> two history matches,
# one per combo, one after the other, each timed.  Results: surrogate/RESULTS/HM_RESULTS_{AI,ANALYTIC};
# timings: surrogate/RESULTS/HM_DUAL/timing.json.  Log: dual_hm.log
H="$(cd "$(dirname "$0")" && pwd)"; R="$(cd "$H/../.." && pwd)"
cd "$H"; source /root/physicsnemo_venv/bin/activate
while pgrep -f "oot_members.sh" >/dev/null || pgrep -f "oot_extrapolate.py" >/dev/null; do sleep 20; done
echo "== dual HM starts $(date)"
# 2026-12-15 (user): oil from the oil network ("head") or 1 - Sw - Sg ("derived"), member 105 run both ways;
# the winner (deployed hybrid, mean of inside and past WOPR R2) is the oil source for the HMs and placement
O="$R/surrogate/RESULTS/OOT"
export NORNE_OIL_FROM=$(python -c "
import json, sys
def sc(p):
    try:
        s = json.load(open(p))['scores']['Hybrid (as deployed)']
        return 0.5 * (s['WOPR_R2_in'] + s['WOPR_R2_oot']), s
    except Exception:
        return None, None
h, sh = sc('$O/oot_d3650_m105/oot.json'); d, sd = sc('$O/oot_d3650_m105_oil_derived/oot.json')
win = 'derived' if (h is not None and d is not None and d > h) else 'head'
json.dump({'winner': win, 'head': sh, 'derived': sd, 'rule': 'deployed hybrid, mean of inside and past WOPR R2, member 105'},
          open('$O/oil_source.json', 'w'), indent=1)
print(win, file=sys.stdout)
print(f'oil source: head {h}, derived {d} -> {win}', file=sys.stderr)")
echo "== oil source for the HMs and placement: $NORNE_OIL_FROM ($O/oil_source.json)"
# python oot_pick.py "${OOT_END_DAY:-3650}" || { echo "== combo pick failed"; exit 1; }
python oot_pool.py "${OOT_END_DAY:-3650}" || { echo "== combo pick failed"; exit 1; }
mkdir -p "$R/surrogate/RESULTS/HM_DUAL"
if [[ -d "$R/surrogate/RESULTS/HM_RESULTS" ]]; then
  mv "$R/surrogate/RESULTS/HM_RESULTS" "$R/surrogate/RESULTS/stale_HM_RESULTS_$(date +%m%d_%H%M)"
fi
T="$R/surrogate/RESULTS/HM_DUAL/timing.tsv"; : > "$T"
# 2026-12-15 (user): a third HM with the well models picked on the held-out inside scores alone (the
# competition's per-quantity hybrid, well_model_choice.json)
cp "$H/well_models_110/well_model_choice.json" "$H/well_models_110/well_model_choice_oot_inside.json"
# for tag in ai analytic; do
for tag in ai analytic inside; do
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
# 2026-12-15 (user): placement on the better of the two history matches (lower NVRS-CUDA data RMSE of its
# champions, aREKI then L-BFGS), with that run's well models
WIN=$(python -c "
import json; d=json.load(open('$R/surrogate/RESULTS/HM_DUAL/dual_hm.json'))
c={k: v.get('best_nvrs_rmse') for k, v in d.items() if v.get('best_nvrs_rmse') is not None}
print(min(c, key=c.get) if c else '')")
if [[ -z "$WIN" ]]; then echo "== no NVRS-CUDA check in either HM: placement not run"; exit 1; fi
WTAG=$(echo $WIN | tr a-z A-Z)
echo "== placement on the $WTAG history match starts $(date)"
rm -rf "$R/surrogate/RESULTS/HM_RESULTS"; cp -r "$R/surrogate/RESULTS/HM_RESULTS_$WTAG" "$R/surrogate/RESULTS/HM_RESULTS"
t0=$(date +%s)
NORNE_WELL_CHOICE="$H/well_models_110/well_model_choice_oot_${WIN}.json" DONE_TAG="placement_$WIN" \
  SKIP=' plot_metrics_run.py moe_ccr.py inference.py all_steps make_true_data.py run_inverse.py ' \
  bash "$H/post_train.sh" > "$H/placement_${WIN}.log" 2>&1
rc=$?; t1=$(date +%s)
echo -e "placement_$WIN\t$rc\t$t0\t$t1" >> "$T"
echo "== placement exit $rc, wall $((t1 - t0)) s $(date)"
