#!/usr/bin/env bash
# Out-of-time on held-out members -> the AI and the analytical HM combos (oot_pick.py) -> two history matches,
# one per combo, one after the other, each timed.  Results: surrogate/RESULTS/HM_RESULTS_{AI,ANALYTIC};
# timings: surrogate/RESULTS/HM_DUAL/timing.json.  Log: dual_hm.log
H="$(cd "$(dirname "$0")" && pwd)"; R="$(cd "$H/../.." && pwd)"
cd "$H"; source /root/physicsnemo_venv/bin/activate
while pgrep -f "oot_members.sh" >/dev/null || pgrep -f "oot_extrapolate.py" >/dev/null; do sleep 20; done
# RESUME_AI=1 (2026-12-15): the AI HM is already running from an earlier start of this script: wait for it and go on
# from the results move (no oil pick, no new HM)
if [[ "${RESUME_AI:-0}" == "1" ]]; then
  while pgrep -f "post_train.sh" >/dev/null; do sleep 30; done
  T="$R/surrogate/RESULTS/HM_DUAL/timing.tsv"
  echo "== AI HM finished $(date) (resumed)"
  t1=$(date +%s); t0=$(date -d "2026-12-15 12:51:42" +%s); echo -e "ai\t0\t$t0\t$t1" >> "$T"
  [[ -d "$R/surrogate/RESULTS/HM_RESULTS" ]] && mv "$R/surrogate/RESULTS/HM_RESULTS" "$R/surrogate/RESULTS/HM_RESULTS_AI"
  cp "$H/well_models_110/well_model_choice_oot_ai.json" "$R/surrogate/RESULTS/HM_RESULTS_AI/" 2>/dev/null
  SKIP_HM_LOOP=1
fi
echo "== dual HM starts $(date)"
# 2026-12-15 (user): oil from the oil network ("head") or 1 - Sw - Sg ("derived"), both run out of time on the
# 10 held-out members; oil_pick.py pools them like the competition and the winner (deployed hybrid, mean of inside
# and past pooled WOPR R2) is the oil source for the HMs and placement
O="$R/surrogate/RESULTS/OOT"
python "$H/oil_pick.py" "${OOT_END_DAY:-3650}"
export NORNE_OIL_FROM=$(python -c "import json; print(json.load(open('$O/oil_source.json'))['winner'])" 2>/dev/null || echo head)
echo "== oil source for the HMs and placement: $NORNE_OIL_FROM ($O/oil_source.json)"
# python oot_pick.py "${OOT_END_DAY:-3650}" || { echo "== combo pick failed"; exit 1; }
# python oot_pool.py "${OOT_END_DAY:-3650}" || { echo "== combo pick failed"; exit 1; }
# both oil sources pooled for the page; the AI and analytical combos come from the winning oil source's runs
if [[ "$NORNE_OIL_FROM" == "derived" ]]; then
  python oot_pool.py "${OOT_END_DAY:-3650}" --no-picks
  python oot_pool.py "${OOT_END_DAY:-3650}" _oil_derived || { echo "== combo pick failed"; exit 1; }
else
  python oot_pool.py "${OOT_END_DAY:-3650}" _oil_derived --no-picks
  python oot_pool.py "${OOT_END_DAY:-3650}" || { echo "== combo pick failed"; exit 1; }
fi
python "$H/section_reports.py" oot > /dev/null 2>&1   # the out-of-time page with both oil sources
mkdir -p "$R/surrogate/RESULTS/HM_DUAL"
if [[ -d "$R/surrogate/RESULTS/HM_RESULTS" ]]; then
  mv "$R/surrogate/RESULTS/HM_RESULTS" "$R/surrogate/RESULTS/stale_HM_RESULTS_$(date +%m%d_%H%M)"
fi
T="$R/surrogate/RESULTS/HM_DUAL/timing.tsv"; : > "$T"
# 2026-12-15 (user): a third HM with the well models picked on the held-out inside scores alone (the
# competition's per-quantity hybrid, well_model_choice.json)
cp "$H/well_models_110/well_model_choice.json" "$H/well_models_110/well_model_choice_oot_inside.json"
# for tag in ai analytic; do
# for tag in ai analytic inside; do
# 2026-12-15 (user): the AI combo (picked out of distribution) and the inside-only hybrid; no analytical HM (analytical in placement only); HM_TAGS overrides
for tag in $([[ "${SKIP_HM_LOOP:-0}" == "1" ]] || echo ${HM_TAGS:-ai inside}); do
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
# 2026-12-15 (user): the Ada ablation for the papers runs here, after both HMs and before placement, on an idle Ada
echo "== Ada ablation starts $(date)"
bash "$H/../paper_ablation/run_ablation.sh" > "$H/../paper_ablation/run.log" 2>&1
echo "== Ada ablation done $(date)"
# 2026-12-15 (user): placement waits until the ablation results are in the papers (touch PLACEMENT_GO)
echo "== waiting for PLACEMENT_GO (ablation into the papers) $(date)"
until [[ -e "$H/PLACEMENT_GO" ]]; do sleep 30; done; echo "== PLACEMENT_GO seen $(date)"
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
