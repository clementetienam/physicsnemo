#!/usr/bin/env bash
# dual_hm_resume.sh (2026-12-15, user): the AI HM is done (HM_RESULTS_AI); the inside HM on two GPUs ran out of
# host memory at the mean-model analysis (two ranks of ~26 GB in 62 GB) and its fallback rerun wiped HM_RESULTS.
# Rerun the inside HM only, aREKI at most 10 iterations (DECK_CONFIG), on the Ada alone; then the rest of dual_hm.sh.
H="$(cd "$(dirname "$0")" && pwd)"; R="$(cd "$H/../.." && pwd)"
cd "$H"; source /root/physicsnemo_venv/bin/activate
echo "== dual HM resumed $(date): inside HM only, 10 iterations, Ada alone"
export NORNE_OIL_FROM=$(python -c "import json; print(json.load(open('$R/surrogate/RESULTS/OOT/oil_source.json'))['winner'])" 2>/dev/null || echo head)
export NORNE_HM_GPUS=1
mkdir -p "$R/surrogate/RESULTS/HM_DUAL"
if [[ -d "$R/surrogate/RESULTS/HM_RESULTS" ]]; then
  mv "$R/surrogate/RESULTS/HM_RESULTS" "$R/surrogate/RESULTS/stale_HM_RESULTS_$(date +%m%d_%H%M)"
fi
T="$R/surrogate/RESULTS/HM_DUAL/timing.tsv"  # keeps the AI line
# 2026-12-15 (user): a third HM with the well models picked on the held-out inside scores alone (the
# competition's per-quantity hybrid, well_model_choice.json)
# for tag in ai analytic; do
# for tag in ai analytic inside; do
# 2026-12-15 (user): the AI combo (picked out of distribution) and the inside-only hybrid; no analytical HM (analytical in placement only); HM_TAGS overrides
for tag in $([[ "${SKIP_HM_LOOP:-0}" == "1" ]] || echo ${HM_TAGS:-inside}); do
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
NORNE_PLACEMENT_MODEL=MEAN NORNE_WELL_CHOICE="$H/well_models_110/well_model_choice_oot_${WIN}.json" DONE_TAG="placement_$WIN" \
  SKIP=' plot_metrics_run.py moe_ccr.py inference.py all_steps make_true_data.py run_inverse.py ' \
  bash "$H/post_train.sh" > "$H/placement_${WIN}.log" 2>&1
rc=$?; t1=$(date +%s)
echo -e "placement_$WIN\t$rc\t$t0\t$t1" >> "$T"
echo "== placement exit $rc, wall $((t1 - t0)) s $(date)"
