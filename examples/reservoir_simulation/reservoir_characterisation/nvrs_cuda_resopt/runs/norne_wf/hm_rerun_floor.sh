#!/usr/bin/env bash
# 2026-12-16 (user): aREKI again with a permeability floor (NORNE_HM_KMIN, 1 mD (user); porosity 0.05-0.5), the AI and inside-only HMs, 10 iterations each (DECK_CONFIG
# iteration_count), one after the other, then dual_hm_report.py.  The previous results go to stale_*.
H="$(cd "$(dirname "$0")" && pwd)"; R="$(cd "$H/../.." && pwd)"
cd "$H"; source /root/physicsnemo_venv/bin/activate
S="$R/surrogate/RESULTS"; ST="$S/stale_before_kmin_$(date +%m%d_%H%M)"; mkdir -p "$ST"
for d in HM_RESULTS HM_RESULTS_AI HM_RESULTS_INSIDE HM_DUAL; do [[ -d "$S/$d" ]] && mv "$S/$d" "$ST/"; done
mkdir -p "$S/HM_DUAL"; T="$S/HM_DUAL/timing.tsv"; : > "$T"
export NORNE_HM_KMIN=${NORNE_HM_KMIN:-1.0}
export NORNE_OIL_FROM=$(python -c "import json; print(json.load(open('$S/OOT/oil_source.json'))['winner'])" 2>/dev/null || echo head)
echo "== aREKI rerun, permeability floor $NORNE_HM_KMIN mD, oil from $NORNE_OIL_FROM, $(date)"
for tag in ${HM_TAGS:-ai inside}; do
  TAG=$(echo $tag | tr a-z A-Z)
  echo "== HM $TAG starts $(date)"; t0=$(date +%s)
  NORNE_WELL_CHOICE="$H/well_models_110/well_model_choice_oot_${tag}.json" DONE_TAG="hm_$tag" \
    SKIP=' plot_metrics_run.py moe_ccr.py inference.py all_steps make_true_data.py placement ' \
    bash "$H/post_train.sh" > "$H/hm_${tag}.log" 2>&1
  rc=$?; t1=$(date +%s); echo -e "$tag\t$rc\t$t0\t$t1" >> "$T"
  echo "== HM $TAG exit $rc, wall $((t1 - t0)) s $(date)"
  [[ -d "$S/HM_RESULTS" ]] && mv "$S/HM_RESULTS" "$S/HM_RESULTS_$TAG"
  cp "$H/well_models_110/well_model_choice_oot_${tag}.json" "$S/HM_RESULTS_$TAG/" 2>/dev/null
done
python "$H/dual_hm_report.py"
# the better HM back as HM_RESULTS (what the GUI and placement read), by NVRS-CUDA data RMSE of its champions
WIN=$(python -c "
import json; d=json.load(open('$S/HM_DUAL/dual_hm.json'))
c={k: v.get('best_nvrs_rmse') for k, v in d.items() if v.get('best_nvrs_rmse') is not None}
print(min(c, key=c.get) if c else '')")
[[ -n "$WIN" ]] && cp -r "$S/HM_RESULTS_$(echo $WIN | tr a-z A-Z)" "$S/HM_RESULTS"
echo "== aREKI rerun done $(date), better HM: ${WIN:-none}"
