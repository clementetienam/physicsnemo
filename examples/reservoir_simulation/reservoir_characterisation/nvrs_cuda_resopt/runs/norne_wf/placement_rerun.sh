#!/usr/bin/env bash
# 2026-12-16 (user): well placement after the aREKI rerun (1 mD floor) AND the PCA/DCT adjoint matches, on the
# model with the highest pooled R2 to the true data in NVRS-CUDA among the aREKI champion, the aREKI mean and those
# adjoint matches (select_place_model.py), with the well models of the better aREKI HM.
H="$(cd "$(dirname "$0")" && pwd)"; R="$(cd "$H/../.." && pwd)"; S="$R/surrogate/RESULTS"
cd "$H"; source /root/physicsnemo_venv/bin/activate
until grep -q "aREKI rerun done" "$H/hm_rerun_floor.log" 2>/dev/null; do sleep 30; done
T0=$(date -d "$(sed -n 's/^== aREKI rerun, .*mD, oil from [a-z]*, //p' "$H/hm_rerun_floor.log")" +%s 2>/dev/null || echo 0)
until grep -q "compare: exit" "$H/adjoint_after_areki.log" 2>/dev/null; do sleep 30; done
WIN=$(python -c "
import json; d=json.load(open('$S/HM_DUAL/dual_hm.json'))
c={k: v.get('best_nvrs_rmse') for k, v in d.items() if v.get('best_nvrs_rmse') is not None}
print(min(c, key=c.get) if c else '')")
if [[ -z "$WIN" ]]; then echo "== no NVRS-CUDA check in either HM: placement not run"; echo "== placement rerun done"; exit 1; fi
WTAG=$(echo $WIN | tr a-z A-Z)
rm -rf "$S/HM_RESULTS"; cp -r "$S/HM_RESULTS_$WTAG" "$S/HM_RESULTS"
echo "== placement model: $(python "$H/select_place_model.py" $T0)"
echo "== placement ($WTAG well models) starts $(date)"; t0=$(date +%s)
NORNE_WELL_CHOICE="$H/well_models_110/well_model_choice_oot_${WIN}.json" DONE_TAG="placement_$WIN" \
  SKIP=' plot_metrics_run.py moe_ccr.py inference.py all_steps make_true_data.py run_inverse.py ' \
  bash "$H/post_train.sh" > "$H/placement_${WIN}.log" 2>&1
rc=$?; t1=$(date +%s); echo -e "placement_$WIN\t$rc\t$t0\t$t1" >> "$S/HM_DUAL/timing.tsv"
echo "== placement exit $rc, wall $((t1 - t0)) s $(date)"
echo "== placement rerun done"
