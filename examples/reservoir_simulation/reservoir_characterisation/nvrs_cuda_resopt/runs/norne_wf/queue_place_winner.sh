#!/usr/bin/env bash
# (user 2026-12-17) after the Bayesian HM comparison (queue_smcx.sh), well placement on the mean model (or best
# member, whichever the report's champion is) of the winner by total score in reports/bayes.html. The winner's
# results (HM_RESULTS/<TAG>, or HM_RESULTS_INSIDE for plain aREKI) are put in place as HM_RESULTS for
# placement.ps1, and the full HM_RESULTS is put back afterwards. Then the third arXiv paper (not here).
H="$(cd "$(dirname "$0")" && pwd)"; R="$(cd "$H/../.." && pwd)"; S="$R/surrogate/RESULTS"
cd "$H"; source /root/physicsnemo_venv/bin/activate
echo "== waiting for queue_smcx.sh $(date)"
while pgrep -f "queue_smcx.sh" > /dev/null; do sleep 30; done
grep -q "Bayesian HM done" bayes_hm_smc_cmx.log || { echo "== SMC 25 x 5 did not finish; placement not run"; exit 1; }
L=$(grep "winner (data + rock):" bayes_hm_smc_cmx.log | tail -1)
NAME=$(echo "$L" | sed -n 's/^winner (data + rock): \(.*\) (\(MEAN\|BEST\));.*/\1/p')
WHICH=$(echo "$L" | sed -n 's/^winner (data + rock): .* (\(MEAN\|BEST\));.*/\1/p')
TAG=$(python - "$NAME" <<'P'
import re, sys
s = open("bayes_hm_report.py", encoding="utf-8").read()
for n, t in re.findall(r'\("([^"]+)", "([A-Z0-9_]+)", "#', s):
    if n == sys.argv[1]: print(t); break
P
)
echo "== winner: $NAME ($TAG), $WHICH"
[[ -z "$TAG" || -z "$WHICH" ]] && { echo "== winner not found; placement not run"; exit 1; }
SRC="$S/HM_RESULTS/$TAG"; [[ "$TAG" == "INSIDE" ]] && SRC="$S/HM_RESULTS_INSIDE"
[[ -f "$SRC/HM_MODELS.joblib" ]] || { echo "== no results in $SRC; placement not run"; exit 1; }
# (2026-12-17 fix) placement/adjoint_model.txt, left by the 12-16 rerun, made hm_to_deck.py load that run's aREKI
# mean (placement/areki_model.npz) instead of HM_RESULTS: move it aside so the winner's model is used
[[ -f "$H/placement/adjoint_model.txt" ]] && mv "$H/placement/adjoint_model.txt" "$H/placement/stale_adjoint_model_$(date +%m%d_%H%M).txt"
STORE="$S/HM_RESULTS_store_during_placement"
mv "$S/HM_RESULTS" "$STORE" || exit 1
if [[ "$TAG" == "INSIDE" ]]; then cp -r "$S/HM_RESULTS_INSIDE" "$S/HM_RESULTS"; else cp -r "$STORE/$TAG" "$S/HM_RESULTS"; fi
putback() { [[ -d "$S/HM_RESULTS" ]] && mv "$S/HM_RESULTS" "$S/HM_RESULTS_placed_${TAG}_$(date +%m%d_%H%M)"; [[ -d "$STORE" ]] && mv "$STORE" "$S/HM_RESULTS"; }
trap putback EXIT
echo "== placement on $NAME $WHICH starts $(date)"; t0=$(date +%s)
/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile -ExecutionPolicy Bypass \
  -File 'G:\NVIDIA\DevTech_work\physicsnemo_src\examples\reservoir_simulation\nvrs_cuda_resopt\runs\norne_wf\placement.ps1' -Which $WHICH \
  > "$H/placement_winner_${TAG}.log" 2>&1
rc=$?; echo "== placement exit $rc, wall $(( $(date +%s) - t0 )) s $(date)"
putback; trap - EXIT
echo "== placement on the winner done"
