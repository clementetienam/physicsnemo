#!/usr/bin/env bash
# 2026-12-16 (user): after the aREKI rerun (1 mD floor), before placement (placement_rerun.sh waits for it), PCA and DCT adjoint matches from the new aREKI best
# (champion) and mean, on fixed substeps, then the compare page.
cd "$(dirname "$0")/../.." || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
until grep -q "aREKI rerun done" runs/norne_wf/hm_rerun_floor.log 2>/dev/null; do sleep 60; done
for par in pca dct; do
  for st in champion mean; do
    .venv/Scripts/python.exe runs/norne_wf/adjoint_hm.py hm --start $st --param $par --method lbfgs --fix-dt --iters 10 --skip-check
    echo "$par from $st: exit $? $(date)"
  done
done
.venv/Scripts/python.exe runs/norne_wf/adjoint_hm_compare.py
echo "compare: exit $? $(date)"
