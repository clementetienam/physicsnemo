#!/usr/bin/env bash
# 2026-12-16 (user): after the aREKI rerun (1 mD floor), before placement (placement_rerun.sh waits for it):
# DCT adjoint matches from the prior mean and from the aREKI mean, on fixed substeps, then the compare page.
# (user 22:30: "stop the adjoint" for the PCA ones; "run prior-dct adjoint and mean-dct adjoint", both are
# placement candidates)
# for par in pca dct; do
#   for st in champion mean; do
cd "$(dirname "$0")/../.." || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
until grep -q "aREKI rerun done" runs/norne_wf/hm_rerun_floor.log 2>/dev/null; do sleep 60; done
for st in prior mean; do
  .venv/Scripts/python.exe runs/norne_wf/adjoint_hm.py hm --start $st --param dct --kvar logk --method lbfgs --fix-dt --iters 10 --skip-check
  echo "dct from $st: exit $? $(date)"
done
.venv/Scripts/python.exe runs/norne_wf/adjoint_hm_compare.py
echo "compare: exit $? $(date)"
