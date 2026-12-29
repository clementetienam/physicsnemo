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
# for st in prior mean; do
#   .venv/Scripts/python.exe runs/norne_wf/adjoint_hm.py hm --start $st --param dct --kvar logk --method lbfgs --fix-dt --iters 10 --skip-check
#   echo "dct from $st: exit $? $(date)"
# done
# (2026-12-16 23:10, user: "add pca to that mix") DCT then PCA, each from the prior mean and the aREKI mean, all in ln(k/maxK)
# # for par in dct pca; do
# for par in pca dct; do  # (user 23:12: "start with pca")
#   for st in prior mean; do
#     .venv/Scripts/python.exe runs/norne_wf/adjoint_hm.py hm --start $st --param $par --kvar logk --method lbfgs --fix-dt --iters 10 --skip-check
#     echo "$par from $st: exit $? $(date)"
#   done
# done
# (2026-12-16 23:40, user) the adjoint's permeability gradient failed its check: Levenberg-Marquardt with a
# finite-difference Jacobian, straight from the aREKI mean, low-frequency DCT box + the 53 fault multipliers
.venv/Scripts/python.exe runs/norne_wf/adjoint_hm.py hm --start mean --param dct --dct-box 2,6,3 --kvar logk --method lm \
  --lm-par 2 --lm-h 0.5 --fix-dt --iters 12 --budget-min 270 --skip-check
echo "dct lm from mean: exit $? $(date)"
.venv/Scripts/python.exe runs/norne_wf/adjoint_hm_compare.py
echo "compare: exit $? $(date)"
