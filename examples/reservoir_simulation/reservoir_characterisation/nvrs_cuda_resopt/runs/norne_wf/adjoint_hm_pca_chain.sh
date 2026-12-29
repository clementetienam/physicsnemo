#!/usr/bin/env bash
# 2026-12-16: after the per-cell adjoint chain, the PCA (reduced-space) matches from the prior and the champion, then the compare page.
cd "$(dirname "$0")/../.." || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
# the per-cell chain ends with its compare run; its prior + champion matches print "champion match: exit N"
until grep -q "champion match: exit" runs/norne_wf/adjoint_hm_chain.stdout 2>/dev/null; do sleep 30; done
# and the compare page after it (the same background command)
while [ "$(find runs/norne_wf/adjoint_hm_chain.stdout -mmin -2 2>/dev/null)" ]; do sleep 30; done
for st in prior champion; do
  .venv/Scripts/python.exe runs/norne_wf/adjoint_hm.py hm --start $st --param pca --method lbfgs --iters 10 --skip-check
  echo "PCA $st match: exit $?"
done
.venv/Scripts/python.exe runs/norne_wf/adjoint_hm_compare.py
echo "compare: exit $?"
