#!/usr/bin/env bash
# 2026-12-16: after the adjoint chain (prior, champion), the prior match again with aREKI's data rule, then the compare page.
cd "$(dirname "$0")/../.." || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
# the chain prints "champion match: exit N" when it ends
until grep -q "champion match: exit" runs/norne_wf/adjoint_hm_chain.stdout 2>/dev/null; do sleep 30; done
.venv/Scripts/python.exe runs/norne_wf/adjoint_hm.py hm --start prior --iters 10 --skip-check
echo "prior rerun: exit $?"
.venv/Scripts/python.exe runs/norne_wf/adjoint_hm_compare.py
echo "compare: exit $?"
