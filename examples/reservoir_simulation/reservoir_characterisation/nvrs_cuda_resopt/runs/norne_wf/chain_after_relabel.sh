#!/bin/bash
# 2026-12-13: wait for relabel110.sh (extract_data.py), check the new data, then the whole chain without relabelling
H=/mnt/g/NVIDIA/DevTech_work/physicsnemo_src/examples/reservoir_simulation/nvrs_cuda_resopt/runs/norne_wf
R=$H/../..
while pgrep -f "extract_data.py custom.numerical_solver=nvrs" > /dev/null; do sleep 30; done
# static.pkl.gz is reused (custom.interest=No), not rewritten: only the relabelled files must be new
for f in conversions.mat data_train.pkl.gz data_train_peaceman.pkl.gz time_train.pkl.gz; do
  [[ -f "$R/surrogate/data/$f" && "$R/surrogate/data/$f" -nt "$H/relabel110.sh" ]] || { echo "RELABEL FAILED: surrogate/data/$f missing or old ($(date))" >> "$H/norne110.log"; exit 1; }
done
rm -rf "$R/surrogate/RUNS"   # UNRSTs extracted; the held-out runs are in val_runs
echo "== relabel of the 110 rocks finished ($(date)): data/ rewritten with the fixed extraction; chain starts" >> "$H/norne110.log"
SKIP_LABEL=1 bash "$H/norne110.sh"
