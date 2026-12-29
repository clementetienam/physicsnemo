#!/usr/bin/env bash
# 2026-12-15: after the main ablation (TC build had failed on OPAL_PREFIX), rerun only the Tensor Core arms
# and merge them into summary.txt / summary.csv.
R=/mnt/g/NVIDIA/DevTech_work/physicsnemo_src/examples/reservoir_simulation/nvrs_cuda_resopt/runs/paper_ablation
cd $R
until grep -q '^DONE' summary.txt 2>/dev/null; do sleep 20; done
cp summary.txt summary_main.txt; cp summary.csv summary_main.csv
ABL_ARMS="tc all_tc" bash run_ablation.sh > run_tc.log 2>&1
cp summary.txt summary_tc.txt; cp summary.csv summary_tc.csv
{ grep -v '^DONE' summary_main.txt; grep -v '^DONE' summary_tc.txt; echo DONE; } > summary.txt
{ cat summary_main.csv; tail -n +2 summary_tc.csv; } > summary.csv
echo MERGED >> summary.txt
