#!/usr/bin/env bash
# 2026-12-15 (user): after the tensor-core arms, two FP64 arms with the online controls (fp64_dt, fp64_all),
# merged into summary.txt / summary.csv.
R=/mnt/g/NVIDIA/DevTech_work/physicsnemo_src/examples/reservoir_simulation/nvrs_cuda_resopt/runs/paper_ablation
cd $R
until grep -q '^MERGED' summary.txt 2>/dev/null; do sleep 20; done
cp summary.txt summary_before_fp64.txt; cp summary.csv summary_before_fp64.csv
bash run_ablation_fp64.sh > run_fp64.log 2>&1
{ grep -v '^DONE\|^MERGED' summary_before_fp64.txt; grep -v '^DONE' summary_fp64.txt; echo DONE; echo MERGED; echo FP64_MERGED; } > summary.txt
{ cat summary_before_fp64.csv; tail -n +2 summary_fp64.csv; } > summary.csv
