#!/usr/bin/env bash
# Norne NVRS-CUDA ablation for the papers (2026-12-15, revised same day at the user's request), Ada only, idle GPU,
# two trials (the second in reverse order).  Each arm records the simulator's own time ("simulation finished in"),
# the whole process wall clock (launch + deck reading + output), Newton/substep, accepted substeps and chops.
#   fp64   FP64 everywhere (MIXED 0, EMULATE 0), no learning, fixed linear tolerance 1e-4
#   mixed  FP32 AMG inside FP64 FGMRES with the df64 operator, no learning, fixed tolerance
#   tc     mixed + Tensor Core Jacobian (JACOBIAN TENSORCORE), binary built from today's source
#   ew     mixed + Eisenstat-Walker forcing (LINFORCINGMAX 1e-2)
#   prior  ew + online RLS Newton prior
#   dt     ew + online RLS time-step model
#   all    ew + prior + dt (the default, 41.2 s run)
#   all_tc all + Tensor Core Jacobian
set -u
H=/mnt/g/NVIDIA/DevTech_work/physicsnemo_src/examples/reservoir_simulation/nvrs_cuda_resopt/runs
R=$H/paper_ablation
B=/root/nvrs_build/full_reservoir_simulator/GPU_reservoir_simulator/cuda
source $H/../scripts/nvrs_env.sh >/dev/null 2>&1 || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 AUTOPLOT=0 NVRS_AUTOPLOT=0
# Tensor Core binary from the current source, in its own copy so the main nvrs_cuda is never rebuilt
TCB=/root/paper_ablation/tc_src; TCX=""; TCPREC=TF32
CUT=$(find /root /opt /usr/local -maxdepth 4 -path '*include/cutlass/cutlass.h' 2>/dev/null | head -1)
[[ -z "$CUT" ]] && TCPREC=FP32
# FP64 arms need no tensor-core build (2026-12-15)
if false; then
rm -rf $TCB; mkdir -p $TCB; cp -a $B/. $TCB/
AX=$(ls -d $B/../../amgx-install $B/../../../amgx-install 2>/dev/null | head -1); GK=$(ls -d $B/../../ginkgo-install $B/../../../ginkgo-install 2>/dev/null | head -1)
# [[ -f $B/../../../mixed_precision_emmulation/hypre_env.sh ]] && source $B/../../../mixed_precision_emmulation/hypre_env.sh >/dev/null 2>&1
# 2026-12-15: hypre_env.sh sets OPAL_PREFIX to hypre's own MPI; sourced here it broke MPI_Init of every arm
# (nvrs_cuda links the system OpenMPI).  Now sourced only inside the Tensor Core build's subshell.
HYE=$B/../../../mixed_precision_emmulation/hypre_env.sh
if ([[ -f $HYE ]] && source $HYE >/dev/null 2>&1; unset OPAL_PREFIX; cd $TCB && make clean >/dev/null 2>&1; make -j16 TENSORCORE=1 ${AX:+AMGX_ROOT=$(readlink -f $AX)} ${GK:+GINKGO_ROOT=$(readlink -f $GK)} ${CUT:+CUTLASS_DIR=${CUT%/include/cutlass/cutlass.h}} > $R/tc_build.log 2>&1) && [[ -x $TCB/nvrs_cuda_tc ]]; then
  TCX=$TCB/nvrs_cuda_tc; echo "tensor core binary built ($TCPREC)" | tee $R/tc_build.txt
else echo "tensor core build failed: tc arms skipped (see tc_build.log)" | tee $R/tc_build.txt; fi
fi
txt() { case $1 in
  fp64)   printf 'MIXED 0\nEMULATE 0\nONLINEPRIOR 0\nONLINEDT 0\nLINFORCINGMAX 1e-4\n' ;;
  mixed)  printf 'ONLINEPRIOR 0\nONLINEDT 0\nLINFORCINGMAX 1e-4\n' ;;
  tc)     printf 'ONLINEPRIOR 0\nONLINEDT 0\nLINFORCINGMAX 1e-4\nJACOBIAN TENSORCORE\nTCPRECISION %s\n' $TCPREC ;;
  ew)     printf 'ONLINEPRIOR 0\nONLINEDT 0\nLINFORCINGMAX 1e-2\n' ;;
  prior)  printf 'ONLINEPRIOR 1\nONLINEDT 0\nLINFORCINGMAX 1e-2\n' ;;
  dt)     printf 'ONLINEPRIOR 0\nONLINEDT 1\nLINFORCINGMAX 1e-2\n' ;;
  all)    printf 'ONLINEPRIOR 1\nONLINEDT 1\nLINFORCINGMAX 1e-2\n' ;;
  fp64_dt)  printf 'MIXED 0\nEMULATE 0\nONLINEPRIOR 0\nONLINEDT 1\nLINFORCINGMAX 1e-2\n' ;;  # 2026-12-15 (user): FP64 with the online controls
  fp64_ew)  printf 'MIXED 0\nEMULATE 0\nONLINEPRIOR 0\nONLINEDT 0\nLINFORCINGMAX 1e-2\n' ;;  # 2026-12-15 (user): FP64 without dt
  fp64_prior) printf 'MIXED 0\nEMULATE 0\nONLINEPRIOR 1\nONLINEDT 0\nLINFORCINGMAX 1e-2\n' ;;
  fp64_all) printf 'MIXED 0\nEMULATE 0\nONLINEPRIOR 1\nONLINEDT 1\nLINFORCINGMAX 1e-2\n' ;;
  all_tc) printf 'ONLINEPRIOR 1\nONLINEDT 1\nLINFORCINGMAX 1e-2\nJACOBIAN TENSORCORE\nTCPRECISION %s\n' $TCPREC ;;
esac; }
# ARMS=(fp64 mixed tc ew prior dt all all_tc)
ARMS=(${ABL_ARMS:-fp64_ew fp64_prior})  # ABL_ARMS="tc all_tc" reruns a subset (2026-12-15)
: > $R/summary_fp64b.txt; echo "arm,trial,rc,sim_s,wall_s,newton_per_substep,substeps,chops" > $R/summary_fp64b.csv
for trial in 1 2; do
  order=("${ARMS[@]}"); [[ $trial == 2 ]] && order=($(printf '%s\n' "${ARMS[@]}" | tac))
  for arm in "${order[@]}"; do
    X=$B/nvrs_cuda; [[ $arm == tc || $arm == all_tc ]] && { [[ -n $TCX ]] || continue; X=$TCX; }
    d=/root/paper_ablation/$arm-$trial; rm -rf $d; mkdir -p $d
    { sed "s#^OUTDIR .*#OUTDIR   $d/OUTPUT#" $H/ew_regression/NORNE_base.DATA; txt $arm; } > $d/CASE.DATA
    L=$R/$arm-$trial.log; t0=$(date +%s.%N)
    (cd $(dirname $X) && ./$(basename $X) $d/CASE.DATA > $L 2>&1); rc=$?
    wall=$(echo "$(date +%s.%N) - $t0" | bc)
    sim=$(grep -a 'simulation finished in' $L | tail -1 | sed 's/.*finished in \([0-9.]*\) s.*/\1/')
    nps=$(grep -a 'Newton per accepted substep' $L | tail -1 | sed 's/.*: *\([0-9.]*\) Newton per accepted.*/\1/')
    sub=$(grep -a 'accepted substeps' $L | tail -1 | sed 's/.*work: *\([0-9]*\) accepted.*/\1/')
    ch=$(grep -a -c '\[chop\]' $L)
    printf '%-8s trial %s rc=%s  simulator %8s s  wall %7.2f s  Newton/substep %s  substeps %s  chops %s\n' $arm $trial $rc "${sim:-NA}" $wall "${nps:-NA}" "${sub:-NA}" $ch | tee -a $R/summary_fp64b.txt
    echo "$arm,$trial,$rc,${sim:-},$wall,${nps:-},${sub:-},$ch" >> $R/summary_fp64b.csv
    cp $(find $d -name RSM_FVM.csv | head -1) $R/$arm-$trial.rates.csv 2>/dev/null
  done
done
echo DONE >> $R/summary_fp64b.txt

# ---- previous version (kept) ----
# #!/usr/bin/env bash
# # Norne NVRS-CUDA ablation for the papers (2026-12-15), Ada only, two trials (second in reverse order):
# #   fp64   FP64 everywhere, no ML, fixed linear tolerance
# #   mixed  FP32 AMG in FP64 FGMRES (df64 operator), no ML, fixed tolerance
# #   ew     mixed + Eisenstat-Walker forcing (LINFORCINGMAX 1e-2)
# #   prior  ew + online RLS Newton prior
# #   dt     ew + online RLS time-step model
# #   all    ew + prior + dt (the default)
# set -u
# H=/mnt/g/NVIDIA/DevTech_work/physicsnemo_src/examples/reservoir_simulation/nvrs_cuda_resopt/runs
# R=$H/paper_ablation
# B=/root/nvrs_build/full_reservoir_simulator/GPU_reservoir_simulator/cuda
# source $H/../scripts/nvrs_env.sh >/dev/null 2>&1 || true
# export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 AUTOPLOT=0 NVRS_AUTOPLOT=0
# txt() { case $1 in
#   fp64)  printf 'MIXED 0\nEMULATE 0\nONLINEPRIOR 0\nONLINEDT 0\nLINFORCINGMAX 1e-4\n' ;;
#   mixed) printf 'ONLINEPRIOR 0\nONLINEDT 0\nLINFORCINGMAX 1e-4\n' ;;
#   ew)    printf 'ONLINEPRIOR 0\nONLINEDT 0\nLINFORCINGMAX 1e-2\n' ;;
#   prior) printf 'ONLINEPRIOR 1\nONLINEDT 0\nLINFORCINGMAX 1e-2\n' ;;
#   dt)    printf 'ONLINEPRIOR 0\nONLINEDT 1\nLINFORCINGMAX 1e-2\n' ;;
#   all)   printf 'ONLINEPRIOR 1\nONLINEDT 1\nLINFORCINGMAX 1e-2\n' ;;
# esac; }
# ARMS=(fp64 mixed ew prior dt all)
# : > $R/summary_fp64b.txt
# for trial in 1 2; do
#   order=("${ARMS[@]}"); [[ $trial == 2 ]] && order=($(printf '%s\n' "${ARMS[@]}" | tac))
#   for arm in "${order[@]}"; do
#     d=/root/paper_ablation/$arm-$trial; rm -rf $d; mkdir -p $d
#     { sed "s#^OUTDIR .*#OUTDIR   $d/OUTPUT#" $H/ew_regression/NORNE_base.DATA; txt $arm; } > $d/CASE.DATA
#     (cd $B && ./nvrs_cuda $d/CASE.DATA > $R/$arm-$trial.log 2>&1)
#     echo "$arm-$trial rc=$? $(grep -a 'simulation finished' $R/$arm-$trial.log | sed 's/ *simulation finished in //') chops=$(grep -a -c '\[chop\]' $R/$arm-$trial.log)" | tee -a $R/summary_fp64b.txt
#     cp $(find $d -name RSM_FVM.csv | head -1) $R/$arm-$trial.rates.csv 2>/dev/null
#   done
# done
# echo DONE >> $R/summary_fp64b.txt
