# nvrs_cuda_resopt

Reservoir characterisation and optimisation around **NVRS-CUDA** (`../reservoir_simulator`) and the
Norne PINO/FNO surrogate (`../norne`): priors, forward ensembles, surrogate training, history matching,
well placement and control optimisation, learned solver aids, and gradients from the simulator itself.
One launcher, a browser app, and a command line for HPC.

```
resopt/
  app/          FastAPI + Monaco app (every YAML input as a control), deck assistant
  deckassist/   NVRS keyword database, linting, hover help, LLM help
  hm/           priors (two-point, MPS/mpslib), aREKI, ES-MDA, DDPM-DSI, surrogate HM
                (aREKI vs adjoint-RML vs DGN), nvrs_adjoint.py (HM with NVRS gradients)
  ml/           timestep model (quantile GBM / FNO1d), pressure priors, time generalisation
  generic_ar/   autoregressive flow-map surrogate for any NVRS deck (multi-GPU training)
  optim/        NPV, well space, CRM proxy, GA / PSO / EnOpt (StoSAG) / GA+EnOpt
  physics/      TPFA black-oil residuals (connection list and structured grid)
  pipeline.py   the stages below, idempotent, also driven by the app
scripts/        build_nvrs.sh, startup helpers, ensembles, experiments
tests/          pytest suite (CPU)
```

## Install and launch

```bash
./startup.sh                     # set up what is missing (WSL/Linux, CUDA, NVRS, PhysicsNeMo venv), run every stage
./startup.sh --gui               # set up, then open the app at http://127.0.0.1:8770
./startup.sh regression solvers  # only these stages
./startup.sh --list              # what each stage does
python -m resopt.pipeline <stage> [--options]   # the same stages without the launcher (HPC)
```

Stages: `check build regression solvers nvrs priors forward dataset train-dt train-prior ml-check surrogate hm optimise report`.
`build` calls `scripts/build_nvrs.sh`, which syncs the simulator to a Linux path and runs its own
`benchmark/nvrs.sh install` (HYPRE, AmgX, Ginkgo, CUDA OPM Flow from source, `nvrs_cuda`, `_tc`, `_fp64`).

## Running on a Linux GPU cluster (GB200 etc.)

**Build with NCCL or a CUDA-aware MPI.** Multi-GPU halos and reductions should travel device to device.
NVRS picks up NCCL from `NCCL_DIR` (or the HPC SDK) and AmgX uses the MPI it was built against.

```bash
cd ../reservoir_simulator/full_reservoir_simulator/GPU_reservoir_simulator/cuda
make -j TENSORCORE=0 NCCL_DIR=/path/to/nccl          # nvrs_cuda with NVRS_HAVE_NCCL=1
mpirun -n 4 ./nvrs_cuda decks/NORNE.DATA             # corner-point multi-rank (fixed in this branch)
```

* `halo_conn` asks MPI whether it is CUDA-aware (`mpi-ext.h`), and otherwise stages through pinned host
  memory; `NVRS_CUDA_AWARE_MPI=1|0` forces it.  Corner-point grids on several ranks were never run before
  this branch: per-cell arrays are now sized with the connection halo's ghosts (`Reservoir::n_ext_cells`).
* Expect Norne (44k active cells) to scale poorly beyond one GPU; it is too small to hide the exchanges.

**Learned Newton start (default).** Every black-oil run learns its Newton initial iterate online and switches
on inexact-Newton forcing; `ONLINEPRIOR 0` turns it off.  Norne, one RTX 6000 Ada: 43.0 s vs 49.9 s.
See the simulator README, section "Learned Newton start".

**ML timesteps and priors from an earlier run (re-runs).**

```bash
bash scripts/norne_ensemble.sh 10 "0"                       # optional generalisation ensemble
python scripts/ml_dt_prior_experiment.py --run base --extra "LINFORCINGMAX 1e-2" --tag _forcing
```

**Autoregressive surrogate on NVRS runs, multi-GPU.**

```bash
python -m resopt.generic_ar.train --runs-glob 'runs/forward/M*/OUTPUT' --deck <deck> --out ar.pt           # 1 GPU
torchrun --nproc_per_node=4 -m resopt.generic_ar.train --runs-glob 'runs/forward/M*/OUTPUT' --deck <deck>   # 4 GPUs
```

Runs are sharded across ranks and gradients averaged with an NCCL all-reduce; rank 0 validates and saves.
The model is an autonomous flow map with a physical timestep encoding (no absolute time input), trained with
pair augmentation, K-step unrolls with state noise and a semigroup-consistency loss, so it extrapolates beyond
the training horizon and step lengths (`resopt/ml/time_generalization.py`).

## Gradients from NVRS (adjoint and tangent linear)

`ADJOINT 1` in a deck records the trajectory (state, switching flags, well settings and history arrays per
accepted substep) and computes dF/dlog(m) after the run, for m = per-layer multipliers of in-layer
transmissibility and pore volume:

| Variable | Meaning |
|---|---|
| `NVRS_ADJ_OBS=file` | observations `t cell value sigma`; F = 1/2 sum((p - d)/sigma)^2 (default: mean well-block pressure) |
| `NVRS_ADJ_MULT=file` | lines `T|PV layer multiplier` applied at start-up (the optimiser's parameters) |
| `NVRS_ADJ_TL="T:14,PV:14"` | tangent-linear sensitivities for these parameters (forward solves only) |
| `NVRS_ADJ_SKIPBACK=1` | skip the adjoint backward pass (tangent linear only) |
| `NVRS_ADJ_PERTURB=T,14,0.01` | one multiplier, for finite-difference checks |

Outputs: `OUTDIR/adjoint_gradient.txt`, `OUTDIR/tangent_gradient.txt`.  The derivatives with respect to the
parameters and to the previous state are residual-only perturbations (the residual is linear in T and PV; the
previous state enters only the accumulation, AIM off), so no Newton solves are added.  The adjoint solves
J^T with the production CPR through the change of variables (J^T T) y = g, lambda = T y, T_c = [w_c, e1, e2],
whose stage-1 operator is the transpose of the forward pressure matrix.  Model differentiated: wells at their
recorded settings, history arrays (hysteresis, Rs caps) frozen at their recorded values, one rank.

```bash
python -m resopt.hm.nvrs_adjoint check --deck decks/NORNE.DATA --nvrs-dir <cuda dir> --dtseq dt_sequence.txt
python -m resopt.hm.nvrs_adjoint twin  --deck decks/NORNE.DATA --nvrs-dir <cuda dir> --dtseq dt_sequence.txt --iters 15
```

`check` compares adjoint, tangent linear and central finite differences of full runs; `twin` builds synthetic
well-block pressure data from random true multipliers and matches them by L-BFGS-B on the regularised misfit.
Status: see `docs/nvrs_adjoint_status.md`.

## History matching and optimisation (summary)

* `hm`: aREKI (Iglesias-Yang inflation), ES-MDA, DDPM-DSI (Zhang et al. 2026) over prior ensembles; surrogate
  HM comparing aREKI, adjoint-RML through the surrogate and DGN (Gao et al. 2017) with model-error covariance.
* `optimise`: NPV of oil under water-handling constraints over producer/injector locations, completions and
  rates; GA, PSO, EnOpt/StoSAG and GA+EnOpt; forward by a CRM proxy or NVRS runs.

## Tests

```bash
python -m pytest -q tests
```
