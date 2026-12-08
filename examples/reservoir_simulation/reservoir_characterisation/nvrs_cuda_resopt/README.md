# NVRS_CUDA_RESOPT — Reservoir Simulation, Surrogates, History Matching and Optimisation on GPUs

**Author:** Clement Etienam

One self-contained application for the whole reservoir workflow on NVIDIA GPUs:

* **simulate** with NVRS-CUDA, the fully implicit black-oil simulator with the mixed-precision CPR
  solver (AmgX, HYPRE or Ginkgo inside an FP64 Krylov), the Tensor Core Jacobian, and a Newton start
  learned online while the run goes;
* **label data and train surrogates**: the Norne PINO/FNO surrogate, with NVRS-CUDA replacing OPM Flow
  as the labelling simulator, and an autoregressive flow-map surrogate for any deck;
* **learn the solver's own aids**: timestep prediction and Newton-start priors from earlier runs;
* **history match**: seven ensemble methods (ES-MDA, aREKI, EKI, EnKF, EnRML, IES, IES2) set up as
  in the Norne example, on the surrogate or on NVRS, in the cell fields directly or through a joint
  permeability + porosity VCAE, level set, PCA or DCT; DDPM-DSI; and (experimental) gradients from
  the simulator's adjoint;
* **optimise**: well placement, completions and rates by GA, PSO, EnOpt (StoSAG) or GA+EnOpt on NPV,
  over the history-matched realisations, with the best plans confirmed in NVRS.

Everything is driven by **one YAML deck**, `config/resopt.yaml`, from the command line or from a
**browser app** in which every value of that deck is a button, toggle or stepper. The closed-loop
field study (truth, prior, surrogate, history match, optimisation, report) has its own deck per
case, `config/small3p.yaml` and `config/small3p_mps.yaml`.

Nothing outside the repository is needed. The simulator source, the surrogate code and the decks are
in this folder. The Norne surrogate's training tensors and corner-point deck (about 1.3 GB) are
tracked with Git LFS in the sibling folder `../norne`, and `scripts/get_surrogate_data.sh` copies
them into `surrogate/`.

```
nvrs_cuda_resopt/
├── install.sh            ← installs everything (Python env, PhysicsNeMo, NVRS-CUDA build, Norne data)
├── startup.sh            ← installs what is missing, then runs the deck or opens the app
├── build_container.sh    ← NVIDIA HPC SDK container with this folder mounted
├── config/
│   ├── resopt.yaml       ← THE DECK: which tasks to run and every setting they use
│   ├── small3p.yaml      ← field-study deck: synthetic three-phase case
│   └── small3p_mps.yaml  ← field-study deck: channelised (MPS) case
├── decks/                ← NVRS run decks: NORNE.DATA, SMALL3P*, with each case's truth rock
├── simulator/            ← NVRS-CUDA: mixed-precision studies and the full simulator (CUDA/C++)
├── surrogate/            ← Norne PINO/FNO surrogate: training, CCR, inference, alpha-REKI HM
│   ├── src/              ←   extract_data.py, train.py, moe_ccr.py, inference.py, run_inverse.py
│   ├── data/             ←   training tensors (scripts/get_surrogate_data.sh; not in git here)
│   └── simulator_data/   ←   the Norne corner-point deck (the same script)
├── resopt/               ← the Python application
│   ├── app/              ←   browser app (FastAPI + Monaco), NVIDIA look
│   ├── cases/            ←   the synthetic and MPS (channelised) cases, with known truths
│   ├── deckassist/       ←   NVRS keyword database, deck linting, hover help
│   ├── ml/               ←   timestep model, Newton-start / pressure priors
│   ├── generic_ar/       ←   autoregressive flow-map surrogate, learned well models, rate proxies
│   ├── hm/               ←   priors, the ensemble methods, parameterisations, NVRS-adjoint HM
│   ├── optim/            ←   NPV, well space, CRM proxy, GA / PSO / EnOpt
│   ├── physics/          ←   TPFA black-oil residuals (PINO loss)
│   ├── study*.py         ←   the closed-loop field study and its optimisation and report stages
│   └── pipeline.py       ←   every stage, and the deck runner
├── scripts/              ← install_nvrs.sh, get_norne.sh, get_surrogate_data.sh, nvrs_env.sh
│   └── study/            ←   history-matching comparison, final report, live log watcher
└── tests/                ← pytest suite (CPU)
```

---

## Run it: step by step

Do these in order on a Linux machine with an NVIDIA GPU, Docker or Podman, and `nvidia-smi`
working. You do not choose a CUDA version or a GPU architecture: both are taken from your machine.

**1. Get the code.** Only this folder, not the rest of the repository:

```bash
git clone --branch feature/norne-examples --single-branch --filter=blob:none --sparse \
  https://github.com/clementetienam/physicsnemo.git
cd physicsnemo
git sparse-checkout set examples/reservoir_simulation/reservoir_characterisation/nvrs_cuda_resopt
cd examples/reservoir_simulation/reservoir_characterisation/nvrs_cuda_resopt
```

**2. Start the container.** You land in a shell at `/workspace/project`, which is this folder,
mounted:

```bash
./build_container.sh
```

It reads the CUDA version your driver supports from `nvidia-smi` and builds on the matching
[NVIDIA HPC SDK](https://developer.nvidia.com/hpc-sdk) image (nvcc, CUDA libraries, NCCL and a
CUDA-aware Open MPI). The first build downloads about 7 GB. Running it again in another terminal
joins the same container. `./build_container.sh check` proves MPI can send a GPU buffer.

**3. Install everything.** Inside the container, so that everything is compiled for your GPU:

```bash
./install.sh
```

| Part | What it does | Time |
|---|---|---|
| `python` | `.venv` with PyTorch (CUDA wheels) and `requirements.txt` | minutes |
| `surrogate` | PhysicsNeMo and the surrogate's packages, into the same `.venv` | minutes |
| `nvrs` | copies `simulator/` to an ext4 build tree and runs its installer: HYPRE, AmgX, Ginkgo, OPM Flow (from source), Nsight, `nvrs_cuda`, `nvrs_cuda_fp64`, `nvrs_cuda_tc` | 30-90 min the first time |
| `data` | Equinor's open Norne model (about 50 MB) and runnable copies of `decks/` | 1 min |

The Norne surrogate (`surrogate/`) also needs its training tensors: `bash scripts/get_surrogate_data.sh`
(from `../norne`, Git LFS). The field study does not.
| `check` | what is ready: GPUs, compilers, binaries, data, packages | seconds |

It resumes after a failure, and only does what is missing. One part at a time:
`./install.sh nvrs`, `./install.sh check`. `TENSORCORE=0 ./install.sh` skips the Tensor Core
binary.

**4. Check what is ready.**

```bash
./install.sh check
```

**5. Choose what to do in the deck.** Open `config/resopt.yaml` and switch tasks on or off under
`run:`. Out of the box it simulates Norne, builds a prior ensemble, runs it, trains the timestep and
Newton-start models, history matches and optimises the wells.

```yaml
run:
  build: Yes
  simulate: Yes
  surrogate: No          # the Norne PINO/FNO surrogate, all six steps
  history_matching: Yes
  optimise: Yes
  ...
```

**6. Run the deck.**

```bash
./startup.sh deck                           # installs anything missing first
python -m resopt.pipeline deck              # the same, with the venv active
python -m resopt.pipeline deck --config my_study.yaml
```

Results go to `runs/`, and `runs/report.html` collects the tables and figures.

**7. Or use the browser app.** For people who would rather click than type:

```bash
./startup.sh --gui
```

Open **http://127.0.0.1:8770**. Inside the container the app listens on port 8765, and
`build_container.sh` publishes it as port 8770 on your machine. If the GPU machine is remote, run
this on your laptop first, then open the same address:

```bash
ssh -L 8770:127.0.0.1:8770 user@gpu-machine
```

| Tab | What it is for |
|---|---|
| Dashboard | GPUs, what is built, every stage as a **Run** button, **Run deck** |
| Deck Studio | edit NVRS decks with keyword completion, hover help and linting |
| Solver | one NVRS run: backend, MIXED, EMULATE, Tensor Core, ML timestep and prior, GPU |
| Workflow | **the whole `config/resopt.yaml` as controls**; Save, then **Run deck** |
| Norne surrogate | the surrogate's own deck (`surrogate/src/conf/DECK_CONFIG.yaml`) as controls |
| Jobs | live logs of everything started, with Stop |
| Results | every figure, movie and report the stages wrote |

### Without a container

On a Linux machine or WSL 2 (Ubuntu 22.04/24.04), you need:
- an NVIDIA driver;
- the CUDA toolkit, so that `nvcc` is on PATH;
- Open MPI (`apt install libopenmpi-dev openmpi-bin`);
- `cmake`, `git`, Python 3.10+ with `venv`;
- the Boost and BLAS/LAPACK development packages (the full list is in `simulator/Dockerfile`).

Then steps 3-7 are the same. On WSL with this folder on a Windows drive, the build goes to `~/.resopt`
on the Linux filesystem, because building on `/mnt/<drive>` is very slow.

### Where things go

Everything `install.sh` builds or downloads goes under **`RESOPT_HOME`**. By default that is
`nvrs_cuda_resopt/.resopt` (gitignored), or `~/.resopt` for a checkout on a Windows drive.

```
$RESOPT_HOME/nvrs/          build tree of simulator/ (binaries, AmgX, HYPRE, Ginkgo, OPM Flow)
$RESOPT_HOME/data/NORNE/    Equinor's Norne model
$RESOPT_HOME/decks/         decks/ with FIELDDECK made absolute, ready for nvrs_cuda
```

To run the simulator by hand:

```bash
source scripts/nvrs_env.sh
mpirun -n 1 $NVRS_CUDA_DIR/nvrs_cuda $RESOPT_HOME/decks/NORNE.DATA
```

---

## The deck: `config/resopt.yaml`

| Section | What it controls |
|---|---|
| `run` | which tasks run, in this order: build, simulate, regression, solver_comparison, priors, forward, dataset, train_dt, train_prior, ml_check, surrogate, ar_surrogate, history_matching, nvrs_adjoint_hm, optimise, report |
| `workflow` | the case (`NORNE` = `decks/NORNE.DATA`), GPUs, MPI ranks per run, stop on error |
| `simulation` | binary (standard, Tensor Core, FP64), LINSOLVER, MIXED, EMULATE, Jacobian, Newton and linear tolerances, inexact-Newton forcing, online Newton start (on, cooldown, forgetting, cap), ML timestep file with fallback, prior file, ADJOINT, extra keywords |
| `priors` | two-point, built-in multiple-point or mpslib; ensemble size, ranges, correlation, seed |
| `forward` | how many members, keep restarts, resume |
| `ml` | timestep model (QuantileGBM, FNO1d), Newton-start model (Extrapolate, PODRidge, FNO3d) |
| `surrogate` | Norne surrogate: labelling simulator (`nvrs` or `flow`), which steps run, GPUs, FNO or PINO, FNO or Transolver, ensemble size, any Hydra override |
| `ar_surrogate` | flow-map surrogate: epochs, learning rate, width, pair span, unroll, noise, loss weights, GPUs |
| `history_matching` | aREKI, ES-MDA or DDPM-DSI and their settings; `nvrs_adjoint` for gradient-based HM |
| `optimisation` | GA, PSO, EnOpt, GA+EnOpt; wells, rate bounds, horizon, proxy or NVRS, prices, costs, capacities, penalty, capex |
| `report` | report title and contents |

Every key carries a comment, and the app shows that comment as help text beside the control.
Keep several decks for several studies and pass one with `--config`.

### Every stage on its own

Each task is also a stage you can run directly. These take `--case`, `--deck`, `--backends`,
`--gpu`, `--ranks`, `--limit`, `--force` and `--config`:

| Stage | What it does |
|---|---|
| `check` | GPUs, WSL, binaries, Python packages |
| `build` | `./install.sh nvrs data` |
| `nvrs` | one deck on one GPU with the chosen backends |
| `regression` | Norne with AmgX: mixed precision vs fully FP64 vs Tensor Core Jacobian |
| `solvers` | Norne on one GPU: AmgX vs HYPRE vs Ginkgo |
| `priors` | prior realisations |
| `forward` | NVRS on every prior member, spread over the GPUs |
| `dataset` | pack the runs into training tensors |
| `train-dt`, `train-prior`, `ml-check` | learned timesteps and Newton start, and their effect on cost |
| `surrogate` | the Norne surrogate, all six steps (`surrogate/src/well_modeling.sh`) |
| `sur-data`, `sur-train`, `sur-infer`, `sur-hm` | the same steps one at a time |
| `ar` | autoregressive flow-map surrogate on the forward runs |
| `hm` | ensemble history matching |
| `nvrs-hm` | history matching with NVRS adjoint gradients (experimental) |
| `optimise` | well placement and rates |
| `report` | `runs/report.html` |
| `deck` | the tasks switched on in the deck |

```bash
python -m resopt.pipeline list                          # this table, from the code
python -m resopt.pipeline nvrs --backends amgx,hypre --gpu 1
python -m resopt.pipeline sur-train --ranks 4
```

---

## The simulator (`simulator/`)

This is the NVRS-CUDA source, with the two precision studies it grew out of:
- `mixed_precision_fp64_fp32/`: native FP64 operator with an FP32 preconditioner;
- `mixed_precision_emmulation/`: FP64 operator emulated from FP32 slices;
- `full_reservoir_simulator/`: the black-oil and compositional simulator built on them.

The method, the benchmark harness (`benchmark/nvrs.sh`) and the GB200/VR72 results are described in
[`simulator/README.md`](simulator/README.md). Three things resopt relies on:

* **Mixed precision.** `MIXED 1` runs the multigrid preconditioner in FP32 inside the FP64 Krylov.
  `EMULATE 1` builds the FP64 operator from FP32 hi/lo slices.
* **Tensor Core Jacobian.** `JACOBIAN TENSORCORE` forms the connection blocks by a batched 3xTF32
  product. It needs the `nvrs_cuda_tc` binary.
* **Learned Newton start (on by default).** Each run fits, online, a model of the next state from
  the last few accepted states:
  - it covers pressure, saturations and Rs, and responds to well-control changes;
  - a prediction is accepted only when it lowers the starting residual;
  - after a rejection it waits 3 substeps before trying again.

  Paired with inexact-Newton forcing, this took Norne on one RTX 6000 Ada from 49.9 s to 43.0 s.
  `ONLINEPRIOR 0` turns it off.

**ML timesteps and priors from earlier runs.** `train-dt` learns the largest safe substep from the
runs' `dt_sequence.txt`. `train-prior` learns the Newton start. `simulation.ml_timestep: Yes` uses
the learned timesteps; after `ml_timestep_fallback` substeps that do worse than the adaptive
controller, the run goes back to the controller.

**Multi-GPU.** Build with NCCL (`make TENSORCORE=0 NCCL_DIR=...`) or a CUDA-aware MPI. Set
`workflow.ranks` above 1 to split one run over GPUs; the halos travel device to device. Norne
(44k active cells) is too small to gain from more than one GPU; ensembles gain from one run per
GPU (`workflow.gpus`).

---

## The Norne surrogate (`surrogate/`)

The PhysicsNeMo Norne example, inside resopt. It has six steps (`surrogate/src/well_modeling.sh`):

| Step | Script | What it does |
|---|---|---|
| 1 | `extract_data.py` | builds the prior ensemble and **labels it with NVRS-CUDA** (or OPM Flow), then packs the training tensors into `surrogate/data` |
| 2 | `train.py` | FNO or PINO (black-oil residual in the loss), FNO or Transolver backbone, DDP over the GPUs |
| 3 | `plot_metrics_run.py` | training curves |
| 4 | `moe_ccr.py` | CCR mixture-of-experts well model (well rates from the surrogate's fields) |
| 5 | `inference.py` | the surrogate against the simulator on a held-out realisation |
| 6 | `run_inverse.py` | alpha-REKI history matching through the surrogate |

**NVRS replaces OPM Flow for labelled data.** `numerical_solver: nvrs` is the default, in
`surrogate/src/conf/DECK_CONFIG.yaml` and in the resopt deck's `surrogate:` section. For each
realisation, `surrogate/scripts/run_nvrs.sh` does three things:
1. points NVRS at that realisation's corner-point deck, through `FIELDDECK`;
2. names the outputs as Flow would (`FULLNORNE.UNSMRY`, `.SMSPEC`, `.UNRST`), so the extractor reads them unchanged;
3. runs one realisation per GPU at a time.

Every labelling run also writes `dt_sequence.txt`, which the ML timestep model trains on.
`numerical_solver: flow` uses OPM Flow, built from source by `./install.sh nvrs`.

The surrogate's mathematics, its configuration keys and its reproduced results are in
[`surrogate/README.md`](surrogate/README.md). Its deck is the Norne surrogate tab of the app.

---

## The field study: history matching and optimisation (`resopt/study.py`)

A closed loop on a case with a known truth (`resopt/cases`). Each stage runs on its own or in a
chain, and every setting is in the case's deck (`config/small3p_mps.yaml`):

```bash
python -m resopt.study --config config/small3p_mps.yaml --stages truth,prior,surrogate,hm,optimise,report
```

| Stage | What it does |
|---|---|
| `truth` | NVRS-CUDA runs the true rock over the history; its per-well WOPR, WWPR, WGPR, WWCT, WGOR and injector WBHP are the observed data |
| `prior` | the prior ensemble (two-point or MPS) is simulated to the forecast end, each member under a random post-history plan (new wells, rates): the history-matching prior and the surrogate's training design |
| `surrogate` | the autoregressive flow-map surrogate (pressure, saturations) with learned well models, trained on those runs (`resopt/generic_ar`, physics loss always on) |
| `hm` | one history match (method, forward, parameterisation) |
| `optimise` | well placement and rates over the forecast, on the matched realisations |
| `report` | HTML report, Excel workbook and CSVs |

**Forward model.** As in the Norne example (`ensemble_pytorch` then `Forward_model_ensemble`), the
whole ensemble is gathered into tensors and run through the states surrogate, and a learned well
model maps the predicted states to well rates (`history_matching.well_model`: `states_lstm`,
`states_gp_fno1d`, `states_ccr`). There is no analytical Peaceman term anywhere. Rock-to-rates
proxies (`ccr`, `gp_ccr_ar`, `lstm`, `fno1d`) are there for screening. Before a long run, check a
forward on the true rock against the observed data: an autoregressive proxy that collapses after
its first step (as `ccr_ar` does on SMALL3P_MPS) matches nothing.

**Ensemble methods** (`resopt/hm/ensemble.py`), all with Norne's setup:
- the data kept above 1e-4, each row scaled into [1, 10), and C<sub>D</sub> = 0.05 &times; the
  scaled datum, with seeded perturbations;
- Norne's Kalman gains (`kalman: norne`);
- aREKI with Norne's adaptive &alpha; (row means of &frac12;(D&minus;S)<sup>T</sup>C<sub>D</sub><sup>&minus;1</sup>(D&minus;S),
  stopping at &Sigma;1/&alpha; = 1), ES-MDA, EKI, EnKF (windowed), EnRML, IES and IES2;
- at most 20 iterations, no localisation and no inflation unless asked for;
- Norne's keep-or-discard rule: an iteration's ensemble is kept only when its mean-prediction RMSE
  improves, and the last one kept is the calibrated ensemble.

**Parameterisations** (`resopt/hm/param.py`): `direct` (the ln k and porosity fields themselves),
`vcae` (a joint permeability + porosity variational convolutional autoencoder), `level_set`, `pca`,
`dct`, and others.

**Checks.** Each run's best-fitting member is run once in NVRS-CUDA. The report compares it with the
observed data, next to the ensembles' production curves (Norne's `plot_rsm`).

**Comparing the methods and building the report** (`scripts/study`):

```bash
# every method, direct then VCAE, on the states surrogate: 500 members, cap 20, best member in NVRS
CMP_FWD=states_lstm CMP_N=500 CMP_PARAMS=direct python scripts/study/hm_compare.py EKI EnRML IES2 aREKI IES ESMDA EnKF
# the forward surrogate, the history matches and the optimisation on one page
python scripts/study/final_report.py      # runs/study/SMALL3P_MPS/final_report/Final.html
```

`scripts/study/run_hm_compare.ps1` runs the comparison overnight on Windows. `watch_hm.ps1` follows
its log (iterations, loss per member, the calibrated ensemble).

**Optimisation** (`resopt/study_optimise.py`, deck section `optimisation`):
- the objective is NPV of oil and gas, net of water handling and new-well capex;
- it averages over `realisations` matched members, best fit first;
- GA places 0 to `max_new_wells` new wells and EnOpt tunes the rates (`GA+EnOpt`), or GA, PSO or
  EnOpt alone;
- the top plans are confirmed in NVRS-CUDA;
- sweeps map NPV over a new well's (I, J) and over the rates;
- the report adds 3-D placement views, the placement's evolution per generation and the NPV rise
  as GIFs.

**Other routes.**
* alpha-REKI over the Norne PINO/FNO + CCR surrogate (`surrogate` step 6).
* DDPM-DSI.
* With NVRS gradients (experimental), `ADJOINT 1` records the trajectory. The discrete adjoint
  returns dF/dlog(m) for per-layer transmissibility and pore-volume multipliers, and `nvrs-hm`
  minimises the regularised misfit by L-BFGS-B. The recursion is not yet stable on Norne; see
  [`docs/nvrs_adjoint_status.md`](docs/nvrs_adjoint_status.md).

## Running on a GPU cluster (GB200 and others)

```bash
./build_container.sh                     # or load an HPC SDK module instead
./install.sh
python -m resopt.pipeline deck --config config/resopt.yaml
```

* Ensembles (`forward`, `sur-data`) place one run per GPU (`workflow.gpus`).
* Training (`sur-train`, `ar`) uses `torchrun` DDP over `surrogate.ranks` / `ar_surrogate.ranks`.
* `workflow.ranks > 1` splits a single large model over GPUs.

## Tests

```bash
python -m pytest -q tests              # resopt (CPU)
cd surrogate/src && python -m pytest -q tests   # the surrogate's config and utility tests
```

## Licence

Apache-2.0; every source file carries the SPDX header.
