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
**browser app** in which every value of that deck is a button, toggle or stepper. The case is
Equinor's Norne field throughout: the simulator runs, the surrogate, the history match and the
well-placement study are all on Norne.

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
│   └── resopt.yaml       ← THE DECK: which tasks to run and every setting they use
├── decks/                ← NVRS run deck: NORNE.DATA
├── simulator/            ← NVRS-CUDA: mixed-precision studies and the full simulator (CUDA/C++)
├── surrogate/            ← Norne PINO/FNO surrogate: training, CCR, inference, alpha-REKI HM
│   ├── src/              ←   extract_data.py, train.py, moe_ccr.py, inference.py, run_inverse.py
│   ├── data/             ←   training tensors (scripts/get_surrogate_data.sh; not in git here)
│   └── simulator_data/   ←   the Norne corner-point deck (the same script)
├── resopt/               ← the Python application
│   ├── app/              ←   browser app (FastAPI + Monaco), NVIDIA look
│   ├── deckassist/       ←   NVRS keyword database, deck linting, hover help
│   ├── ml/               ←   timestep model, Newton-start / pressure priors
│   ├── generic_ar/       ←   autoregressive flow-map surrogate, learned well models, rate proxies
│   ├── hm/               ←   priors, the ensemble methods, parameterisations, NVRS-adjoint HM
│   ├── optim/            ←   NPV, well space, CRM proxy, GA / PSO / EnOpt
│   ├── physics/          ←   TPFA black-oil residuals (PINO loss)
│   └── pipeline.py       ←   every stage, and the deck runner
├── scripts/              ← install_nvrs.sh, get_norne.sh, get_surrogate_data.sh, nvrs_env.sh
└── tests/                ← pytest suite (CPU)
```

---

## The Norne workflow from the command line (cluster, Docker or bare metal)

Three things to do: **install once, then run everything or run one step at a time.**
Docker and bare metal use the same commands.

### 0. Go to the folder

You start in the folder that holds the three folders (`/workspace/project` in Docker):

```bash
ls                       # norne  nvrs_cuda_resopt  reservoir_simulator
cd nvrs_cuda_resopt
```

Every command below is run from `nvrs_cuda_resopt`.

### 1. Install everything (once)

```bash
./install.sh             # Python + PyTorch, PhysicsNeMo, NVRS-CUDA build, Norne data
./install.sh check       # confirms GPUs, nvcc, the nvrs_cuda binary, data and packages
```

That is all. `./install.sh` only installs what is missing, so it is safe to run again after a
failure. The NVRS-CUDA build takes 30-90 minutes the first time and detects the GPU (sm_100 on
GB200). If one part fails, rerun just that part:

```bash
./install.sh python      # .venv with PyTorch
./install.sh surrogate   # PhysicsNeMo and the surrogate's packages
./install.sh nvrs        # NVRS-CUDA and its solvers
./install.sh data        # the Norne model
```

### 2. Run the whole workflow

```bash
bash norne.sh all
```

It runs the nine steps below in order and skips the ones already finished. If it stops (time
limit, failure), run the same command again and it carries on from where it stopped.

On a cluster with a time limit per session (for example 4 hours), use:

```bash
NORNE_WALL_H=3.6 bash norne.sh all
```

Training then saves a checkpoint and stops before 3.6 hours. Run the same command in the next
session; training resumes and the chain continues.

### 3. Or run one step at a time

Run them in this order. Each step needs the ones above it.

```bash
bash norne.sh label      # 1. run 110 Norne members in NVRS-CUDA -> training data
bash norne.sh train      # 2. train the surrogate (all GPUs, DDP)
bash norne.sh metrics    # 3. training curves
bash norne.sh wells      # 4. the 13 well models and the hybrid
bash norne.sh compare    # 5. surrogate vs NVRS-CUDA, 10 trained steps
bash norne.sh allsteps   # 6. surrogate vs NVRS-CUDA, all 247 steps
bash norne.sh truedata   # 7. observed rates from the true Norne model
bash norne.sh hm         # 8. history matching (all GPUs, DDP)
bash norne.sh place      # 9. well placement
```

To see what is finished, and to redo a step:

```bash
bash norne.sh list               # [done] / [    ] for each step
bash norne.sh reset hm           # mark "hm" as not done (no data deleted), then: bash norne.sh hm
```

Where the results are:
- logs: `runs/norne_wf/logs/<step>.log`
- result pages (HTML): `runs/norne_wf/reports/`

| Step | GPUs | Time (one RTX 6000 Ada) |
|---|---|---|
| label | all, 3 NVRS runs per GPU | ~25 min |
| train | all (DDP) | ~175 s per epoch, up to 300 epochs |
| metrics, compare, truedata | 1 | minutes |
| wells | 1 | 1-2 h |
| allsteps | 1 | ~15 min |
| hm | all (DDP) | ~1.3 h |
| place | 1 | ~1 h |

### Options (environment variables, all optional)

| Variable | Default | What it does |
|---|---|---|
| `NORNE_WALL_H` | off | stop training cleanly before this many hours; rerun to resume |
| `CUDA_VISIBLE_DEVICES` | every GPU | which GPUs to use |
| `NORNE_MAX_STEPS` | 300 | maximum training epochs |
| `BATCH_PER_GPU` | 4 | members per GPU per batch |
| `SKIP_LABEL` | 0 | `1`: `all` skips labelling (copy `surrogate/data` from another machine first) |
| `PLACE_MODEL` | AUTO | matched model used by placement: AUTO, P10, P50, P90, BEST, MEAN |

Example: `CUDA_VISIBLE_DEVICES=0,1 NORNE_WALL_H=3.6 bash norne.sh train`

To train from scratch instead of resuming: move `surrogate/MODELS/PINO` aside, then
`bash norne.sh reset train` and `bash norne.sh train`.

### Docker on GB200 (aarch64, sm_100)

On a workstation, `./build_container.sh` builds the image and opens a shell in `/workspace/project`
with the three folders. On a cluster, use your site's Docker launcher and mount the folder that holds
the three folders at `/workspace/project`. The image must be aarch64: the one from
`simulator/Dockerfile` or NVIDIA's PyTorch container (`nvcr.io/nvidia/pytorch`) both are. Then do
steps 0 to 3 above. Put the folder on persistent storage so the install is done only once.

Quick check that PyTorch sees the GB200:

```bash
python -c "import torch; print(torch.cuda.get_device_capability())"    # (10, 0)
```

### Bare metal (machines without the Docker rule)

You need an NVIDIA driver, the CUDA toolkit (`nvcc`), Open MPI, `cmake`, `git` and Python 3.10+.
Put the three folders in one folder, `cd` into it, and do steps 0 to 3 above.

### The browser app (optional)

`./startup.sh --gui`, then open http://127.0.0.1:8770 (through an SSH tunnel on a remote machine).
It shows the same steps and the same results as the command line.

---

## Run it: step by step

Do these in order on a Linux machine with an NVIDIA GPU, Docker or Podman, and `nvidia-smi`
working. You do not choose a CUDA version or a GPU architecture: both are taken from your machine.

**1. Get the code.** This folder and `norne`, which holds the surrogate's training data:

```bash
git clone --branch feature/norne-examples --single-branch --filter=blob:none --sparse \
  https://github.com/clementetienam/physicsnemo.git
cd physicsnemo
git sparse-checkout set examples/reservoir_simulation/reservoir_characterisation/nvrs_cuda_resopt examples/reservoir_simulation/reservoir_characterisation/norne
cd examples/reservoir_simulation/reservoir_characterisation/nvrs_cuda_resopt
```

**2. Start the container.** You land in a shell at `/workspace/project`, the folder above this one
(with `norne/`, `nvrs_cuda_resopt/` and `reservoir_simulator/`), mounted. Then `cd nvrs_cuda_resopt`:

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
| `check` | what is ready: GPUs, compilers, binaries, data, packages | seconds |

The Norne surrogate (`surrogate/`) also needs its training tensors: `bash scripts/get_surrogate_data.sh`
(from `../norne`, Git LFS).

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
| `priors` | two-point Gaussian fields as in Norne: ensemble size, ranges, correlation, seed |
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

## The Norne study: history matching and well placement

Every stage runs on Norne (46 x 112 x 22 corner-point cells, 44,431 active, 3,312 days of
history). The chain is the PhysicsNeMo Norne workflow with NVRS-CUDA as the simulator, followed by
the optimisation:

| Step | Stage | What it does |
|---|---|---|
| 1 | `sur-data` | 200 prior members (100 from `sgsim.out`, 100 from Equinor's `NorneInitialEnsemble`), each with its own permeability, porosity and 53 fault multipliers, run in NVRS-CUDA and packed into training tensors |
| 2 | `sur-train` | the PINO surrogate of pressure and saturations, physics loss always on, DDP over the GPUs |
| 3 | `sur-infer` | the surrogate and its learned well model (CCR or LSTM, `Train_Moe`) against NVRS-CUDA on held-out members; the forward on the reference rock is checked before any history match |
| 4 | `sur-hm` | aREKI through the surrogate on permeability (as k/k<sub>max</sub>), porosity and the fault multipliers; the best member is run once in NVRS-CUDA |
| 5 | `optimise` | new-well locations and the rates of every well, by GA, PSO, EnOpt or GA+EnOpt, on NPV over the matched members; the top plans are confirmed in NVRS-CUDA |
| 6 | `report` | `runs/report.html` |

```bash
python -m resopt.pipeline sur-data            # label: about five hours for 200 members on one GPU
python -m resopt.pipeline sur-train --ranks 2
python -m resopt.pipeline sur-infer
python -m resopt.pipeline sur-hm
python -m resopt.pipeline optimise
python -m resopt.pipeline report
```

**Forward model.** As in the Norne example (`ensemble_pytorch` then `Forward_model_ensemble`), the
whole ensemble is gathered into tensors and run through the states surrogate, and a learned well
model maps the predicted states to well rates. There is no analytical Peaceman term anywhere in the
learned forward.

**Ensemble methods** (`resopt/hm/ensemble.py`), all with Norne's setup:
- the data kept above 1e-4, each row scaled into [1, 10), and C<sub>D</sub> = 0.05 &times; the
  scaled datum, with seeded perturbations;
- Norne's Kalman gains (`kalman: norne`);
- aREKI with Norne's adaptive &alpha; (row means of &frac12;(D&minus;S)<sup>T</sup>C<sub>D</sub><sup>&minus;1</sup>(D&minus;S),
  stopping at &Sigma;1/&alpha; = 1), ES-MDA, EKI, EnKF (windowed), EnRML, IES and IES2;
- at most 20 iterations, no localisation and no inflation unless asked for;
- Norne's keep-or-discard rule: an iteration's ensemble is kept only when its mean-prediction RMSE
  improves, and the last one kept is the calibrated ensemble.

**Parameterisations** (`resopt/hm/param.py`): `direct` (the cell fields themselves), `vcae` (a
joint permeability + porosity variational convolutional autoencoder), `level_set`, `pca`, `dct`,
and others.

**Optimisation** (deck section `optimisation`):
- the objective is NPV of oil and gas, net of water handling and new-well capex;
- it averages over `realisations` matched members, best fit first;
- GA places 0 to `max_new_wells` new wells and EnOpt tunes the rates (`GA+EnOpt`), or GA, PSO or
  EnOpt alone;
- the top plans are confirmed in NVRS-CUDA.

**Other routes.**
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
