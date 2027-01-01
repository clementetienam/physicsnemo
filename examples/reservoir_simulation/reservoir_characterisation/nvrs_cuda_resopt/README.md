# NVRS_CUDA_RESOPT: Reservoir Simulation, Surrogates, History Matching and Optimisation on GPUs

**Author:** Clement Etienam

**Manuals**, both in [`docs/`](docs): the [NVRS-ResOpt manual](docs/NVRS_ResOpt_manual.pdf) (this application) and the
[NVRS-CUDA manual](docs/NVRS_CUDA_manual.pdf) (the simulator: every keyword, how to run it, the methods).

One self-contained application for the whole reservoir workflow on NVIDIA GPUs:

* **simulate** with NVRS-CUDA, the fully implicit black-oil simulator with the mixed-precision CPR
  solver (AmgX, HYPRE or Ginkgo inside an FP64 Krylov), the Tensor Core Jacobian, and a Newton start
  learned online while the run goes;
* **label data and train surrogates**: the Norne PINO/FNO surrogate, with NVRS-CUDA replacing OPM Flow
  as the labelling simulator, and an autoregressive flow-map surrogate for any deck;
* **learn the solver's own aids**: timestep prediction and Newton-start priors from earlier runs;
<!-- (2026-12-17) * **history match**: seven ensemble methods (ES-MDA, aREKI, EKI, EnKF, EnRML, IES, IES2) set up as
  in the Norne example, on the surrogate or on NVRS, in the cell fields directly or through a joint
  permeability + porosity VCAE, level set, PCA or DCT; DDPM-DSI; and (experimental) gradients from
  the simulator's adjoint; -->
* **history match**: aREKI by default (ES-MDA, EnRML and IES2 on request), on the surrogate with NVRS-CUDA
  checks, in the cell fields directly or through a VCAE, level set, PCA or DCT; DDPM-DSI; optional
  Bayesian samplers from the prior (tempered SMC with pCN moves, pCN-MCMC, random-walk MCMC); optional
  Levenberg-Marquardt or adjoint refinement in NVRS-CUDA (the adjoints are experimental);
* **optimise**: well placement, completions and rates by GA, PSO, EnOpt (StoSAG) or GA+EnOpt on NPV,
  over the history-matched realisations, with the best plans confirmed in NVRS.

From the command line everything goes through one script, **`nvrs_wf.sh`** (next section): install,
the whole workflow, any single step, or one deck in the simulator. A YAML deck (`config/resopt.yaml`)
and a browser app drive the same work for those who prefer them; both are optional. The closed-loop
field study (truth, prior, surrogate, history match, optimisation, report) has its own deck per
case, `config/small3p.yaml` and `config/small3p_mps.yaml`.

Nothing outside the repository is needed. The simulator source, the surrogate code and the decks are
in this folder. The Norne surrogate's training tensors and corner-point deck (about 1.3 GB) are
tracked with Git LFS in the sibling folder `../norne`, and `scripts/get_surrogate_data.sh` copies
them into `surrogate/`.

```
nvrs_cuda_resopt/
├── nvrs_wf.sh            ← START HERE: install, run the whole workflow or any step, run one deck
├── nvrs_wf/              ←   one script per step (1_label.sh ... 9_place.sh) and run_all.sh
├── install.sh            ←   the installer that `bash nvrs_wf.sh install` calls
├── startup.sh            ← optional: the YAML deck runner and the browser app
├── build_container.sh    ← NVIDIA HPC SDK container with this folder mounted
├── docs/                 ← the two manuals, the GUI and YAML guide, technical notes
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

## The browser app in one minute

![The resopt GUI: the front panel, the run viewer on Simulate, then the other steps](docs/gui_tour.gif)

*The app opens on a front panel of modules. The tour then opens **Simulate**, whose run viewer browses to a folder and opens its run by itself, plays pressure and then water saturation over all 248 report steps in 3-D (WebGL, up to 60 steps a second), rotates the model and places a new well by clicking a cell, beside the well curves from the summary files. Each module opens as its own page (a **Click to open** button on every module), and **All steps** (or the browser's Back) returns to the list. The Norne steps in order: simulate, label, train, well models, compare with NVRS-CUDA, the
out-of-time test, history matching (aREKI, with the forward, the samplers and the adjoint as options), Bayesian
HM, adjoint HM, well placement and the control adjoint. Start it with `bash startup.sh` and open
`http://localhost:8770`; `#hm`, `#bayes` and the other step names in the address open that page directly.*

---

## Norne at a glance: the mathematics and the numbers

**State and data.** Norne is a three-phase black-oil model on a $`46\times112\times22`$ corner-point grid with 44,431
active cells, 22 producers and 247 report steps over 3,312 days. The unknown rock is
$`m = \bigl(k/k_{\max},\ \phi,\ f\bigr)`$: permeability as a fraction of its maximum, porosity and the fault
multipliers. The observed rates are synthetic. They come from OPM Flow run on a hidden true rock, so the data
and the forward model NVRS-CUDA are two different simulators.

![Norne permeability and porosity, turning](surrogate/docs_figs/norne/norne_rock.gif)

### Notation

| Symbol | Meaning |
|---|---|
| m | rock: permeability over its maximum, porosity, fault multipliers |
| u | state of a cell: pressure and saturations |
| q, y | well controls and well rates |
| a1 ... a10 | anchors, the ten report steps the networks predict |
| Gθ | surrogate of the states, with weights θ |
| h | well model: from states to rates |
| g, gθ | rock to rates: simulator and surrogate |
| d, Nd | observed rates and their number |
| CD | covariance of the data noise |
| b, CM | mean and covariance of the surrogate's error |
| C | total covariance, CD + CM |
| τ | correlation time of the surrogate's error |
| Ψ | half the squared misfit, weighted by C |
| Ne | number of ensemble members (200) |
| α | inflation of an update; one means a single full step |
| ρcw | localisation between grid column c and well w |
| k, ϕ | permeability (mD) and porosity |
| R², SSIM | coefficient of determination; structural similarity of two maps |
| misfit | mean squared error over the noise variance; near one is within the noise |
| NPV | net present value of a well plan |

### Forward surrogate

Four U-FNO networks in NVIDIA PhysicsNeMo, one each for $`p`$, $`S_w`$, $`S_o`$ and $`S_g`$, advance the state between
10 anchor report steps, $`u_{n+1} = \mathcal{F}_\theta\bigl(u_n,\ m,\ q_n,\ \gamma(\Delta t_n),\ \gamma(t_n)\bigr)`$, with
Fourier encodings $`\gamma`$ of the step length and the time. Training uses 100 NVRS-CUDA runs, 300 epochs and 60 more on the
final runs, and always carries the black-oil residual $`R`$ and a near-well term. The last 60 epochs add a term $`\mathcal{L}_{\rm front}`$ on
saturation jumps between neighbouring cells. `nvrs_wf.sh train` uses all these terms from the first epoch for 300 epochs in all:

```math
\mathcal{L}(\theta) = \sum_n \bigl\| u_{n+1}-\hat u_{n+1}\bigr\|^2
+ \lambda_{w} \sum_n \bigl\| u_{n+1}-\hat u_{n+1}\bigr\|_{\text{wells}}^2
+ \lambda \sum_n \bigl\| R\bigl(\hat u_{n+1};\hat u_n\bigr)\bigr\|^2 + \lambda_f \mathcal{L}_{\rm front} .
```

Ten runs are held out. The movie shows one of them: NVRS-CUDA on top, the surrogate on its own predictions from
day 0 in the middle, the difference below.

![Surrogate against NVRS-CUDA on a held-out run](surrogate/docs_figs/norne/surrogate.gif)

| ten held-out runs | pressure | water saturation | oil saturation | gas saturation |
|---|---:|---:|---:|---:|
| mean $`R^2`$ over cells and steps | 0.882 | 0.990 | 0.978 | 0.981 |
| mean $`R^2`$ at the last step, day 3,312 | 0.877 | 0.981 | 0.961 | 0.981 |

The mean absolute pressure error is 8.5 bar. It grows over the first 1,300 days and then levels off:

![Accuracy of the four states over time](surrogate/docs_figs/norne/surrogate_time.png)

#### With and without the physics loss

Two trainings from the same random start, on the same 100 runs, for 100 epochs. The only difference is the black-oil residual in the
loss. Mean R² on ten rocks that neither training saw:

| | Pressure | Water sat. | Oil sat. | Gas sat. | Oil rate | Water rate | Gas rate |
|---|---|---|---|---|---|---|---|
| With the residual | 0.840 | 0.993 | 0.984 | 0.985 | 0.904 | 0.895 | 0.916 |
| Without it | 0.842 | 0.994 | 0.985 | 0.985 | 0.902 | 0.894 | 0.916 |

With 100 simulated runs to learn from, both reach the same accuracy: no value changes by more than 0.009 on any rock. The residual is
held to a small share of the loss (1.6 % at the end). This is one random start per setting.

![Accuracy with and without the physics loss](surrogate/docs_figs/norne/physics_on_off.png)

#### Training on the equations alone

Four U-FNOs were also trained with no simulated labels. The rock, the initial state and the well schedule go in, and the leftover of the
black-oil equations is the loss. At prediction a correction solves the same equations approximately at each report step, without data. Mean R²
on ten rocks not used in training, over all 247 report steps (states at ten of them, rates of 22 producers at all):

| | Simulator runs for training | Pressure | Water sat. | Gas sat. | Oil sat. | Oil rate | Water rate | Gas rate |
|---|---|---|---|---|---|---|---|---|
| Data only, 100 epochs | 100 | 0.842 | 0.994 | 0.985 | 0.984 | 0.902 | 0.894 | 0.916 |
| Data and physics, 360 epochs | 110 | 0.864 | **0.994** | **0.985** | **0.984** | 0.893 | 0.892 | 0.920 |
| Physics only, networks with correction | **0** | **0.868** | 0.992 | 0.971 | 0.974 | **0.960** | **0.981** | **0.978** |
| Physics only, networks alone | 0 | 0.707 | 0.954 | 0.906 | 0.891 | 0.620 | 0.471 | 0.687 |
| Correction without networks | 0 | 0.860 | 0.995 | 0.981 | 0.983 | 0.969 | 0.985 | 0.980 |

The rates follow from the well equation, without a trained well model. The correction supplies most of the accuracy and scores about the same
without the networks. One rock takes 2.0 s on one RTX 6000 Ada and ten rocks forecast together 0.7 s each, against 26 s for one NVRS-CUDA run.
The networks give the first guess at ten report steps and the correction runs at all 247 (`physics_only.network_steps: "shown"`); the table was
made with the networks at every step (`"all"`: 16 s and 7.3 s), which scores the same.
The correction alone (`physics_only.forward: "solver"`) takes 1.6 s for one rock and 0.4 s each in a batch of ten.
Simulated states of two training rocks and two other test rocks guided the design and were never labels.

To train this way, set one line in `surrogate/src/conf/DECK_CONFIG.yaml`, or give the mode for one command:

```bash
TRAIN_MODE=physics bash nvrs_wf.sh train        # the equations alone, no simulator runs; one rock of a batch of four per GPU
TRAIN_MODE=physics bash nvrs_wf.sh all          # the same, then compare, history matching and well placement
TRAIN_MODE=data bash nvrs_wf.sh train           # simulator runs only
bash nvrs_wf.sh train                           # both (training_mode: "data_physics", the default)
```

Every command, restarts included, is in [Run everything](#2-run-everything).

The steps, settings and files are described in [surrogate/src/physics_only/README.md](surrogate/src/physics_only/README.md), and so is
how to use another reservoir: Eclipse and OPM decks are read as they are, and CMG IMEX input is converted first.
Training took 31 epochs: 8.4 hours on one RTX 6000 Ada, and 73 minutes on four GB200 with the faster update that is now in the code. On the
Ada that compares with 4.9 hours for 100 epochs on data and 16 hours for 360 epochs on data and
physics. Those two also need 100 to 110 simulator runs first: 25 minutes on one Ada, 9 on four VR NVL72 and 11 on four GB200.

![Three ways of training compared: states above, well rates below](surrogate/docs_figs/norne/physics_only.png)

**From training to a decision, without labels.** The whole workflow was run on four GB200 GPUs with `TRAIN_MODE=physics`:

| Stage | Data only | Data and physics | Physics only, with correction |
|---|---|---|---|
| Simulator runs for training, four GB200 | 11 min | 11 min | **none** |
| Training of the networks, four GB200 | 1.1 h * | 4.1 h * | 1.2 h (73 min) |
| Training of the well models, one RTX 6000 Ada | 31 min | 31 min | **none** |
| **Before the first forecast** | 1.9 h | 4.8 h | **1.2 h** |
| Forecast of one rock, one RTX 6000 Ada | 3.3 s | 3.3 s | **2.0 s** |
| Forecast per rock in a batch, workstation | **0.4 s** | **0.4 s** | 0.7 s |
| History match | not run | 2 min, 200 rocks, workstation | 2.3 to 3.6 min, 110 rocks, four GB200 |
| Well placement, search | not advised | not advised | **4.6 min**, four GB200 |
| Mean R² of the well rates, ten new rocks | 0.90 | 0.90 | **0.97** |

\* worked out from logged epoch times.

![Time before the first forecast, time of a forecast, accuracy of the rates](surrogate/docs_figs/norne/label_free_why.png)

*History match.* 110 rocks, rates of report steps 1 to 200. The best rock, run in NVRS-CUDA, has an error of 1.3 times the measurement
error, against 2.5 for the best starting rock. Over steps 201 to 247, which the match did not see, its rates reach R² 0.94 for oil, 0.99 for
water and 0.98 for gas. Ten NVRS-CUDA runs measure the forecast error before the match and three check the results. The true rock was one of
the training rocks; no simulated answer of it was used.

![History match with the label-free forecast](surrogate/docs_figs/norne/label_free_match.png)

![Permeability and porosity before and after the match](surrogate/docs_figs/norne/label_free_rock.png)

*Well placement.* Four producers and two injectors are placed on the matched rock. Each plan is run once in NVRS-CUDA, which decides:

| Forecast used in the search | NPV in the search, M$ | NPV in NVRS-CUDA, M$ | Within water limits | Search time |
|---|---:|---:|---|---:|
| **Label-free forecast** | 2,134 | **1,969** | **yes** | 4.6 min |
| CRM proxy | 6,334 | -4,045 | no | 0.2 min |
| Analytical well model | 23,024 | -1,872 | no | 0.6 min |

![New wells found with the label-free forecast](surrogate/docs_figs/norne/label_free_placement.png)

The states of a rock that was not used in training, after nine years:

![Pressure and saturations after nine years](surrogate/docs_figs/norne/label_free_fields.png)

### The hybrid forward model

Thirteen well models turn states, or rock and controls, into rates. Each is scored per rate on the held-out runs, inside
the 3,312 days of history. History matching uses the best model of each rate among those that read the surrogate's states:

| quantity | model | reads | $`R^2`$, held-out runs |
|---|---|---|---:|
| **Stage 1: reservoir state** | | | |
| pressure | U-FNO | rock, controls, previous state, time | 0.882 |
| water saturation | U-FNO | rock, controls, previous state, time | 0.990 |
| gas saturation | U-FNO | rock, controls, previous state, time | 0.981 |
| oil saturation | 1 - water - gas | predicted water and gas saturation | 0.978 |
| **Stage 2: well rates** | | | |
| **WOPR** (oil) | **1-D FNO** | states and permeability at the completions, time, schedule | 0.982 |
| **WWPR** (water) | **CCR mixture (XGBoost), soft gate** | states and permeability at the completions, time | 0.961 |
| **WGPR** (gas) | **1-D FNO** | states and permeability at the completions, time, schedule | 0.981 |

The CCR mixture does not read the controls, so its water rates hold for the historical schedule only.

| All thirteen models | Rates of the best models against NVRS-CUDA |
|:--:|:--:|
| ![well models](surrogate/docs_figs/norne/well_models.png) | ![rates](surrogate/docs_figs/norne/surrogate_rates.png) |

**Ten rocks used for nothing else.** The frozen surrogate, started from the training-mean initial state, reaches a mean
$`R^2`$ of 0.864 for pressure (one rock falls to 0.64), 0.994 for water, 0.984 for oil and 0.985 for gas saturation. Over all 247
steps the hybrid's rates reach 0.893, 0.892 and 0.920 for oil, water and gas.

![Ten independent test rocks](surrogate/docs_figs/norne/test_rocks.png)

**Against forecasts that need no network.** With its mean error removed, as in the match, the surrogate is level with or ahead of an
average of other simulated rocks. Every run follows one well schedule, which makes that average a strong reference. Mean $`R^2`$ of the rates on the same ten rocks, all 247 steps:

| forecast | WOPR | WWPR | WGPR |
|---|---:|---:|---:|
| average of nine other simulated rocks | 0.970 | 0.916 | 0.971 |
| average of the 200 prior rocks | 0.973 | 0.920 | 0.973 |
| surrogate | 0.893 | 0.892 | 0.920 |
| **surrogate, mean error removed** (used in the match) | **0.967** | **0.937** | **0.976** |

![The surrogate against forecasts that need no network](surrogate/docs_figs/norne/baselines.png)

**Past the history.** Five held-out runs were continued from day 3,312 to day 3,650 with the last controls held:

| hybrid, pooled $`R^2`$ | WOPR | WWPR | WGPR |
|---|---:|---:|---:|
| inside the history | 0.982 | 0.961 | 0.981 |
| after day 3,312 | 0.878 | 0.944 | 0.902 |

![Well models inside and past the history](surrogate/docs_figs/norne/out_of_time.png)

An ensemble forecast of 200 members at all 247 steps takes 74 to 76 s on two GPUs (RTX 6000 Ada and RTX A6000), 0.4 s per
member, against 23 to 32 s for one NVRS-CUDA run.

### History matching

The surrogate has its own error, and a match that ignores it changes the rock to fit it. Ten calibration rocks, run in both
the simulator and the surrogate, give the mean error $`\hat b`$, which is added to the surrogate, and a covariance $`C_M`$ that
is correlated in time within each well and phase:

```math
\Phi(m) = \tfrac12\bigl\|(C_D + C_M)^{-1/2}\bigl(d - \hat b - G(m)\bigr)\bigr\|^2 , \qquad
(C_M)_{ab} = \sigma_a \sigma_b\, e^{-|t_a - t_b|/\tau} .
```

aREKI (adaptive regularised ensemble Kalman inversion, Iglesias and Yang) updates 200 members, each grid column from the
wells near it. The noise is 10 % of each rate plus 5 % of the mean rate. The first 200 report steps are matched and the last
47 are held back. One update completes each match, 400 surrogate runs in about 100 s, and NVRS-CUDA then runs the average of the
matched rocks once.

Cases 1 to 3 are three different true rocks matched to rates. Case 4 is case 2 with a 4D seismic map added. Permeability is
scored on $`\ln k`$ (k in mD, floor 1 mD), which weighs every cell alike; the maps show the same quantity.

| case | rock | misfit, matched | misfit, held back | held-back $`R^2`$ oil / water / gas | $`R^2`$ of $`\ln k`$ | porosity $`R^2`$ |
|---|---|---:|---:|---|---:|---:|
| 1 | prior average | 4.94 | 17.34 | 0.908 / 0.914 / 0.968 | 0.681 | 0.209 |
| 1 | **matched average** | **3.77** | **5.00** | 0.847 / 0.963 / 0.961 | **0.737** | 0.218 |
| 2 | prior average | 9.98 | 4.14 | 0.937 / 0.978 / 0.956 | 0.777 | 0.259 |
| 2 | **matched average** | **4.11** | **2.26** | 0.939 / 0.988 / 0.969 | **0.783** | 0.237 |
| 3 | prior average | 13.30 | 85.13 | 0.636 / 0.795 / 0.942 | 0.653 | 0.214 |
| 3 | **matched average** | **6.72** | **3.55** | 0.871 / 0.974 / 0.977 | **0.771** | 0.201 |
| 4 | **matched average** | **5.13** | **2.21** | 0.947 / 0.986 / 0.973 | **0.777** | 0.235 |

The misfit falls in every case, and the permeability improves most where the prior has most to learn. Porosity results were
suboptimal, because rates respond to flow capacity and hardly to storage.

**Ten rocks not used in development, with and without the surrogate.** The same match was run unchanged on ten new rocks, then
repeated with NVRS-CUDA in place of the surrogate (200 prior runs, 101 min on one RTX 6000 Ada). Medians for the misfit, means for $`R^2`$:

| average rock | misfit, matched | misfit, held back | held-back $`R^2`$ oil / water / gas | $`R^2`$ of $`\ln k`$ | porosity $`R^2`$ |
|---|---|---|---|---|---|
| prior | 11.45 | 8.38 | 0.728 / 0.934 / 0.936 | 0.66 | 0.28 |
| matched with the surrogate | 8.54 | 7.21 | 0.799 / 0.956 / 0.943 | 0.69 | 0.28 |
| matched with NVRS-CUDA | 2.59 | 4.05 | 0.874 / 0.974 / 0.973 | 0.72 | 0.27 |

![The match with the surrogate and with NVRS-CUDA](surrogate/docs_figs/norne/with_without_surrogate.png)

The simulator gives the better match. For one study, or several that share a prior and a schedule, use NVRS-CUDA directly. The
surrogate repays its 25 min of simulation and 16 h of training after 2,000 to 4,500 new forecasts, for example in long sampler runs.

**Training time on several GPUs.** The same training on a node of four GPUs (`--gpus 4`):

| GPUs | 300 epochs | against one Ada |
|---|---|---|
| one RTX 6000 Ada | 14.5 h (about 16 h for the 360 epochs of the study) | 1.0 |
| four VR NVL72 | 4 h 01 min | 3.6 times faster |
| four GB200 | 3 h 28 min | 4.2 times faster |

![Training time and break-even](surrogate/docs_figs/norne/training_time_gpus.png)

Both four-GPU times are complete runs, 41 s per epoch on GB200 and 48 s on VR NVL72. On VR NVL72 the physics loss ran uncompiled, because
the PyTorch compiler does not support that GPU yet. Trained once on such a node and then used on the workstation, the surrogate
repays after about 500 to 1,200 forecasts with four GB200 GPUs and 600 to 1,400 with four VR NVL72. This saves waiting time; it does not change the accuracy of the match.

**When to use which.** Times are for the workstation. "After training" means 25 min of training runs and about 16 h of training
on one Ada, or about 4 h on a four-GPU node.

| Task | With NVRS-CUDA | With the surrogate | Better choice |
|---|---|---|---|
| One history match, 200 new runs | 101 min | 2 min, after training | **NVRS-CUDA** |
| Several matches, same prior and schedule | 101 min once, runs shared | 2 min each, after training | **NVRS-CUDA** |
| Many matches, each with 200 new runs | 45 to 101 min each | 2 min each, after training | **surrogate** from 10 to 22 matches; 3 to 7 if trained on four GPUs |
| Long sampler, 28,000 runs | 4 to 10 days | 2.9 h, after training | **surrogate** |
| Well placement, about 130 runs | 66 min | not used: a plan must be exact | **NVRS-CUDA** |
| Final check of a model or a plan | 23 to 32 s per run | not exact enough | **NVRS-CUDA** |
| Slower simulator, 1 h per run (estimate) | 1 h per run | 0.4 s, after 110 training runs | **surrogate** from about 130 runs |

The sampler's simulator time is 28,000 runs of 13.6 to 31 s. The last row assumes the same training time and accuracy.

**Prior and matched ensembles, case 2.** All 200 models before (green) and after (blue) the match, for the 22 producers.
The data are red; the dotted line ends the matched period.

| | prior ensemble | matched ensemble |
|:--:|:--:|:--:|
| WOPR | ![WOPR prior](surrogate/docs_figs/norne/wopr_prior.png) | ![WOPR matched](surrogate/docs_figs/norne/wopr_matched.png) |
| WWPR | ![WWPR prior](surrogate/docs_figs/norne/wwpr_prior.png) | ![WWPR matched](surrogate/docs_figs/norne/wwpr_matched.png) |
| WGPR | ![WGPR prior](surrogate/docs_figs/norne/wgpr_prior.png) | ![WGPR matched](surrogate/docs_figs/norne/wgpr_matched.png) |

![Field and well D-3AH, prior and matched ensembles](surrogate/docs_figs/norne/hm_ensemble.png)

![P10, P50 and P90 of the rates, prior and matched](surrogate/docs_figs/norne/hm_rates_p10_p50_p90.png)

**The rock, case 2.** $`\ln k`$ rebuilt step by step as the data arrive, then the averages and the percentiles:

![Permeability reconstruction](surrogate/docs_figs/norne/permeability_reconstruction.gif)

![True rock, prior average and matched average](surrogate/docs_figs/norne/hm_rock.png)

**The best permeability rebuilt with each forward model.** The surrogate's best rock is case 2, NVRS-CUDA's best is new rock 3.
All panels show $`\ln k`$:

![Permeability matched with NVRS-CUDA, matched with the surrogate, and the true rock](surrogate/docs_figs/norne/best_permeability.png)

**Field water rate of the ten new rocks,** for the prior average and for the rocks matched with each forward model. The data are red:

![Field water rate of ten rocks](surrogate/docs_figs/norne/ten_rocks_water.png)

| $`\ln k`$, P10, P50 and P90 of 200 rocks | Porosity, P10, P50 and P90 of 200 rocks |
|:--:|:--:|
| ![permeability percentiles](surrogate/docs_figs/norne/hm_perm_p10_p50_p90.png) | ![porosity percentiles](surrogate/docs_figs/norne/hm_poro_p10_p50_p90.png) |

**Pressure and saturations** in NVRS-CUDA on the true rock, the prior average and the matched average:

![Matched states](surrogate/docs_figs/norne/matched_states.gif)

**4D seismic, case 4.** The change of the depth-averaged P-wave velocity between days 316 and 2,491, in a cosine basis:

![Seismic map](surrogate/docs_figs/norne/hm_seismic.png)

With the map $`R^2`$ of $`\ln k`$ is 0.777, against 0.783 without it, and porosity 0.235 against 0.237. The gain from seismic was
suboptimal, because the surrogate's error on the map is almost two thirds of its signal.

**What the surrogate's error does to a match, and a sampler as a check.** Case 1 was repeated with the surrogate's error scaled
by $`s`$, without localisation, and with tempered sequential Monte Carlo (SMC, pCN moves, 200 particles, no localisation):

| case 1, average rock in NVRS-CUDA | updates | surrogate runs | misfit, matched | misfit, held back | $`R^2`$ of $`\ln k`$ | porosity $`R^2`$ |
|---|---:|---:|---:|---:|---:|---:|
| prior average | | | 4.94 | 17.34 | 0.68 | 0.21 |
| **aREKI, $`s=1`$ (used)** | 1 | 400 | **3.77** | 5.00 | **0.74** | **0.22** |
| aREKI, $`s=0.05`$ | 1 | 400 | 5.08 | 4.51 | 0.70 | 0.19 |
| aREKI, $`s=10^{-4}`$, error left out | 3 | 800 | 5.42 | 4.20 | 0.54 | -0.06 |
| aREKI, $`s=1`$, not localised | 1 | 400 | 3.43 | 3.10 | 0.70 | 0.12 |
| SMC, $`s=1`$ | 10 | 4,200 | 7.51 | 5.39 | 0.50 | -0.37 |
| SMC, $`s=0.05`$ | 19 | 7,800 | 8.23 | 9.63 | 0.21 | -0.21 |

![Step size alpha and the path from prior to posterior](surrogate/docs_figs/norne/alpha.png)

![Misfit and rock of each variant](surrogate/docs_figs/norne/variants.png)

Leaving the error out damages the rock although the held-back forecast still improves. SMC reaches the posterior, but its 200
particles descend from only 6 prior rocks with $`s=1`$ and from one with $`s=0.05`$, so its average is close to a single rock. That
holds for this budget; SMC needs many more particles on a field of this size.

**Which part of the method matters.** Cases 1 to 3 were matched again with one part removed. Each cell gives cases 1 / 2 / 3 for
the average rock, run in NVRS-CUDA:

| setting | misfit, matched | misfit, held back | $`R^2`$ of $`\ln k`$ |
|---|---|---|---|
| prior average | 4.94 / 9.98 / 13.30 | 17.34 / 4.14 / 85.13 | 0.68 / 0.78 / 0.65 |
| **method as used** | 3.77 / 4.11 / 6.72 | 5.00 / 2.26 / 3.55 | **0.74 / 0.78 / 0.77** |
| mean error not removed | 4.88 / 10.04 / 33.23 | 18.38 / 4.15 / 32.47 | 0.68 / 0.78 / 0.61 |
| error independent in time | 5.14 / 3.22 / 15.48 | 5.05 / 3.21 / 6.73 | 0.69 / 0.72 / 0.68 |
| no $`C_M`$ | 5.42 / 13.21 / 46.04 | 4.20 / 9.71 / 6.65 | 0.54 / 0.50 / 0.39 |
| no $`C_M`$, mean error not removed | 25.53 / 11.54 / 43.01 | 25.36 / 9.38 / 18.85 | 0.02 / 0.15 / 0.21 |
| no localisation | 3.43 / 6.21 / 9.61 | 3.10 / 2.36 / 4.33 | 0.70 / 0.73 / 0.72 |

![Cases 1 to 3 with one part of the method removed](surrogate/docs_figs/norne/ablation.png)

The method as used gives the best rock in all three cases, level with the prior in case 2. Without $`C_M`$ the rock is worse than the
prior every time. Without the mean correction cases 1 and 2 return the prior. In case 1 some variants forecast the held-back steps
better, but with a worse rock. Each setting was matched once, on the rocks used in development.

The mean-error correction, the time-correlated $`C_M`$ and the per-column update are the defaults of
`competition_settings` in `surrogate/src/conf/DECK_CONFIG.yaml` (`inverse/local_update.py`). The rock-physics step of case 4 is not part of this repository.

### Well placement

Four producers and two injectors are placed, and their rates set, with every plan run in NVRS-CUDA: a genetic search on
the locations, then SLSQP on the rates, within the water limits. The objective is the field's NPV gain over the history wells alone.

| rock used in the search | gain on the true rock, median (M\$) | range over 4 time-step limits | peak water produced / injected (sm³/day) |
|---|---:|---|---|
| prior average | 562 | 518 to 661 | 6,380 / 8,940 |
| matched average, case 1 | 466 | 407 to 565 | 6,269 / 8,119 |
| true rock (upper reference) | 692 | 657 to 758 | 8,263 / 11,645 |

All three plans raise the field's value on the true rock and stay within the water limits. The plan made on the matched average is
worth less than the plan made on the prior average at every time-step limit, by 71 to 120 M\$: in this case the match improved the
forecast of the existing wells but not the choice of new ones. Compare plans on one GPU only; two GPU models take different
substeps and shift a gain by about 100 M\$.

**Searching over several rocks.** The search was repeated with the mean gain over four members of an ensemble as its objective, from three
starting points each, and every plan was then run on ten other members of its ensemble and on the true rock (one time-step limit, one GPU).

| plan made on | mean gain in the search (M\$) | mean on ten other members (M\$) | true rock (M\$) | members within the water limits |
|---|---:|---:|---:|---:|
| prior, 4 members, start 1 | 1,179 | 1,033 | 986 | 10 of 10 |
| prior, 4 members, start 2 | -59 | -128 | -134 | 6 of 10 |
| prior, 4 members, start 3 | 281 | 231 | 179 | 5 of 10 |
| prior, average rock | 607 (that rock) | 518 | 518 | 9 of 10 |
| matched, 4 members, start 1 | 1,283 | 943 | 902 | 9 of 10 |
| matched, 4 members, start 2 | 789 | 728 | 354, breaks a limit | 8 of 10 |
| matched, 4 members, start 3 | 523 | 280 | 258 | 4 of 10 |
| matched, average rock | 495 (that rock) | 343 | 407 | 9 of 10 |

The starting point of the search matters more than the match. Use several starts, and test the plan on members the search did not use.

![Plans tested on ten other members and on the true rock](surrogate/docs_figs/norne/placement_robust.png)

**The genetic search is needed.** With only its first generation of twelve plans, SLSQP on the rates (97 and 101 runs in all) found no plan
within the water limits on the matched or the prior average, and its final plans lose 1,118 and 1,163 M\$ on the true rock at the
10-day step limit.

![Well placement: search, wells, gains, controls and peak water](surrogate/docs_figs/norne/placement.png)

**Status of the adjoints.** The NVRS-CUDA control adjoint and rock adjoint run (one backward pass after the
forward) but do not yet pass their finite-difference gradient checks; until they do, placement and the
history match use derivative-free and finite-difference methods.

---

## The workflow from the command line (cluster, Docker or bare metal)

One script, `nvrs_wf.sh`, installs everything and runs the whole workflow or any single step.
Docker and bare metal use the same commands. The reservoir model is the one set in
`surrogate/src/conf/DECK_CONFIG.yaml` (Norne as shipped; see "Another reservoir model" below).

### 0. Get the code, start the container, go to the folder

**Get the code** (the three folders):

```bash
git clone --branch feature/norne-examples --single-branch --filter=blob:none --sparse \
  https://github.com/clementetienam/physicsnemo.git
cd physicsnemo
git sparse-checkout set examples/reservoir_simulation/reservoir_characterisation/nvrs_cuda_resopt \
  examples/reservoir_simulation/reservoir_characterisation/norne \
  examples/reservoir_simulation/reservoir_characterisation/reservoir_simulator
cd examples/reservoir_simulation/reservoir_characterisation
```

You are now in `examples/reservoir_simulation/reservoir_characterisation/`, the folder that holds the three folders.

**Docker** (skip on bare metal):

```bash
cd nvrs_cuda_resopt && ./build_container.sh
```

It builds the NVIDIA HPC SDK image matched to your driver's CUDA version (the first build downloads
about 7 GB) and opens a shell in `/workspace/project`, which is the folder with the three folders,
mounted. Running it again in another terminal joins the same container. On a cluster, use your site's
Docker launcher instead and mount the folder that holds the three folders at `/workspace/project`.

**Then, in the container or on bare metal:**

```bash
ls                       # norne  nvrs_cuda_resopt  reservoir_simulator
cd nvrs_cuda_resopt
```

Every command below is run from `nvrs_cuda_resopt`.

### 1. Install everything (once)

```bash
bash nvrs_wf.sh install
```

This installs Python and PyTorch, PhysicsNeMo and the surrogate's packages, builds NVRS-CUDA with
its solver libraries for the GPU it finds (sm_100 on GB200), fetches the Norne data, copies the
surrogate's Norne deck and tensors from `../norne` into `surrogate/` (`scripts/get_surrogate_data.sh`,
through Git LFS, so `git lfs` must be installed), then checks it all. Only what is missing is installed, so rerun it after a failure. The first NVRS-CUDA build
takes 30-90 minutes.

### 2. Run everything

Choose what the surrogate learns from, and use that command **every time**, restarts included:

| The surrogate learns from | Command | Steps |
|---|---|---|
| **the equations alone**, no simulator runs for training | `TRAIN_MODE=physics bash nvrs_wf.sh all` | train, compare, allsteps, truedata, hm, place |
| simulator runs and the equations (the default) | `TRAIN_MODE=data_physics bash nvrs_wf.sh all` | label, train, metrics, wells, compare, allsteps, truedata, hm, place |
| simulator runs alone | `TRAIN_MODE=data bash nvrs_wf.sh all` | the same nine |

The first lines on the screen say which one is running: `learns from: physics`. Without `TRAIN_MODE` the scripts use
`training_mode` in `surrogate/src/conf/DECK_CONFIG.yaml`. If that differs from the last run, they stop and print the command to use.

#### The whole workflow without labels, from start to finish

```bash
cd nvrs_cuda_resopt
bash nvrs_wf.sh install                       # once
TRAIN_MODE=physics bash nvrs_wf.sh all        # every step, on every GPU of the node
```

**If it stops** (session over, an error, Ctrl+C), run the same command again. Finished steps are skipped and training goes on from
its last checkpoint:

```bash
TRAIN_MODE=physics bash nvrs_wf.sh all
```

The train step shows its table of stages again each time until its forecast is done. Stages marked `finished` are not trained again.

**To run only some steps:**

```bash
TRAIN_MODE=physics bash nvrs_wf.sh train                # the networks, then a forecast of the test rocks
TRAIN_MODE=physics bash nvrs_wf.sh compare allsteps     # the score against NVRS-CUDA
TRAIN_MODE=physics bash nvrs_wf.sh truedata hm          # observed rates, then history matching
HM_METHODS="aREKI,ESMDA" TRAIN_MODE=physics bash nvrs_wf.sh hm   # two methods from the same rocks; the best goes on
TRAIN_MODE=physics bash nvrs_wf.sh place                # well placement
```

**To see where it is**, in another terminal:

```bash
bash nvrs_wf.sh list                          # finished steps and result pages
tail -f runs/norne_wf/logs/train.log          # the log of a step: train, compare, hm, place ...
```

**To get a newer version of the code:**

```bash
git pull --ff-only
```

This can be done while a step runs: that step keeps the code it started with, and the next one uses the new code.

#### Sessions with a time limit

On a cluster with a limit per session (for example 4 hours), add `NORNE_WALL_H`:

```bash
NORNE_WALL_H=3.6 TRAIN_MODE=physics bash nvrs_wf.sh all         # without labels
NORNE_WALL_H=3.6 TRAIN_MODE=data_physics bash nvrs_wf.sh all    # with simulator runs
```

Training saves a checkpoint and stops before 3.6 hours. Run the same command in the next session.

With simulator runs, plan two sessions for Norne on four GB200 GPUs: `label` takes about 20 minutes and training 3 h 30 min, so a session of
4 to 5 hours ends in the well models; history matching and well placement go in the next one.

The checkpoints must survive between sessions. If `NVRS_WORK` points to `/tmp`, they are lost when the session ends and
training starts again from epoch 1; `train` prints a warning in that case. Use a permanent disk.

### 3. Or run the steps one at a time, in this order

These are the nine steps with simulator runs, the default. Without labels, use the commands above.

```bash
bash nvrs_wf.sh label       # 1. simulate the prior members in NVRS-CUDA -> training data
bash nvrs_wf.sh train       # 2. train the surrogate (all GPUs, torchrun DDP)
bash nvrs_wf.sh metrics     # 3. training curves
bash nvrs_wf.sh wells       # 4. the 13 well models and the per-quantity hybrid
bash nvrs_wf.sh compare     # 5. surrogate vs NVRS-CUDA at the 10 trained steps
bash nvrs_wf.sh allsteps    # 6. surrogate vs NVRS-CUDA on every report step
bash nvrs_wf.sh truedata    # 7. observed rates from the true model
bash nvrs_wf.sh hm          # 8. history matching (all GPUs, torchrun DDP)
bash nvrs_wf.sh place       # 9. well placement
```

```bash
bash nvrs_wf.sh list            # which steps are finished, and the result pages
bash nvrs_wf.sh reset hm        # run "hm" again next time (no data deleted)
```

### 4. Run one reservoir deck (the simulator only)

To simulate a single deck with NVRS-CUDA, without the surrogate or anything else:

```bash
bash nvrs_wf.sh nvrs path/to/MYDECK.DATA                 # one GPU
bash nvrs_wf.sh nvrs-mpi path/to/MYDECK.DATA --gpus 4    # 4 GPUs with MPI (the grid is split between them)
```

Leave out the deck to run Norne (`bash nvrs_wf.sh nvrs`). To pick the GPU for a one-GPU run:
`CUDA_VISIBLE_DEVICES=2 bash nvrs_wf.sh nvrs path/to/MYDECK.DATA`.

| | What runs underneath | Output |
|---|---|---|
| `nvrs` | `mpirun -n 1 nvrs_cuda MYDECK.DATA` | `runs/nvrs_1gpu/` |
| `nvrs-mpi ... --gpus N` | `mpirun -n N nvrs_cuda MYDECK.DATA`, one MPI rank per GPU | `runs/nvrs_<N>gpu/` |

The output folder holds the fields, the well rates, the plots NVRS-CUDA draws at the end and `nvrs.log`.
Any OPM/Eclipse-style deck NVRS-CUDA reads works; the recommended solver settings are NVRS-CUDA's
defaults, so a plain deck runs with them. Over several nodes, call the binary with your launcher:
`srun -N 2 --ntasks-per-node=4 --gpus-per-node=4 $NVRS_CUDA_DIR/nvrs_cuda MYDECK.DATA`. For Norne one
GPU is fastest; several GPUs pay off from about a million cells.

#### The fast solver alone

```bash
bash nvrs_wf.sh fast                                                    # Norne
bash nvrs_wf.sh fast A/FIELD.DATA B/FIELD.DATA --run-deck RUN.DATA      # your decks, run together as one batch
```

This runs the sequential implicit solver of the label-free code by itself: no networks and no training. It takes 1.6 s for one Norne
rock on one RTX 6000 Ada and 0.4 s per rock in a batch of ten, without reading the decks (about 4 s for the first forecast of a run); NVRS-CUDA takes 20 to 29 s for one.
The first run compiles GPU code for about a minute more. It is approximate. Over ten Norne rocks the
well rates score R² 0.97 to 0.99 against NVRS-CUDA and the pressure 0.89, about 6 bar. Use NVRS-CUDA where the balances must be met.
`--tolerance 1e-4` shortens steps whose balances do not close, at a higher cost. The output is `rates.csv`, one `states_<number>.npz` per deck and `simulation.html`, in
`runs/fast_solver/`.

### What each command does

| Command | What it does | Needs | Writes | Result page |
|---|---|---|---|---|
| `bash nvrs_wf.sh install` | Installs Python and PyTorch, PhysicsNeMo and the surrogate's packages; builds NVRS-CUDA with HYPRE, AmgX and Ginkgo for this GPU; fetches the Norne data; checks it all | nothing | `.venv/`, `.resopt/` (the NVRS-CUDA build) | none |
| `bash nvrs_wf.sh label` | Draws `NTRAIN` (110) members from the prior (permeability, porosity, fault multipliers) and runs each one in NVRS-CUDA, `NVRS_PER_GPU` (3) at a time on every GPU; packs pressure, saturations and well rates into the training set. The last `NVAL` (10) members are held out | install | `surrogate/data/` | none |
| `bash nvrs_wf.sh train` | Trains the surrogate: pressure and the three saturations (FNO or U-FNO, physics loss and near-well loss always on) and the well head, on every GPU with `torchrun`. Resumes from the last checkpoint; stops cleanly at `NORNE_WALL_H` | label | `surrogate/MODELS/PINO/` (checkpoints) | `train.html` |
| `bash nvrs_wf.sh metrics` | Plots the training and held-out losses per epoch | train | figures beside the models | `train.html` |
| `bash nvrs_wf.sh wells` | Trains the 13 well models that turn states into WOPR, WWPR and WGPR (CCR variants, LSTM, FNO, per-well models, the analytical model) and picks the best one for each quantity on the held-out members: the hybrid used from here on | train | well models beside the surrogate | `ccr.html` |
| `bash nvrs_wf.sh compare` | Runs one member in NVRS-CUDA and in the surrogate and compares them: well rates, R2 and L2 on every report step (247 on Norne), 3-D pressure and saturation maps and movies at the 10 trained steps | wells | `surrogate/RESULTS/COMPARE_RESULTS/` | `compare.html` |
| `bash nvrs_wf.sh allsteps` | Redoes only the every-step part of `compare` (247 on Norne), which `compare` already includes: the surrogate's 10 states are interpolated to every step and the hybrid gives rates at each one; rate plots and accuracy at every step | wells | `surrogate/RESULTS/COMPARE_RESULTS/.../ALL_STEPS_*` | `allsteps.html`, updates `compare.html` |
| `bash nvrs_wf.sh truedata` | Runs the true model in NVRS-CUDA and saves its WOPR, WWPR and WGPR as the observed data, at the trained steps and at every step | install | `surrogate/TRUE_MODEL_NVRS/`, the observed-data files | none |
| `bash nvrs_wf.sh hm` | History matching on the surrogate only: aREKI with 110 rocks (`Ensemble_size`) on every GPU with `torchrun`, matching report steps 1 to `ASSIM_STEPS` (200) and forecasting the rest. The best member and the mean are then run once each in NVRS-CUDA | wells, truedata | `surrogate/RESULTS/HM_RESULTS/` (incl. `HM_MODELS.joblib`) | `hm.html` |
| `bash nvrs_wf.sh place` | Turns the matched model (`PLACE_MODEL`, AUTO by default) into a deck, searches new well locations and rates on the surrogate with three competing forward models (per-well hybrid, analytical, CRM proxy), and checks the best plan once in NVRS-CUDA | hm | `runs/optimise*/` | `place.html` |
| `bash nvrs_wf.sh all` | Every step above, in order, skipping the finished ones; rerun after a time limit or a failure to carry on | install | all of the above | all of the above |
| `bash nvrs_wf.sh list` | Shows which steps are finished and which result pages exist | | | |
| `bash nvrs_wf.sh reset <step>` | Marks a step as not finished so `all` runs it again; deletes nothing | | | |
| `bash nvrs_wf.sh nvrs [DECK]` | NVRS-CUDA alone on one GPU (Norne by default) | install | `runs/nvrs_1gpu/` | none |
| `bash nvrs_wf.sh nvrs-mpi [DECK] [N]` | NVRS-CUDA alone on N GPUs with MPI, one rank per GPU | install | `runs/nvrs_<N>gpu/` | none |
| `bash nvrs_wf.sh fast [DECK ...]` | the fast approximate solver alone on one GPU (Norne by default) | install | `runs/fast_solver/` | none |

Each step is its own script in `nvrs_wf/` (`1_label.sh` ... `9_place.sh`). Before it starts, it prints the
settings, and it shows every command it runs (python, `torchrun` or `mpirun`) as `$ ...`, so you can see
exactly what happens, or copy the command and run it by hand. `bash nvrs_wf/2_train.sh` is the
same as `bash nvrs_wf.sh train`.

| Step | GPUs | Time for Norne on one RTX 6000 Ada |
|---|---|---|
| label | all, 3 NVRS runs per GPU | ~25 min |
| train | all (torchrun) | ~175 s per epoch, up to 300 epochs (14.5 h); about 3 h 30 min on four GB200 |
| train, equations alone | up to 4 (torchrun) | 8.4 h before the faster training update, about half of it now; 73 min on four GB200 |
| metrics, compare, truedata | 1 | minutes |
| wells | all, one well model per GPU | 1-2 h; not needed after a training on the equations alone |
| allsteps | 1 | ~15 min |
| hm | all (torchrun) | ~1.3 h |
| place | 1 | ~1 h |

### One GPU or several

Training and history matching run on one GPU or several, your choice, as in `well_modeling.sh`.
Add `--gpus N` to any command; without it, every GPU on the node is used:

```bash
bash nvrs_wf.sh train --gpus 1                            # single GPU
bash nvrs_wf.sh train --gpus 4                            # 4 GPUs, DDP
bash nvrs_wf.sh hm --gpus 1                               # history matching on one GPU
bash nvrs_wf.sh all --gpus 4                              # the whole workflow on 4 GPUs
CUDA_VISIBLE_DEVICES=2,3 bash nvrs_wf.sh train --gpus 2   # which GPUs: 2 and 3
```

What runs underneath (each step prints it):

| | `--gpus 1` (single GPU) | `--gpus N`, N > 1 (multi-GPU) |
|---|---|---|
| training | `python train.py ... custom.model_Distributed=2` | `torchrun --standalone --nproc_per_node=N train.py ... custom.model_Distributed=1` |
| history matching | `python run_inverse.py ... custom.model_Distributed=2` | `torchrun --standalone --nproc_per_node=N run_inverse.py ... custom.model_Distributed=1` (falls back to one GPU if it fails) |
| labelling | 3 NVRS-CUDA runs at a time on the GPU | 3 at a time on each GPU |
| the other steps | one GPU | one GPU (the first) |

A run of several GPUs saves checkpoints that a single-GPU run can resume, and the other way round.

To run one deck in the simulator on one GPU or several, see step 4 above.

### See the results

Each step ends by writing its results page and printing where it is:

```
  RESULT PAGE : .../nvrs_cuda_resopt/runs/norne_wf/reports/compare.html
```

| Page (`runs/norne_wf/reports/`) | Written by | What is in it |
|---|---|---|
| `train.html` | train, metrics | losses per epoch, training curves |
| `ccr.html` | wells | the 13 well models compared, the hybrid chosen per quantity |
| `compare.html` | compare, allsteps | surrogate vs NVRS-CUDA: 3-D maps and movies (10 steps), WOPR/WWPR/WGPR and R2 on every step |
| `allsteps.html` | allsteps | accuracy over every report step |
| `hm.html` | hm | prior and posterior ensembles, P10/P50/P90, matched maps, the champions checked in NVRS-CUDA |
| `place.html` | place | the placement study and the NVRS-CUDA check of the best plan |

Each page is one self-contained HTML file with the figures and movies inside it. Ways to open it:

- **Copy it to your laptop** and double-click it:
  ```bash
  scp <user>@<cluster>:<path>/nvrs_cuda_resopt/runs/norne_wf/reports/*.html .
  ```
- **Serve the folder** from the cluster and open it through an SSH tunnel:
  ```bash
  python -m http.server 8000 --directory runs/norne_wf/reports      # on the cluster
  ssh -L 8000:<compute-node>:8000 <user>@<cluster>                  # on your laptop
  ```
  then browse to http://localhost:8000.
- **The browser app** shows the same pages: `./startup.sh --gui`, then http://127.0.0.1:8770
  (also through an SSH tunnel on a remote machine).

Logs are in `runs/norne_wf/logs/<step>.log`.

### Settings (environment variables, all optional)

| Variable | Default | What it does |
|---|---|---|
| `TRAIN_MODE` | `training_mode` in `DECK_CONFIG.yaml` (`data_physics`) | what the surrogate learns from: `physics`, `data` or `data_physics`; give it on every command of a run |
| `NORNE_WALL_H` | off | stop training cleanly before this many hours; rerun to resume |
| `NVRS_RUNS_DIR` | `auto` | where the simulations of `label` write (Norne: about 88 GB, deleted afterwards): the node's own `/tmp` when it has room, else the project folder; `project` or a folder to choose |
| `NVRS_WORK` | off | a folder on another disk for the simulations, training data, held-out runs and trained networks (about 20 GB kept), when the project folder has a small quota. Under `/tmp` they are lost when the session ends |
| `NORNE_WELL_GPUS` | every GPU | `wells`: the GPUs over which the four CCR variants are spread, one per GPU (for example `0,1`); the other well models use the first |
| `NVRS_SPACE_CHECK` | 1 | `label`, `train` and `wells` stop at the start, with the fix, if their files would not fit; 0 skips the check |
| `--gpus N` (or `NGPU`), `CUDA_VISIBLE_DEVICES` | every GPU | how many and which GPUs |
| `NTRAIN`, `NVAL` | 110, 10 | members simulated for training; how many of them are held out |
| `NORNE_MAX_STEPS` | 300 | maximum training epochs |
| `NORNE_TRAIN_SEED` | 1 | starting weights and batch order of the training |
| `NORNE_CPU_JOBS` | 80 % of the cores | CPU workers for plots, data extraction and the well models |
| `STATE_MODEL` | from `DECK_CONFIG.yaml` (`state_model`, UFNO) | FNO or UFNO for pressure and saturations, when training; inference always uses what was trained |
| `ASSIM_STEPS` | 200 | history matching assimilates report steps 1 to this one |
| `HM_METHODS` | `aREKI` (`entrants` in `DECK_CONFIG.yaml`) | the methods of the history match, for example `"aREKI,ESMDA"`. aREKI chooses its own number of updates, ES-MDA always makes `iteration_count` (10); the winner is chosen on NVRS-CUDA runs |
| `PLACE_MODEL` | AUTO | matched model used for placement: AUTO, P10, P50, P90, BEST, MEAN |
| `NVRS_PER_GPU` | 3 | simulator runs at a time per GPU while labelling |
| `NVRS_GPU`, `PLACE_GPU` | the first GPU in use | the GPU for the NVRS-CUDA checks (true data, history-matching champions) and for placement |
| `NVRS_SCRATCH` | none | a fast local folder for simulator output while labelling (written straight into each run folder by default) |

Example: `NORNE_WALL_H=3.6 bash nvrs_wf.sh all --gpus 4`

To train from scratch rather than resume, move `surrogate/MODELS/PINO` aside, then
`bash nvrs_wf.sh reset train` and `bash nvrs_wf.sh train`.

### Another reservoir model

The steps are not tied to Norne. The model comes from `surrogate/src/conf/DECK_CONFIG.yaml`: the
deck (`DECK:`), the grid (`nx`, `ny`, `nz`), the prior (`type_geo`) and the well lists. Point these at
your field, set `NTRAIN`/`NVAL` (and `ASSIM_STEPS` for your history), then run the same commands. The
banner of every step prints the case it is running.

### GB200 (aarch64, sm_100)

The image must be built for aarch64: the one from `simulator/Dockerfile` and NVIDIA's PyTorch
container (`nvcr.io/nvidia/pytorch`) both are. `bash nvrs_wf.sh install` builds NVRS-CUDA for sm_100
by itself (set `CUDA_ARCH=100` if the build node has no GPU). Keep the folder on persistent storage so
the install happens once. To check that PyTorch sees the GB200:

```bash
python -c "import torch; print(torch.cuda.get_device_capability())"    # (10, 0) on GB200
```

### Bare metal (machines without the Docker rule)

On Linux or WSL 2 (Ubuntu 22.04/24.04), x86_64 or aarch64, you need:
- an NVIDIA driver and the CUDA toolkit (`nvcc` on PATH);
- Open MPI (`apt install libopenmpi-dev openmpi-bin`);
- `cmake`, `git`, Python 3.10+ with `venv`;
- the Boost and BLAS/LAPACK development packages (the full list is in `simulator/Dockerfile`).

Then do steps 0 to 3 without the container. On WSL with the folder on a Windows drive the build goes to
`~/.resopt` on the Linux filesystem, because building on `/mnt/<drive>` is very slow.

---

## Optional: the YAML deck and the browser app

Everything above runs from `nvrs_wf.sh`; nothing in this section is needed for it. It uses the same
install (`bash nvrs_wf.sh install`).

**The YAML deck.** Switch tasks on or off under `run:` in `config/resopt.yaml` (the next section lists
every setting), then:

```bash
source .venv/bin/activate
python -m resopt.pipeline deck                          # the tasks switched on in config/resopt.yaml
python -m resopt.pipeline deck --config my_study.yaml   # another deck
```

Results go to `runs/`, and `runs/report.html` collects the tables and figures.

**The browser app.**

```bash
./startup.sh --gui
```

Open **http://127.0.0.1:8770**. If the GPU machine is remote, first run
`ssh -L 8770:127.0.0.1:8770 user@gpu-machine` on your laptop, then open the same address.

| Tab | What it is for |
|---|---|
| Dashboard | GPUs, what is built, every stage as a **Run** button, **Run deck** |
| Deck Studio | edit NVRS decks with keyword completion, hover help and linting |
| Solver | one NVRS run: backend, MIXED, EMULATE, Tensor Core, ML timestep and prior, GPU |
| Workflow | **the whole `config/resopt.yaml` as controls**; Save, then **Run deck** |
| Norne surrogate | the surrogate's own deck (`surrogate/src/conf/DECK_CONFIG.yaml`) as controls |
| Jobs | live logs of everything started, with Stop |
| Results | every figure, movie and report the stages wrote |

### Where things go

Everything `bash nvrs_wf.sh install` builds or downloads goes under **`RESOPT_HOME`**. By default that is
`nvrs_cuda_resopt/.resopt` (gitignored), or `~/.resopt` for a checkout on a Windows drive.

```
$RESOPT_HOME/nvrs/          build tree of simulator/ (binaries, AmgX, HYPRE, Ginkgo, OPM Flow)
$RESOPT_HOME/data/NORNE/    Equinor's Norne model
$RESOPT_HOME/decks/         decks/ with FIELDDECK made absolute, ready for nvrs_cuda
```

To run one deck in the simulator: `bash nvrs_wf.sh nvrs my/DECK.DATA` (see "One GPU or several").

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

### The deck runner's stages (`python -m resopt.pipeline`)

For the YAML deck route, each task is also a stage you can run directly (the command-line
workflow above is `nvrs_wf.sh`). These take `--case`, `--deck`, `--backends`,
`--gpu`, `--ranks`, `--limit`, `--force` and `--config`:

| Stage | What it does |
|---|---|
| `check` | GPUs, WSL, binaries, Python packages |
| `build` | the NVRS-CUDA build and the data (as in `bash nvrs_wf.sh install`) |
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
  - it covers pressure, saturations and Rs;
  - it makes no prediction for the first substep after a report date, because new well controls cause that change;
  - after a prediction that turned out worse than none, it waits 3 accepted substeps before trying again.

  `ONLINEPRIOR 0` turns it off, and `ONLINEDT 0` turns off the learned step length.
* **What they are worth on Norne** (one RTX 6000 Ada, three interleaved rounds per setting). Letting
  the linear tolerance follow Newton (`LINFORCINGMAX 1e-2`) takes the run from 31.5 s to
  23.1 s. The learned Newton start makes it about 16 % slower and the learned step length does not
  shorten it: Newton already needs only 1.3 iterations per substep. For a deck that behaves like
  Norne, set `ONLINEPRIOR 0`, `ONLINEDT 0` and `LINFORCINGMAX 1e-2`; give the last one explicitly,
  because the simulator otherwise sets it only together with the learned start. FP32 multigrid, the FP32-pair operator and the Tensor
  Core Jacobian leave the time unchanged at this size (44,431 active cells).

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

The PhysicsNeMo Norne example, inside resopt. From the command line these scripts are run by
`nvrs_wf.sh` (`label`, `train`, `metrics`, `wells`, `compare`, `hm`); `surrogate/src/well_modeling.sh`
runs the same six in one go:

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
`numerical_solver: flow` uses OPM Flow, built from source by `bash nvrs_wf.sh install`.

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
  stopping at &Sigma;1/&alpha; = 1), ES-MDA, EnRML and IES2;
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
CMP_FWD=states_lstm CMP_N=500 CMP_PARAMS=direct python scripts/study/hm_compare.py aREKI ESMDA EnRML IES2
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

Everything is in [The workflow from the command line](#the-workflow-from-the-command-line-cluster-docker-or-bare-metal):
Docker, aarch64 and sm_100, `torchrun` over the node's GPUs for training and history matching, `mpirun`
for the simulator, and `NORNE_WALL_H` for sessions with a time limit. In short:

```bash
bash nvrs_wf.sh install                 # once
NORNE_WALL_H=3.6 TRAIN_MODE=data_physics bash nvrs_wf.sh all    # every session, until it says all stages are done
NORNE_WALL_H=3.6 TRAIN_MODE=physics bash nvrs_wf.sh all         # the same without labels
```

## Tests

```bash
python -m pytest -q tests              # resopt (CPU)
cd surrogate/src && python -m pytest -q tests   # the surrogate's config and utility tests
```

## Licence

Apache-2.0; every source file carries the SPDX header.
