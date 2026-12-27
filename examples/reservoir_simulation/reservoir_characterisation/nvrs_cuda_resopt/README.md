# NVRS_CUDA_RESOPT: Reservoir Simulation, Surrogates, History Matching and Optimisation on GPUs

**Author:** Clement Etienam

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

*The app opens on a front panel of modules. The tour then opens **Simulate**, whose run viewer browses to a folder and opens its run by itself, plays pressure and then water saturation over all 248 report steps in 3-D (WebGL, up to 60 steps a second), rotates the model and places a new well by clicking a cell, beside the well curves from the summary files. Each module opens as its own page; each opens as its own page (a **Click to open** button on every module), and **All steps** (or the browser's Back) returns to the list. The Norne steps in order: simulate, label, train, well models, compare with NVRS-CUDA, the
out-of-time test, history matching (aREKI, with the forward, the samplers and the adjoint as options), Bayesian
HM, adjoint HM, well placement and the control adjoint. Start it with `bash startup.sh` and open
`http://localhost:8770`; `#hm`, `#bayes` and the other step names in the address open that page directly.*

---

## Norne at a glance: the mathematics and the numbers

**State and data.** Norne is a three-phase black-oil model on a $`46\times112\times22`$ corner-point grid,
22 producers, 247 report steps over 3,313 days. The unknown rock is
$`m = \bigl(k/k_{\max},\ \phi,\ \mu_{\text{fault}}\bigr) \in \mathbb{R}^{n_m}`$, $`n_m = 226{,}741`$
(permeability as a fraction of its maximum, porosity, 53 fault multipliers). The data are the producers'
oil, water and gas rates over the first 200 report steps,
$`d = (\text{WOPR},\text{WWPR},\text{WGPR})_{1:200} \in \mathbb{R}^{4139}`$ after zero rates are removed,
from one NVRS-CUDA run of the true model.

**Surrogate.** Four U-FNO networks in NVIDIA PhysicsNeMo, one each for $`p`$, $`S_w`$, $`S_o`$, $`S_g`$, advance
the state between 10 anchor steps,
$`u_{n+1} = \mathcal{F}_\theta\bigl(u_n,\ m,\ q_n,\ \gamma(\Delta t_n),\ \gamma(t_n)\bigr)`$, with Fourier
encodings $`\gamma`$ of the step length and the time. Training (110 members, 10 held out; 300 epochs) always carries the
black-oil residual,

```math
\mathcal{L}(\theta) = \sum_n \bigl\| u_{n+1}-\hat u_{n+1}\bigr\|^2
+ \lambda \sum_n \bigl\| R\bigl(\hat u_{n+1};\hat u_n\bigr)\bigr\|^2 ,
\qquad R = \frac{\partial (\phi\, b_\alpha S_\alpha)}{\partial t} - \nabla\cdot\bigl(b_\alpha\lambda_\alpha \mathbf{K}\nabla\Phi_\alpha\bigr) - q_\alpha ,
```

and the model kept is the one with the lowest validation loss (2.76, epoch 252). Oil can come from its own
network or from the closure $`S_o = 1 - S_w - S_g`$, which is what NVRS-CUDA itself uses.

| member 46, ten anchor steps | $`p`$ | $`S_w`$ | $`S_o`$ | $`S_g`$ |
|---|---:|---:|---:|---:|
| mean $`R^2`$ against NVRS-CUDA | 0.966 | 0.996 | 0.994 | 0.996 |

| Pressure and saturations: NVRS-CUDA, surrogate, difference (member 46) | $`R^2`$ and relative $`L^2`$ error over time |
|:--:|:--:|
| ![fields](surrogate/docs_figs/dec2026/forward_fields.gif) | ![R2 L2](surrogate/docs_figs/dec2026/forward_r2l2.png) |

| Oil rate of every producer, NVRS-CUDA against the surrogate with the hybrid well model (member 46) |
|:--:|
| ![WOPR](surrogate/docs_figs/dec2026/forward_wopr.png) |

**Well models and the out-of-time test.** Rates come from a learned well head $`g_\psi(u, m, q)`$; thirteen
candidates (1-D FNO, LSTM, CCR mixtures of XGBoost and sparse GPs, an analytical Peaceman port and its
learned correction) are scored per rate, and the per-rate winner forms the hybrid. Inside the history most
candidates tie; past day 3,312 they separate, and the closure decides more than the model:

| hybrid, pooled $`R^2`$ (10 held-out members) | WOPR | WWPR | WGPR |
|---|---:|---:|---:|
| inside the history, oil head | 0.97 | 0.78 | 0.96 |
| past day 3,312, oil head | 0.48 | 0.91 | 0.86 |
| past day 3,312, $`S_o = 1-S_w-S_g`$ | 0.71 | 0.89 | 0.84 |

| Candidates ranked by $`R^2`$ past day 3,312 (member 100) | Oil rate past the history (dashed line: day 3,312) |
|:--:|:--:|
| ![ranking](surrogate/docs_figs/dec2026/oot_ranking.png) | ![OOT WOPR](surrogate/docs_figs/dec2026/oot_wopr.png) |

**History matching.** With $`G`$ the surrogate and well head, $`C_d`$ the data noise and $`\Phi(m)=\tfrac12\|C_d^{-1/2}(G(m)-d)\|^2`$,
aREKI (adaptive regularised ensemble Kalman inversion, Iglesias and Yang) updates 200 members,

```math
m_j^{(i+1)} = m_j^{(i)} + C_{mG}\bigl(C_{GG} + \alpha_i C_d\bigr)^{-1}\bigl(d + \sqrt{\alpha_i}\,\varepsilon_j - G(m_j^{(i)})\bigr) \circ \rho,
\qquad \textstyle\sum_i \alpha_i^{-1} = 1,
```

with Gaspari-Cohn localisation $`\rho`$ around the wells and $`k \ge 1`$ mD so no completion closes. The forward
runs only on the surrogate; NVRS-CUDA checks the best member and the ensemble mean once each. Data RMSE
$`\|G(m)-d\|/n_d`$:

| | prior, mean over members | aREKI best, surrogate | aREKI best, NVRS-CUDA | aREKI mean, NVRS-CUDA |
|---|---:|---:|---:|---:|
| well models chosen inside the history | 0.795 | 0.061 | 0.074 | **0.048** |
| well models chosen out of time (AI) | 1.631 | 0.107 | 0.366 | 0.084 |

The Inside ensemble mean is the model that goes on. The AI best member fits the surrogate well but not the
simulator, the usual sign of a surrogate being exploited.

| Oil rate, prior ensemble (true data in red) | Oil rate, aREKI posterior ensemble |
|:--:|:--:|
| ![prior](surrogate/docs_figs/dec2026/hm_wopr_prior.png) | ![posterior](surrogate/docs_figs/dec2026/hm_wopr_posterior.png) |

| Data RMSE per member and over the iterations (surrogate) | Permeability (mD): true, champion, posterior mean, prior mean |
|:--:|:--:|
| ![cost](surrogate/docs_figs/dec2026/hm_cost.png) | ![perm](surrogate/docs_figs/dec2026/hm_perm.png) |

**Refinement in the simulator (optional).** Levenberg-Marquardt in NVRS-CUDA on a 125-run finite-difference
Jacobian of low-frequency 3-D DCT and fault coefficients, from the aREKI mean,
$`\delta z = -(J^\top C_d^{-1} J + \mu I)^{-1} J^\top C_d^{-1} r`$, lowers the weighted misfit
$`\Psi`$ from 42,149 to 14,682 (65 %) but the pooled history $`R^2`$ from 0.841 to 0.827, so the selector
(mean of $`1-R^2`$ over the three rates) keeps the aREKI mean. In the GUI this step is a checkbox; off,
the aREKI mean goes straight to placement.

**Bayesian samplers (optional).** In the prior-ensemble subspace $`m = \bar m + \xi B`$, $`\xi \sim N(0,I)`$,
the posterior is $`\pi(\xi) \propto N(\xi;0,I)\,e^{-\Phi(\xi)}`$. `resopt/hm/sampling.py` samples it from the
prior with tempered SMC and pCN moves (Kantas, Beskos and Jasra; Beskos, Jasra, Law et al.),
$`\pi_t \propto N(0,I)\,e^{-t\Phi}`$, $`t: 0 \to 1`$ with each step set by $`\text{ESS} = N/2`$, and with pCN-MCMC,
$`\xi' = \sqrt{1-\beta^2}\,\xi + \beta\eta`$ accepted with $`\min\bigl(1, e^{\Phi(\xi)-\Phi(\xi')}\bigr)`$, or
random-walk MCMC. About 25 surrogate forwards each; run them with `runs/norne_wf/bayes_hm.sh` or the
History matching tab.

**Model error, and which method wins (December 2026).** The surrogate is not the simulator, and a history
match that ignores this fits the surrogate's errors: plain SMC reached a surrogate data RMSE of 0.08 whose best
member scored 1.06 in NVRS-CUDA. Following the approximation-error approach (Kaipio and Somersalo), the
residuals $`r_i = d^{\text{NVRS}}_i - d^{\text{sur}}_i`$ of the 10 held-out members give a model-error
covariance

```math
C_m = \lambda\,\mathrm{diag}\bigl(\widehat{\mathrm{Var}}(r)\bigr) + (1-\lambda)\,\tfrac{1}{n-1}\textstyle\sum_i (r_i-\bar r)(r_i-\bar r)^\top ,\qquad \lambda = 0.5,
```

and the match uses $`C = C_d + s\,C_m`$ in place of $`C_d`$, at no extra simulator cost. The mean $`\bar r`$ is
measured but not subtracted from the data: with the bias, the posterior was pulled off (NVRS-CUDA RMSE 0.74).
In aREKI $`C`$ is no longer diagonal, so the gain uses the symmetric $`C^{-1/2}`$ from an eigendecomposition and
the data perturbations are drawn from $`N(0, C)`$.

Every run below starts from the same prior on the Inside surrogate, and each is judged on its champion (best
member or ensemble mean, whichever is lower in NVRS-CUDA, the mean every time here). In this twin experiment the
true rock is known, so each measure is scaled from 0 (worst run) to 1 (best run), the four rock measures are
averaged, and the total is the mean of the data and rock scores. On a real field only the NVRS-CUDA RMSE exists.

| Method (mean model) | NVRS-CUDA data RMSE | PERM $`R^2`$ | PERM SSIM | PORO $`R^2`$ | PORO SSIM | Total score |
|---|---:|---:|---:|---:|---:|---:|
| **aREKI, $`C_d + 0.05\,C_m`$** | 0.136 | **0.703** | **0.778** | **0.760** | **0.903** | **0.94** |
| aREKI, $`C_d + C_m`$ | 0.161 | 0.654 | 0.740 | 0.674 | 0.881 | 0.88 |
| SMC, $`C_d + C_m`$, 12 temperatures | 0.060 | 0.273 | 0.575 | −0.015 | 0.706 | 0.74 |
| SMC, $`C_d + C_m`$, 25 temperatures (to $`t = 1`$) | 0.121 | 0.131 | 0.506 | −0.400 | 0.667 | 0.61 |
| aREKI, $`C_d`$ only | **0.048** | −0.215 | 0.519 | −1.357 | 0.610 | 0.55 |
| SMC, $`C_d`$ only | 0.317 | −0.550 | 0.467 | −0.533 | 0.649 | 0.37 |
| SMC, $`C_d + C_m`$ with the bias | 0.736 | −0.517 | 0.524 | −0.335 | 0.694 | 0.12 |

Without $`C_m`$, aREKI fits the rates best of all and recovers the worst rock; with it, porosity $`R^2`$ goes
from −1.36 to 0.76. Taking SMC all the way to $`t = 1`$ made it worse, because the pCN step had shrunk to
$`\beta \approx 0.04`$ and the late temperatures only resampled the same particles. The best members of both
aREKI runs with $`C_m`$ were far off in NVRS-CUDA (0.79 and 4.15) while their means were good, which is why the
champion is chosen in the simulator. The defaults are now model error on, no bias, aREKI at
$`0.05\,C_m`$ (`areki_model_error_scale`), SMC at full $`C_m`$ with 12 temperatures. A 25-temperature SMC with
five larger pCN moves per temperature kept its particles diverse but reached only $`t = 0.81`$ in 100 minutes, with a
mean of 0.160 in NVRS-CUDA and rock no better (PERM $`R^2`$ 0.24, PORO $`R^2`$ −0.11), so 12 temperatures stays the
default. Well placement on the winner's mean model is below.

**The winner, aREKI with $`C_d + 0.05\,C_m`$.** Its posterior ensemble (blue) against the true data (red dots); the dashed
line ends the assimilated history, and the rates after it are predicted, not fitted.

| Oil rate, posterior ensemble | Water rate, posterior ensemble | Gas rate, posterior ensemble |
|:--:|:--:|:--:|
| ![WOPR](surrogate/docs_figs/dec2026/hm_cms_wopr_posterior.png) | ![WWPR](surrogate/docs_figs/dec2026/hm_cms_wwpr_posterior.png) | ![WGPR](surrogate/docs_figs/dec2026/hm_cms_wgpr_posterior.png) |
| ![WOPR P10 P50 P90](surrogate/docs_figs/dec2026/hm_cms_wopr_p10_p50_p90.png) | ![WWPR P10 P50 P90](surrogate/docs_figs/dec2026/hm_cms_wwpr_p10_p50_p90.png) | ![WGPR P10 P50 P90](surrogate/docs_figs/dec2026/hm_cms_wgpr_p10_p50_p90.png) |

How close the matched rock is to the truth, over the whole 3-D grid ($`R^2`$ of 1 and SSIM of 1 would be a perfect copy):

| Model | PERM $`R^2`$ | PERM SSIM | PORO $`R^2`$ | PORO SSIM |
|---|---:|---:|---:|---:|
| **Posterior mean** (goes to placement) | **0.703** | **0.778** | **0.760** | **0.903** |
| Best member | 0.287 | 0.553 | 0.099 | 0.783 |
| Posterior mean, aREKI without $`C_m`$ | −0.215 | 0.519 | −1.357 | 0.610 |

The posterior mean explains 70 % of the variance of the true permeability and 76 % of the true porosity, and its
porosity is structurally very close (SSIM 0.90): the main channels and their connections sit where they are in the
truth. Without $`C_m`$ the same method gives a porosity worse than a constant guess ($`R^2 < 0`$). The best member fits
the surrogate better but the truth worse, another face of the surrogate overfit.

| Permeability (mD): true, best member, posterior mean, prior mean | Porosity: true, best member, posterior mean, prior mean |
|:--:|:--:|
| ![perm](surrogate/docs_figs/dec2026/hm_cms_perm.png) | ![poro](surrogate/docs_figs/dec2026/hm_cms_poro.png) |

**Layer by layer** (`runs/norne_wf/rock_layers.py`: 2-D SSIM and $`R^2`$ of each layer's active cells against the
truth):

| Ensemble mean | PERM SSIM per layer (min / median / max) | PERM $`R^2`$, median layer | PORO SSIM per layer (min / median / max) | PORO $`R^2`$, median layer |
|---|---:|---:|---:|---:|
| **aREKI, $`C_d + 0.05\,C_m`$** | **0.59 / 0.77 / 0.93** | **0.47** | **0.80 / 0.85 / 0.88** | **0.68** |
| aREKI, $`C_d`$ only | 0.22 / 0.45 / 0.80 | −1.04 | 0.24 / 0.39 / 0.45 | −2.29 |

With $`C_m`$ every one of the 21 active layers is closer to the truth, in both fields: porosity sits between 0.80 and
0.88 SSIM in all of them, where without $`C_m`$ no layer passes 0.45 (layer 4 has no active cells).

![rock layer by layer](surrogate/docs_figs/dec2026/hm_cms_rock_layers.png)

The three mean models beside the prior mean and the truth. With $`C_m`$ the high-permeability bodies and the
high-porosity band of the true field come back; without it the mean grows stripes the truth does not have, and the
SMC mean stays close to the smooth prior.

![permeability means](surrogate/docs_figs/dec2026/hm_mean_fields_perm.png)

![porosity means](surrogate/docs_figs/dec2026/hm_mean_fields_poro.png)

The same permeability as ln k, layer by layer, in the five layers where the true field has most of its high values
(each map tilted back 45 degrees, one colour scale): the truth on top, then the three matched means. The $`C_m`$ mean puts the high-permeability bodies where the truth has them, with lower
peaks as an ensemble mean should.

![permeability by layer](surrogate/docs_figs/dec2026/hm_layers_tilt_perm.png)

The rates of the three mean models, each run in NVRS-CUDA, against the true data: field total and the three largest
producers. Pooled $`R^2`$ over all 22 producers and 247 steps:

| mean model | WOPR | WWPR | WGPR |
|---|---|---|---|
| **aREKI + 0.05 $`C_m`$** | **0.958** | 0.813 | **0.963** |
| aREKI, no $`C_m`$ | 0.934 | 0.804 | 0.952 |
| SMC + $`C_m`$ | 0.952 | **0.840** | 0.960 |

![rates of the three means](surrogate/docs_figs/dec2026/hm_mean_rates.png)

**Well placement.** Four producers and two injectors are placed and their rates set on the matched model,
GA on the locations then SLSQP on the rates, every plan run in NVRS-CUDA, the objective the field's NPV
gain over the history wells alone,

```math
\Delta\text{NPV} = \sum_n \frac{\Delta t_n}{(1+r)^{t_n/365}}\Bigl(p_o \Delta Q_o - c_w \Delta Q_w - c_{wi} \Delta Q_{wi}\Bigr) - C_{\text{capex}} .
```

<!-- (2026-12-17) on the mean without C_m:
89 runs (45 min, 82 s each) found no plan that pays: the best loses 295 M\$, because the new wells' oil
(their own NPV 454 M\$ before 170 M\$ of capex) is mostly oil the field would have produced anyway.
-->
On the mean of aREKI with $`C_D + 0.05\,C_m`$, 104 runs (36.5 min, 53 s each on two GPUs) found a plan that **adds
156.2 M\$** to the field (17,444.0 to 17,600.2 M\$), within the water limits (peak 9,491 of 9,500 sm³/day produced).
On the mean without $`C_m`$ the same search found no plan that pays: the best lost 295.4 M\$, because on that rock the
new wells mostly took oil the field would have produced anyway. Same economics, bounds and search; only the rock
differs, so the development decision depends on the history match.

| well | type | i | j | layers | control |
|---|---|---|---|---|---|
| P1 | producer | 29 | 30 | 1 | oil 1,479 sm³/day, BHP 150 bar |
| P2 | producer | 39 | 102 | 14-15 | oil 2,165 sm³/day |
| P3 | producer | 30 | 94 | 1-16 | oil 787 sm³/day |
| P4 | producer | 29 | 11 | 5-16 | oil 5,314 sm³/day |
| I1 | injector | 40 | 65 | 7-8 | 1,633 sm³/day |
| I2 | injector | 6 | 14 | 14-15 | 8,000 sm³/day |

![placement on the C_m mean](surrogate/docs_figs/dec2026/place_cms.png)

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

```bash
bash nvrs_wf.sh all
```

On a cluster with a time limit per session (for example 4 hours):

```bash
NORNE_WALL_H=3.6 bash nvrs_wf.sh all
```

Training saves a checkpoint and stops before 3.6 hours. Run the same command in the next session:
finished steps are skipped and training resumes from its checkpoint.

### 3. Or run the steps one at a time, in this order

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

### What each command does

| Command | What it does | Needs | Writes | Result page |
|---|---|---|---|---|
| `bash nvrs_wf.sh install` | Installs Python and PyTorch, PhysicsNeMo and the surrogate's packages; builds NVRS-CUDA with HYPRE, AmgX and Ginkgo for this GPU; fetches the Norne data; checks it all | nothing | `.venv/`, `.resopt/` (the NVRS-CUDA build) | none |
| `bash nvrs_wf.sh label` | Draws `NTRAIN` (110) members from the prior (permeability, porosity, fault multipliers) and runs each one in NVRS-CUDA, `NVRS_PER_GPU` (3) at a time on every GPU; packs pressure, saturations and well rates into the training set. The last `NVAL` (10) members are held out | install | `surrogate/data/` | none |
| `bash nvrs_wf.sh train` | Trains the surrogate: pressure and the three saturations (FNO or U-FNO, physics loss and near-well loss always on) and the well head, on every GPU with `torchrun`. Resumes from the last checkpoint; stops cleanly at `NORNE_WALL_H` | label | `surrogate/MODELS/PINO/` (checkpoints) | `train.html` |
| `bash nvrs_wf.sh metrics` | Plots the training and held-out losses per epoch | train | figures beside the models | `train.html` |
| `bash nvrs_wf.sh wells` | Trains the 13 well models that turn states into WOPR, WWPR and WGPR (CCR variants, LSTM, FNO, per-well models, the analytical model) and picks the best one for each quantity on the held-out members: the hybrid used from here on | train | well models beside the surrogate | `ccr.html` |
| `bash nvrs_wf.sh compare` | Runs one member in NVRS-CUDA and in the surrogate and compares them at the 10 trained steps: 3-D pressure and saturation maps, movies, R2 and L2 | wells | `surrogate/RESULTS/COMPARE_RESULTS/` | `compare.html` |
| `bash nvrs_wf.sh allsteps` | The same comparison on every report step (247 on Norne): the surrogate's 10 states are interpolated to every step and the hybrid gives rates at each one; rate plots and accuracy at every step | wells | `surrogate/RESULTS/COMPARE_RESULTS/.../ALL_STEPS_*` | `allsteps.html`, updates `compare.html` |
| `bash nvrs_wf.sh truedata` | Runs the true model in NVRS-CUDA and saves its WOPR, WWPR and WGPR as the observed data, at the trained steps and at every step | install | `surrogate/TRUE_MODEL_NVRS/`, the observed-data files | none |
| `bash nvrs_wf.sh hm` | History matching on the surrogate only: aREKI with 200 members on every GPU with `torchrun`, matching report steps 1 to `ASSIM_STEPS` (200) and forecasting the rest. Two champions (best member and mean, each with and without an L-BFGS polish) are then checked in NVRS-CUDA | wells, truedata | `surrogate/RESULTS/HM_RESULTS/` (incl. `HM_MODELS.joblib`) | `hm.html` |
| `bash nvrs_wf.sh place` | Turns the matched model (`PLACE_MODEL`, AUTO by default) into a deck, searches new well locations and rates on the surrogate with three competing forward models (per-well hybrid, analytical, CRM proxy), and checks the best plan once in NVRS-CUDA | hm | `runs/optimise*/` | `place.html` |
| `bash nvrs_wf.sh all` | Every step above, in order, skipping the finished ones; rerun after a time limit or a failure to carry on | install | all of the above | all of the above |
| `bash nvrs_wf.sh list` | Shows which steps are finished and which result pages exist | | | |
| `bash nvrs_wf.sh reset <step>` | Marks a step as not finished so `all` runs it again; deletes nothing | | | |
| `bash nvrs_wf.sh nvrs [DECK]` | NVRS-CUDA alone on one GPU (Norne by default) | install | `runs/nvrs_1gpu/` | none |
| `bash nvrs_wf.sh nvrs-mpi [DECK] [N]` | NVRS-CUDA alone on N GPUs with MPI, one rank per GPU | install | `runs/nvrs_<N>gpu/` | none |

Each step is its own script in `nvrs_wf/` (`1_label.sh` ... `9_place.sh`). Before it starts, it prints the
settings, and it shows every command it runs (python, `torchrun` or `mpirun`) as `$ ...`, so you can see
exactly what happens, or copy the command and run it by hand. `bash nvrs_wf/2_train.sh` is the
same as `bash nvrs_wf.sh train`.

| Step | GPUs | Time for Norne on one RTX 6000 Ada |
|---|---|---|
| label | all, 3 NVRS runs per GPU | ~25 min |
| train | all (torchrun) | ~175 s per epoch, up to 300 epochs |
| metrics, compare, truedata | 1 | minutes |
| wells | 1 | 1-2 h |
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
| `NORNE_WALL_H` | off | stop training cleanly before this many hours; rerun to resume |
| `--gpus N` (or `NGPU`), `CUDA_VISIBLE_DEVICES` | every GPU | how many and which GPUs |
| `NTRAIN`, `NVAL` | 110, 10 | members simulated for training; how many of them are held out |
| `NORNE_MAX_STEPS` | 300 | maximum training epochs |
| `STATE_MODEL` | from `DECK_CONFIG.yaml` (`state_model`, UFNO) | FNO or UFNO for pressure and saturations, when training; inference always uses what was trained |
| `ASSIM_STEPS` | 200 | history matching assimilates report steps 1 to this one |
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
  - it covers pressure, saturations and Rs, and responds to well-control changes;
  - a prediction is accepted only when it lowers the starting residual;
  - after a rejection it waits 3 substeps before trying again.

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

Everything is in [The workflow from the command line](#the-workflow-from-the-command-line-cluster-docker-or-bare-metal):
Docker, aarch64 and sm_100, `torchrun` over the node's GPUs for training and history matching, `mpirun`
for the simulator, and `NORNE_WALL_H` for sessions with a time limit. In short:

```bash
bash nvrs_wf.sh install                 # once
NORNE_WALL_H=3.6 bash nvrs_wf.sh all    # every session, until it says all stages are done
```

## Tests

```bash
python -m pytest -q tests              # resopt (CPU)
cd surrogate/src && python -m pytest -q tests   # the surrogate's config and utility tests
```

## Licence

Apache-2.0; every source file carries the SPDX header.
