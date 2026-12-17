# NVRS_CUDA_RESOPT: using the app and the YAML files

This guide is for someone opening NVRS_CUDA_RESOPT for the first time. It explains what the app does, where to start, what every tab is for, and what every section of the YAML files means. You can read it inside the app (the **Guide** tab) or as `docs/GUI_AND_YAML_GUIDE.md`.

## 1. What the tool does

NVRS_CUDA_RESOPT takes a reservoir model, written as an ECLIPSE-style deck, through four jobs:

1. **Simulate** it on the GPU with NVRS-CUDA (black oil, AmgX, HYPRE or Ginkgo multigrid, mixed precision).
2. **Build fast models** of it: an ensemble of prior rock models run through NVRS, a learned time step and Newton start that speed NVRS up, and surrogates that replace NVRS inside loops.
3. **History match** it: change the uncertain rock (permeability, porosity, fault multipliers) until the simulated well rates match the observed ones.
4. **Optimise** it: choose where to drill new wells and at what rates, to maximise net present value (NPV).

All of this works on any deck you give it, not only Norne. Two cases ship with the code: `NORNE` (the real Norne field, 46 x 112 x 22 cells, 36 wells) and `SMALL3P` (a small synthetic channel field, 50 x 50 x 10 cells, five wells) for quick tests. The grid, active cells, porosity, permeability and fault list are read from the deck you choose.

The surrogate workflow (labelled data, a PINO surrogate, learned well models, history matching and well placement) is set up for Norne. Each of its steps has its own numbered tab, described in sections 3 and 4.

## 2. Starting the app

On the machine with the GPUs:

```
./startup.sh --gui
```

This installs anything missing and serves the app at `http://127.0.0.1:8770`. Open that address in a browser. To start only the server:

```
python -m resopt.app.server                     # this computer only
python -m resopt.app.server --host 0.0.0.0      # also reachable from other machines on your network
```

If NVRS-CUDA was built somewhere other than the default `~/.resopt/nvrs`, say where before starting:

```
export RESOPT_NVRS_HOME=/root/nvrs_build    # or start the app with --nvrs-home /root/nvrs_build
```

### Phone, tablet, another computer

The app is a web page served by your GPU machine, so any browser can use it, including a phone.

- **Same network (office or home Wi-Fi):** start the server with `--host 0.0.0.0`, then open `http://<the GPU machine's IP address>:8770` on the phone. On Windows you may need to allow port 8770 through the firewall once. The layout switches to one column on narrow screens.
- **From outside the network:** use your VPN, or an SSH tunnel (`ssh -L 8770:localhost:8770 you@gpu-machine`, then open `http://localhost:8770`).
- **Do not publish it on the open internet.** The app has no login, and anyone who can reach it can start GPU jobs and read result files. The heavy work always runs on the GPU machine, never on the phone.

## 3. Start here: one tab per step

The app opens on a vertical list of every step (2026-12-17). A click opens that step as its own page; the **All steps** button at the top of the page, or the browser's Back, returns to the list. `http://localhost:8770/#hm` (or any other step name) opens a page directly.

The numbered tabs are the steps of the workflow, in the order they run. The **Dashboard** draws them as a row of boxes with the state of each one (*not run yet*, *running*, *done* with the date, *failed*); click a box to go to its tab.

| Tab | Step | Needs first |
|---|---|---|
| 1 · Simulate | One NVRS-CUDA run of a deck, to see that the model runs and how fast. | nothing |
| 2 · Label data | Every member of the prior ensemble run in NVRS-CUDA or OPM Flow, packed into `surrogate/data`. Hours; done once. | nothing |
| 3 · Train surrogate | The PINO surrogate trained on the labelled data, followed live in MLflow. | 2 |
| 4 · Well models | The learned well models (CCR mixture of experts, LSTM) that turn the surrogate's states into well rates. | 3 |
| 5 · Compare | Surrogate and well models against NVRS-CUDA: on the trained report steps, then on all 247. | 3 and 4 |
| 6 · History matching | The observed data (one NVRS-CUDA run of the true model), then the history match: aREKI on the surrogate, with the forward's well models (Inside or AI), the Bayesian samplers and the adjoint as options. | 3, 4 and the observed data |
| 6b · Bayesian HM | SMC, pCN-MCMC or random-walk MCMC from the prior on the same forward, and their comparison with aREKI. | 6 |
| 6c · Adjoint HM | Refinement of the matched model in NVRS-CUDA (adjoint or Levenberg-Marquardt), compared with aREKI. | 6 |
| 7 · Well placement | GA or PSO places the wells, EnOpt tunes the rates, one NVRS-CUDA run checks the best plan; a live movie shows the search. | 6 |

Every numbered tab is laid out the same way:

- a short paragraph on what the step does and why it comes where it does;
- the **run settings**, shared by every step so that training and inference always use the same data: the number of members (training plus held out), the held-out fraction, the GPU for one-GPU steps and, in tab 3, the training GPUs (tick boxes, one per GPU found);
- a card per step with its state, a line *First: ...* naming any earlier step that has not been done (with a link to its tab), and **Run**;
- the step's log, live, on the same page;
- the settings that step reads, and only those, so no setting appears in two tabs. Settings the workflow fixes (PINO, the batch size, at most 300 epochs, the Norne run switches) are not shown.

**Run** saves any changed settings first. A step does not start while another Norne step is running, whether it was started here or by a script such as `norne110.sh`: its log says which process is running. Steps started outside the page show as *running (started outside this page)*, and the Dashboard lists them.

For **any other reservoir model**: write or load its deck in Deck Studio, run it once in tab 1, then use the **Workflow** tab (priors, ensemble runs, an autoregressive surrogate) and the *Any other deck* sections of tabs 6 and 7 for history matching and well placement on that deck.

The pills at the top right are a live status line: one per GPU with its load, WSL, whether `nvrs_cuda` is built, and whether LLM help is available. Green means ready, red means something to fix. **Check the machine** and **Build** are on the Dashboard.

## 4. The tabs

### Dashboard
The first page, and the place to start. It says what the app does, then gives three short paths in words: the first time on a machine (**Check the machine**, **Build**), the surrogate workflow for Norne (the row of seven boxes with the state of each step, and a sentence per step on what it does and why it comes there), and any other reservoir model (Deck Studio, tab 1, Workflow). It also lists Norne steps running outside the page, and what the Jobs, Results and Guide tabs are for. A step that was refused (another step running, or an earlier one missing) shows as *not started*, not *failed*.

### Deck Studio
An editor for NVRS decks (`.DATA`).

- **Open a deck** from the list, or press **New deck** for a skeleton (RUNSPEC, GRID, PROPS, SOLUTION, SCHEDULE).
- **Completion:** press `Ctrl+Space` for every keyword NVRS reads; after a keyword it lists the admissible values. Picking a keyword inserts its syntax with placeholders.
- **AI completion:** with the box ticked, pause typing and grey ghost text suggests the rest of the line or the next keyword block; `Tab` accepts it, `Esc` dismisses it. It uses Claude with the NVRS keyword database as reference, so it only suggests keywords NVRS actually reads. It needs Anthropic credentials on the server (`ant auth login`, or `ANTHROPIC_API_KEY`); without them the box does nothing and everything else still works.
- **Hover** a keyword for its meaning, syntax, default and values. The **Keyword** panel shows the same for the keyword under the cursor.
- **Checks as you type:** unknown keywords (warning: NVRS ignores them), values outside the admissible set (error), record lists or arrays not closed by `/` (error). The count is shown next to the buttons; problems are underlined.
- **Ask about this deck:** a question box. Tick *include selection* to send the selected lines with it ("check these lines", "what does CPRDECOUPLE do").
- **Save** writes the deck to `decks/user/`. **Run in NVRS** saves it and opens tab 1 with it selected.

### 1 · Simulate
One NVRS-CUDA run of one deck on one GPU, with its log beside it.

- **Deck:** any deck in `decks/`, `surrogate/simulator_data/` or `decks/user/`.
- **Backends:** AmgX, HYPRE, Ginkgo, Ginkgo FP32. Select several to run the same deck with each, one after the other.
- **GPU:** a list of the GPUs found on this machine; nothing to type. The default is the RTX 6000 Ada.
- **Defaults** are the recommended settings: AmgX, MIXED 1 (FP32 multigrid inside an FP64 Krylov solver), EMULATE 1 (df64 operator), analytic Jacobian, and the time step and Newton start learned during the run. The two ML switches read files from earlier runs and stay off. Change them only to compare.
- **Compare with OPM Flow** (on by default): after the NVRS run, OPM Flow runs the same deck on the CPU and `compare_<CASE>.html` is written under `runs/nvrs/compare/`: the 3-D fields of both simulators and their difference for every report step, with a movie, the well curves of both, the errors per step and the timing. The OPM run is reused while the deck is unchanged. Decks written in NVRS's own keywords have no OPM counterpart and are run without it.
- **Reports:** every HTML report under `runs/` is listed, newest first, and opens inside the tab or in a new browser tab: each NVRS run's own page, the OPM Flow comparisons, and the reports other steps and models wrote (ablations, held-out well checks and so on). When a run ends, the newest report it wrote opens by itself, the comparison first.
- **Solver studies:** the precision regression, the multigrid comparison and the learned time step and Newton start check, on Norne.
- **Simulator settings the workflow uses:** the `simulation` section of `config/resopt.yaml`.

### 2 · Label data
Runs `extract_data.py`. The simulator is `numerical_solver` (`nvrs` or `flow`); the settings shown are the labelling ones: the grid the prior is generated on (`PROPS.nx`, `ny`, `nz`, which must match the deck) and the bounds its permeability and porosity are clipped to (`minn`, `maxx`, `minnp`, `maxxp`), the geostatistics, the validation and test counts, and the seed. Existing data are never overwritten by accident: with data present the step stops and says so. Tick *Label again* to move the current data to `runs/norne_wf/before_gui_label_<date>/` (kept, not deleted) and label from scratch.

The prior ensemble that gets labelled is set by `geostats.type_geo`: 1 is a Gaussian random field (`varr`, `len_scale`), 2 the Norne geostatistical prior (the default, used by the shipped model), and 3 **multiple-point statistics with MPSlib**. With 3, every layer is simulated from a 2-D training image and each facies gets its own permeability and porosity (`facies_perm`, `facies_poro`, with `perm_log_sd` and `poro_sd` as the spread inside a facies, clipped to the deck's `PROPS` bounds). The training image is `geostats.mps.training_image`:

| Choice | Image |
|---|---|
| `channels` | sinuous sand channels made on the spot (`ti_channels`, `ti_width`) |
| `checkerboard` | MPSlib's checkerboard, made on the spot |
| `strebelle`, `lines`, `bangladesh`, `stones`, `maze` | MPSlib's library images, downloaded from GitHub the first time and kept in `surrogate/data/training_images` |
| `file` | your own image in `ti_file`: a `.npy` 2-D array or a GSLIB / SGeMS file |

`method` picks the MPSlib algorithm (SNESIM tree or list, GENESIM); `template`, `n_multiple_grids` and `n_cond` are its search settings. **Preview the prior** draws the training image and three realisations of layer 1 in a few seconds, so you can try training images and facies values before labelling; it may run while other steps are running.

### 3 · Train surrogate
Runs `train.py` with torchrun on the ticked GPUs (DDP when more than one), at most 300 epochs, keeping the best checkpoint; the learned loss weights start fresh each time. **Training curves** runs `plot_metrics_run.py` (it may run while training continues) and shows its figure.

The **MLflow runs** table lists every run in `surrogate/src/mlruns`: name, experiment, state, start, epochs, and the latest training loss, validation loss and selection score. Click a run to plot its losses per epoch (log scale; hover for values). It refreshes every 30 s, so a run in progress can be followed. Runs that stopped without closing (a crash or a kill) show as *ended*. For the full MLflow interface run `mlflow ui --backend-store-uri surrogate/src/mlruns` in WSL.

Below are the surrogate's settings: losses, optimiser, scheduler, and the fluid properties used by the physics loss.

### 4 · Well models
Runs `moe_ccr.py`: the CCR mixtures of experts (states and rock inputs; XGBoost-XGBoost and XGBoost-sparse GP; hard and soft) and the LSTM, trained on the simulator's states and rates. Settings: the model families (`Train_Moe`) and the experts.

### 5 · Compare
**Compare on the trained report steps** runs `inference.py`: the surrogate and well models against one NVRS-CUDA run of a member. **Every report step** runs it with all 247 report steps on a random training member. The figures and the every-step reports appear in the tab.

### 6 · History matching
**Observed data** runs the true Norne model once in NVRS-CUDA and writes its rates at the trained report steps to `simulator_data/Flow.xlsx` (skipped when that run exists). **History match** runs `run_inverse.py`. When it finishes the tab shows the competition: the champion, the best of the best, the number of NVRS-CUDA runs, and per method the surrogate misfit of its best member, the ensemble mean and the NVRS-CUDA misfit; then the refiners. Settings: the `INVERSE_PROBLEM` block (`competition`, `assimilation`, `competition_settings`).

**Options in the run-settings bar of this tab (2026-12-17).** *HM forward* picks the well models inside the forward: **Inside** (chosen on the history, the default and the better match in NVRS-CUDA) or **AI** (chosen on the out-of-time test). *Samplers* adds SMC, pCN-MCMC or MCMC after aREKI, each from the prior, about 25 surrogate forwards each; their progress and the comparison with aREKI appear in the **Bayesian HM** tab. *Adjoint before placement*: off (the default), the aREKI ensemble mean goes straight to well placement; on, placement takes the best matched model, including the refinements of the **Adjoint HM** tab. The settings live in `runs/norne_gui.json`.

### 6b · Bayesian HM
Status, log and comparison page of the samplers (`runs/norne_wf/bayes_hm.sh`, page `runs/norne_wf/reports/bayes.html`): data RMSE on the surrogate and in NVRS-CUDA, history $`R^2`$ of the posterior mean, and how much of the true data falls inside each posterior's P10 to P90 band. Opening `http://localhost:8770/#bayes` goes straight to it (any tab name works after `#`).

### 6c · Adjoint HM
The NVRS-CUDA refinement of the matched model and its comparison with aREKI, all simulated in NVRS-CUDA.

*Any other deck* runs history matching on the case of the Workflow tab, with `history_matching` from `config/resopt.yaml`: `assimilation` picks an ensemble method (aREKI, ESMDA, EnKF, EnRML, IES), a gradient method (DGN; RML, an L-BFGS-B fit per member; ADJOINT, the surrogate's adjoint with L-BFGS-B) or DDPM-DSI. **Run NVRS adjoint HM** uses the simulator's own adjoint gradients with L-BFGS-B (experimental).

### 7 · Well placement
**Place the wells** runs `runs/norne_wf/placement.ps1`: the champion becomes a deck, the optimiser in `placement.yaml` searches on the proxy, then one NVRS-CUDA run checks the best plan; the tab shows its NPV next to the proxy's and the wells.

The **live movie** shows the best plan of every generation (GA, PSO) and iteration (EnOpt) on a top view of the model, coloured by log10 permeability (jet). Producers are circles, injectors triangles, and a faint line follows each well through the earlier generations. While a search runs the movie follows it; **Play** replays it, the slider or a click on the NPV curve picks a generation, and hovering the map shows a cell or a well. The optimiser writes the frames to `runs/optimise/live.json`.

*Any other deck* runs well placement on the Workflow tab's case with the `optimisation` section of `config/resopt.yaml`; the movie follows it too.

### Workflow (any deck)
`config/resopt.yaml` as switches, buttons and number boxes, one collapsible block per section, apart from the sections that live in tabs 1, 6 and 7. The grey text under each name is the comment for that key in the YAML file. A changed value turns amber; **Save changes** writes it back and keeps the comments. A list of names (the well rates to match, the model's input and output properties) is a row of chips: click × to drop one, or open **Choose** for the full list, where each name has a tick box and a short description; tick to add, untick to drop, and the list stays open until you click elsewhere. A line under the chips says what each chosen name means. Only names the code reads are offered; the order you pick is the order used. These lists must match the labelled data and the trained model, so changing one means labelling and training again. A setting that names a file or folder (the deck, the schedule, the fault and summary files, `file_location`, `surrogate.config`) is a folder browser: the menu shows the folder the file is in (named under the menu), with **..** (the folder above), the subfolders to open and the files to pick. You can walk to any folder or drive on the machine; the path is written relative to where the code reads it when it can be, otherwise in full. **Other path...** takes a typed path. `mps.exe_folder` lists the folders where the MPSlib programs were found. In tab 1 the deck menu groups the decks by folder and shows each one's full path; **Browse the computer for a deck...** walks the folders (`..` for the folder above, then into subfolders) and lists the `.DATA` decks in each, and a deck picked this way joins the menu. The run-settings bar at the top of every Norne step tab shows the deck those steps use; click it to go to the DECK setting. PERMX_INCLUDE, PORO_INCLUDE and FAULT_INCLUDE are menus of the files the deck INCLUDEs, each labelled with its section and first keyword, the right kind first. For the Norne surrogate, start with **DECK**: pick the field's main `.DATA` deck and the other file settings (`file_location`, the permeability, porosity and fault-multiplier include names, the fault definitions, the completion schedule and the summary section) are filled in from the deck's own INCLUDE files, each recognised by its first keyword or its section. A SUMMARY or SCHEDULE section written inline in the deck (no include) is found too: SUMMARY_DATA or COMPLETIONS_DATA then points at the deck itself, since the code only reads the WOPR and WELSPECS/WCONINJE/WCONHIST blocks. **Fill the other file settings from this deck** does the same on demand; anything the deck does not keep in a separate file is named so you can set it by hand. Nothing is written until **Save changes**. **SUMMARY_DATA** can also be written in the page: **Write the summary here** shows the current file, tick boxes for the quantities (WOPR, WWPR, WGPR, WBHP, WWIR, WGIR) and for the producers read from the completion schedule (those under WOPR are the producers the surrogate learns, taken in well-name order), and a text box you can edit. **Save as a new file and use it** writes a new `.inc` next to the deck and a copy of the deck (named `<deck>_<summary>.DATA`) whose SUMMARY section INCLUDEs it: the INCLUDE of the old summary file is renamed, or an inline SUMMARY section becomes one INCLUDE of the new file. SUMMARY_DATA and DECK are set to the two new files, so the runs write exactly the rates in the editor. Existing files are never overwritten. A change of rates or wells means labelling and training again. `workflow.case` is a menu of the decks in `decks/` and those saved from Deck Studio (`decks/user`). **Run deck** runs every task switched on in `run`; the row of buttons runs one task on its own (priors, forward ensemble, dataset, AR surrogate, the learned time step and pressure prior, report, everything).

### Jobs
Every job started from the app, newest first, with its state (running, done, failed, stopped) and run time. Click one to stream its log; **Stop** ends it. Jobs keep running if you close the page.

### Results
Every figure, HTML page, table and log the stages wrote, newest first. Click to open full size. **Rebuild report** collects them into `runs/report.html`.

### Guide
This page.

## 5. `config/resopt.yaml`, section by section

One file drives the general workflow. The app edits it for you, but it is plain YAML with a comment above every key, so you can also edit it in any editor (section 7 sets up completion for that). Yes/No values are switches in the app.

### `run`: which tasks to do
One switch per task, run in this order: `build`, `simulate`, `regression`, `solver_comparison`, `priors`, `forward`, `dataset`, `train_dt`, `train_prior`, `ml_check`, `surrogate`, `ar_surrogate`, `history_matching`, `nvrs_adjoint_hm`, `optimise`, `report`. `build` is skipped when NVRS is already built. Typical choices:

- *Just simulate my deck:* `build`, `simulate`, `report`.
- *History match my deck:* add `priors`, `forward`, `history_matching`.
- *Full study:* also `dataset`, `train_dt`, `train_prior`, `optimise`.

### `workflow`: the case and the machine
- `case`: the deck name in `decks/` without `.DATA` (`NORNE`, `SMALL3P`, or your own).
- `forward_engine`: NVRS-CUDA or OPM Flow for the ensemble runs.
- `gpus`: which GPUs to spread runs over. In the app this is a row of tick boxes, one per detected GPU.
- `ranks`: GPUs per single simulation (1 is normal).

### `simulation`: how NVRS runs
`binary` (standard, Tensor Core or FP64 build), `linsolver` (AMGX, HYPRE, GINKGO), `mixed`, `emulate`, `jacobian`, `tc_precision`, `newton_tol`, `lin_tol`, `lin_forcing_max`, the learned Newton start (`online_prior`, `ml_prior_file`), the learned time step (`online_dt`, `ml_timestep`), `adjoint`, and `extra_keywords` (any deck lines to append). The defaults are AMGX, MIXED 1, EMULATE 1, ANALYTIC, NEWTONTOL 1e-3, LINTOL 1e-4, LINFORCINGMAX 1e-2, with the online time step (`online_dt`) and online Newton start (`online_prior`) on, and the file-based ML aids off.

### `solver`
Older solver settings that tab 1 and the regression stage read. Leave as is.

### `priors`: the prior ensemble
How the uncertain rock is generated: `prior_method` (two-point Gaussian, multiple-point statistics, mpslib), `ensemble_size`, correlation `range_cells`, porosity-permeability correlation, `seed`. The prior mean comes from the deck's own PORO and PERMX.

### `forward`: the ensemble runs
NVRS on every prior member, spread over the GPUs; `limit` runs only the first N.

### `ml`: learned solver aids
`dt_model` (learned time step: none, QuantileGBM, FNO1d) and `prior_model` (learned Newton start: none, Extrapolate, PODRidge, FNO3d), trained on the ensemble runs.

### `surrogate` and `ar_surrogate`
`surrogate` launches the Norne PINO chain from this file. `ar_surrogate` is the general autoregressive surrogate that works on any deck's forward runs: architecture, epochs, ranks.

### `history_matching`
- `assimilation`: aREKI (adaptive regularised ensemble Kalman inversion), ESMDA, or DDPM-DSI (a diffusion model on the ensemble).
- `n_assim`, `max_iter`: iterations.
- `noise_percent`: measurement noise as a percentage of the data.
- `parameterisation`: how the rock is compressed before updating (DCT or a variational autoencoder).
- `forward`: what simulates the members during the match: `nvrs` (exact, slow), `surrogate`, or `proxy`.
- `nvrs_adjoint`: the experimental gradient-based match using NVRS's own adjoint.

### `optimisation`: well placement and rates
- `optimiser`: GA (genetic algorithm), PSO (particle swarm), EnOpt (ensemble optimisation, robust over many rock models), **GA+EnOpt** or **PSO+EnOpt** (GA or PSO places the wells over the whole field, then EnOpt tunes the rates across the history-matched models). GA+EnOpt is the default.
- `target`: `locations`, `rates` or `both`.
- `n_producers`, `n_injectors`, `rate_min`, `rate_max`: the decision space.
- `population`, `generations`: GA population and generations (swarm size and iterations for PSO).
- `forward`: `proxy` (fast capacitance-resistance model, the default inside the loop), `surrogate`, or `nvrs`. The best plan is always checked once with NVRS at the end.
- Economics: `oil_price`, `gas_price`, water costs, `discount_rate`, capacities, `capex_producer`, `capex_injector`, `horizon_days`.

### `report`
What goes into `runs/report.html`.

## 6. The Norne surrogate chain

This is the PINO surrogate of Norne, its history matching and the well placement that follows. In the app each step is a numbered tab (section 3). From a terminal, one script runs them all end to end:

```
cd surrogate/src
bash well_modeling.sh
```

It asks how many GPU ranks to use and then runs, in order: data extraction with NVRS, surrogate training, the comparison with NVRS on the 10 training steps, inference, a 247-step test on a random training member, the true data from the true Norne model (written once to `simulator_data/Flow.xlsx`), the history-matching competition, and well placement with one final NVRS check.

### `DECK_CONFIG.yaml` (tabs 2 to 6)
The blocks you are most likely to touch:

- `custom.fno_type` (FNO or PINO), `custom.ntrain`, `custom.steppi` (10 report steps), `custom.numerical_solver` (`nvrs`).
- `loss`: the fixed weights of each term (pressure, saturations, physics, Peaceman). The physics term is always on.
- `custom.INVERSE_PROBLEM`: the history match. `assimilation` picks the main Norne method (aREKI or ESMDA). `competition: "Yes"` runs all the methods and picks a champion. `competition_settings` holds iterations, ensemble sizes and the pCN, SMC and L-BFGS budgets.

### How the history-matching competition works
1. Every ensemble method runs through the surrogate (no NVRS inside the loop): aREKI, ES-MDA, EKI, EnKF, EnRML, IES, IES2 and RML.
2. The best member of each method is run once with NVRS (8 runs). The member with the lowest NVRS misfit on WOPR, WWPR and WGPR is the best of the best.
3. Starting from it, pCN-MCMC, SMC and L-BFGS each refine the model through the surrogate, and each result is run once with NVRS (3 runs).
4. The lowest NVRS misfit among those is the **champion**. It goes to well placement.

At most 11 NVRS runs happen in history matching. Every ensemble is saved under `RESULTS/HM_RESULTS/COMPETITION/`, the champion under `CHAMPION_RESERVOIR_MODEL/`, and the winner's ensemble under `POSTERIOR_ENSEMBLE/`. The data are the true-model rates at the 10 training steps, with zero-rate points removed, each rate scaled to one digit, and 5% noise.

### `placement.yaml` (tab 7)
The same layout as `resopt.yaml`, set up for Norne: `optimisation.base_deck` is the champion deck written by `runs/norne_wf/hm_to_deck.py`, `optimiser: GA+EnOpt`, `forward: proxy`, `gpus: [1]` (the Ada). One NVRS run checks the best plan afterwards (`runs/optimise/nvrs_check.json`).

## 7. Checking files and completion in your own editor

The app checks everything as you type. Outside the app:

```
python -m resopt.deckassist.check decks/MYFIELD.DATA config/resopt.yaml   # check files
python -m resopt.deckassist.check --all                                    # every shipped deck and config
python -m resopt.deckassist.check --editor                                 # editor schemas and snippets
```

The check reports deck problems (unknown keywords, bad values, missing `/`) and YAML problems (a value of the wrong type, a choice outside its set, a key no shipped config uses, which usually means a typo). It exits with code 1 if there are errors, so it can run before a job.

`--editor` writes `schemas/*.schema.json`, `.vscode/settings.json` and `.vscode/nvrs-deck.code-snippets`. Open the folder in VS Code and install the recommended **YAML** extension (Red Hat). Then in `config/*.yaml`, `placement.yaml` and `DECK_CONFIG.yaml` you get key and value completion, hover help taken from the comments, and red underlines on wrong values. In `.DATA` and `.INC` files every NVRS keyword is a snippet with its admissible values.

## 8. Common questions

**Which GPU is used?** The one you pick from the list (tab 1 and the run settings of tabs 2 to 7) or tick (training GPUs, Workflow). Ensemble runs are spread over the ticked GPUs.

**The pill says `nvrs_cuda not built`, but I built it.** The app looks in `~/.resopt/nvrs` unless `RESOPT_NVRS_HOME` says otherwise. Set it to your build folder and restart the app.

**Can I use my own field?** Yes. Put the deck in `decks/` (or save it from Deck Studio), set `workflow → case` to its name, and run. An ECLIPSE deck (through FIELDDECK) needs DIMENS, PORO and PERMX in the deck or its INCLUDE files. A deck written in NVRS's own keywords (NX, NY, NZ, WELLS, as Deck Studio makes) also works: its rock comes from PERMFILE and POROFILE, or from PERMMIN/PERMMAX when it has none, and each member gets its own PERMFILE and POROFILE. Well placement needs an ECLIPSE schedule, so it is for FIELDDECK decks only. The Norne surrogate chain stays Norne-only; for another field use `ar_surrogate` and the general history matching.

**Where do results go?** `runs/<stage>/` for the general workflow, `surrogate/RESULTS/` for the Norne surrogate. The Results tab lists both.

**A job failed.** Open it in Jobs: the end of the log says why. Fix the setting, save, run again; finished members are not re-run unless you ask.
