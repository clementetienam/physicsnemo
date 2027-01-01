# Training on the equations alone

The networks learn from the black-oil equations and need no simulator runs. The rock, the initial state and the well schedule go in. The
networks forecast the next report step, the forecast is put into the three balances of water, oil and gas, and whatever the balances cannot
account for is the loss. At prediction a correction solves the same equations approximately after each step, also without data.

## Choose what the networks learn from

One line in `surrogate/src/conf/DECK_CONFIG.yaml` decides, and the same `train.py` and `inference.py` read it:

| `training_mode` | Learns from | Simulator runs needed |
|---|---|---|
| `data_physics` (default) | simulator runs, with the equations as a penalty | yes |
| `data` | simulator runs only | yes |
| `physics` | the equations only | **none** |

## Train

```bash
bash scripts/get_surrogate_data.sh               # once: the Norne deck and 100 rock models
TRAIN_MODE=physics bash nvrs_wf.sh train         # rock files, training, forecast and page
```

or, from `surrogate/src` with `training_mode: "physics"` in the yaml:

```bash
python train.py          # writes the rock files, then trains; run it again to go on after a stop
python inference.py      # forecasts the test rocks and writes the page
```

`TRAIN_MODE` overrides the yaml for one command. `NORNE_WALL_H=3.6` stops the training cleanly after an epoch once 3.6 hours have passed.
The whole workflow, without labels: `TRAIN_MODE=physics bash nvrs_wf.sh all`. It leaves out the labelling, the training curves and the
well models, which this training does not need.

Training uses every GPU of the node, up to one per rock of a batch (four as shipped): each GPU takes its rocks, and the gradients are
summed over NCCL before every update, so the updates are those of one GPU. `--gpus 1` keeps it on one.

Needed: one GPU with about 20 GB of free memory, `g++`, and `nvcc` for the forecast.

What happens:

1. **Rock files.** Each rock is a set of permeability, porosity and fault multipliers. The simulator's grid and schedule reader turns it into cells,
   connections and well factors. No time step is run.
2. **Training in four stages**, each from the weights of the one before: the first year, then longer parts of the history, then all 247 report
   steps. The stages are listed under `physics_only` in the yaml. Together they are 31 epochs and took 8.4 hours on one RTX 6000 Ada.
3. **Forecast** of the test rocks with the correction: states at ten report steps and rates of every well at all 247.

Everything is written to `surrogate/MODELS/PHYSICS_ONLY`; the page is `forecast/forecast.html`. If NVRS-CUDA runs of the test rocks exist in
`runs/norne_wf/val_runs`, the page also scores the forecast. The training never opens them.

`python physics_only/run.py forecast --no-networks` runs the correction without the networks, a useful control.

## What you supply, and what NVRS-CUDA does

You supply a reservoir model: the deck and a set of rocks. NVRS-CUDA's reader turns it into cells, pore volumes, connections, well factors,
the schedule, the fluids, the rock curves and the initial state, in about 0.6 seconds for a rock. No simulator run is needed for training or
forecasting.

## Another reservoir

Supply three things and set them under `physics_only`:

| What | Key |
|---|---|
| The rocks: one complete field deck per rock, each with all its INCLUDE files. Eclipse and OPM decks are the same format and are read as they are | `decks` |
| An NVRS-CUDA run deck: what the field deck leaves out | `run_deck` |
| Your own choice of report steps and scales, or `null` to take them from the deck | `field` |

```yaml
    decks: "../../my_field/rock*/FIELD.DATA"
    run_deck: "../../my_field/RUN.DATA"
    field: {}
```

With `field: {}` a step whose balances do not close is repeated with a shorter one. The solver then forecasts alone, without the networks.
Set `step_tolerance: 0` to take whole report steps with the networks, as for Norne; do so only where the balances close that way.

The reader stops with a message when a deck uses physics these equations do not have: more than one SATNUM or PVTNUM region, no PVTO with
PVTG or PVDG, DRSDT, hysteresis models other than Carlson, or gas-oil capillary pressure. Wells may be on oil, water, gas, liquid,
reservoir volume or bottom-hole pressure control. Two decks have been run: Norne, and a synthetic 50 x 50 x 10 reservoir with five wells. On the second, the solver with step control
reaches R² of 0.998 for pressure, 0.9995 for water and 0.966 for gas saturation against NVRS-CUDA, and 0.999 for the three well rates.

### Check the solver on your deck first

The forecast without labels ends with an approximate solver, and that solver does not suit every reservoir. Before training, run it once on
your deck and compare its rates and final pressure with one NVRS-CUDA run:

```bash
bash nvrs_wf.sh fast my_field/FIELD.DATA --run-deck my_field/RUN.DATA
```

It works on the Norne rocks and on the synthetic reservoir. It did not finish the SPE10 model (1.1 million cells, very sharp changes in
permeability): its balances did not close at useful step lengths. It also loses part of the injected water over a long run, about 6 percent of the net
injection on one Norne rock and 17 percent on the original Norne deck. If it disagrees with NVRS-CUDA, train on simulator runs instead
(`training_mode: "data_physics"`).

## After the training: compare, history matching, well placement

```bash
TRAIN_MODE=physics bash nvrs_wf.sh compare truedata hm place
```

There is no `wells` stage: the well rates come from the equations. The same solver forecasts every rock in the history match, so a match takes
longer than with a model trained on simulator runs; it prints the expected time before it starts. On four GB200, 110 rocks take about 18 s
per update, a match 2.3 to 3.6 minutes, and the placement search 4.6 minutes. Its best models, and the winning well plan,
are checked in NVRS-CUDA.

The match first measures how far the forecast is from NVRS-CUDA and corrects for it. With no labelled runs on disk it makes ten NVRS-CUDA runs
for this (`ME_RUNS=10`), once; the result is kept in `surrogate/RESULTS/MODEL_ERROR` until the model, the settings or the data change.

### A CMG IMEX model

`cmg_to_deck.py` turns the IMEX input file (`.dat`) into the two decks:

```bash
python ../simulator/full_reservoir_simulator/GPU_reservoir_simulator/cuda/scripts/cmg_to_deck.py model.dat my_field FIELD
```

It writes `my_field/FIELD_FIELD.DATA` (for `decks`) and `my_field/FIELD.DATA` (for `run_deck`, or to run in NVRS-CUDA). It reads black-oil
models on Cartesian or corner-point grids, in SI or FIELD units, with one PVT table and one rock type. A keyword that would change the answer
and is not converted stops it with the line number. The `.sr3` files hold results and are not read. It was checked by writing the synthetic
reservoir in IMEX form and converting it back, which returned the same cells, connections and schedule. Corner-point grids have not been
checked that way, and neither has a file saved by CMG itself, so read the converted deck before relying on it.

## Settings

| Key under `physics_only` | Meaning |
|---|---|
| `stages` | rocks, epochs, first number of report steps (`start_steps`) and learning rate of each stage |
| `check_rocks` | rocks scored after every epoch where a run exists |
| `placement_step` | the correction's work per report step in well placement, where new wells disturb the field: rounds, updates, sweeps, pressure tolerance and iterations |
| `test_rocks`, `forecast_batch` | rocks to forecast, and how many together |
| `weights` | forecast with these weights instead of your own last stage |

The published results used the 110 rocks that `nvrs_wf.sh label` draws, with 100-103 in the first stage and 104-109 for testing.

## Files

| File | Content |
|---|---|
| `run.py` | the steps above |
| `black_oil.py`, `balance.py` | fluids, wells, and the discrete balances on the simulator's connections |
| `equation_loss.py` | the loss, read in cells, blocks, zones and compartments |
| `network_inputs.py`, `train_equations.py` | network inputs, the four U-FNOs and the training loop |
| `correction.py`, `pressure_solver.py`, `transport.py` | the correction at prediction |
| `step.py`, `step.cu` | the same correction compiled into one library: one report step for a batch of rocks |
| `fast_loss.py`, `fast_balance.py`, `kernels.py`, `kernels.cu` | the same equations, compiled for the forecast |
| `forecast_equations.py`, `report.py`, `states.py` | forecast, page, and reading of finished runs for the scores |
| `model.py`, `rock_curves.py` | the reservoir as the reader wrote it: size, days, fluids, saturation functions, start |

## Scope

The comparison, history matching and well placement steps of the workflow use this forecast when `training_mode` is `physics`.
