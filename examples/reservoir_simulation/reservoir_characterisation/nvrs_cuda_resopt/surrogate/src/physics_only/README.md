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

You supply a reservoir model: the deck and a set of rocks. NVRS-CUDA's reader turns it into cells, pore volumes, connections, well factors
and the schedule, in about 0.6 seconds for a rock. These are 91 % of the numbers the training reads. No simulator run is needed for training
or forecasting. The initial state in `norne_start.npz` belongs to Norne, and so do the grid regions there, so another field needs its own file.

## Settings

| Key under `physics_only` | Meaning |
|---|---|
| `stages` | rocks, epochs, first number of report steps (`start_steps`) and learning rate of each stage |
| `check_rocks` | rocks scored after every epoch where a run exists |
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
| `fast_loss.py`, `fast_balance.py`, `kernels.py`, `kernels.cu` | the same equations, compiled for the forecast |
| `forecast_equations.py`, `report.py`, `states.py` | forecast, page, and reading of finished runs for the scores |
| `norne_start.npz` | initial state and regions of the Norne deck |

## Scope

The code is set up for the Norne deck and trains on one GPU. History matching and well placement use the networks trained on data.
