# SPDX-FileCopyrightText: Copyright (c) 2024 - 2027 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Clement Etienam

"""
=====================================================================
                  SEQUENTIAL TRAINING UTILITIES
=====================================================================

This module provides high-level training utilities for sequential
reservoir forward-modeling surrogates. It centralizes routines to
persist models and checkpoints and to run the multi-target training/
validation loop with logging and MLflow instrumentation.

Key Features:
- Unified saving of best models per target (pressure/saturation/gas/oil/Peaceman)
- Checkpoint writing/restoring with epoch metadata
- Multi-target training loop with per-target schedulers
- MLflow metric logging and console progress logging
- Support for distributed (DDP) execution

Usage:
    from forward.utils.sequential.training_function import (
        save_all_models,
        save_all_checkpoints,
        run_training_loop,
    )

@Author : Clement Etienam
"""

# Torch & PhysicsNeMo
import os
import math
import torch
import copy

from forward.machine_extract import (
    save_model_to_buffer,
)
from forward.utils.sequential.training_config import (
    DataLoaders,
    ModelKeys,
    NormParams,
    Optimizers,
    PhysicsParams,
    Schedulers,
    SurrogateModels,
    TrainingState,
)

from physicsnemo.launch.logging import (
    LaunchLogger,
)


def run_training_loop(
    dist,
    logger,
    cfg,
    mlflow,
    use_epoch: int,
    pde_method: str,
    models: SurrogateModels,
    loaders: DataLoaders,
    keys: ModelKeys,
    physics: PhysicsParams,
    norm: NormParams,
    optimizers: Optimizers,
    schedulers: Schedulers,
    state: TrainingState,
) -> None:
    """Run end-to-end training/validation loops with logging and checkpointing.

    Executes training over ``cfg.training.max_steps`` epochs, stepping the
    appropriate optimizers/schedulers per mini-batch and logging metrics to
    MLflow/console. Tracks the best-performing models (by training loss), and
    periodically saves both full model files and lightweight checkpoints.

    Parameters
    ----------
    dist : Any
        Distributed context exposing ``rank``, ``device``, etc.
    logger : logging.Logger
        Logger for console/file messages.
    cfg : DictConfig
        Hydra configuration with model/training settings.
    mlflow : module
        Active MLflow client for metric logging.
    use_epoch : int
        Last restored epoch; training resumes from ``max(1, use_epoch+1)``.
    pde_method : str
        PDE residual method identifier forwarded to step functions.
    models : SurrogateModels
        Per-target surrogate models, composite model, and best-so-far snapshots.
    loaders : DataLoaders
        Training and validation data loaders.
    keys : ModelKeys
        Input/output tensor key lists and target variable names.
    physics : PhysicsParams
        Physical constants, grid dimensions, and relative-permeability tables.
    norm : NormParams
        Normalisation bounds for inputs, outputs, permeability, and pressure.
    optimizers : Optimizers
        Per-target optimizers.
    schedulers : Schedulers
        Per-target learning-rate schedulers.
    state : TrainingState
        Step callables and mutable metric dicts.
    """
    # Unpack dataclasses into local names so the function body is unchanged.
    composite_model = models.composite_model
    surrogate_pressure = models.surrogate_pressure
    surrogate_gas = models.surrogate_gas
    surrogate_saturation = models.surrogate_saturation
    surrogate_oil = models.surrogate_oil
    surrogate_peacemann = models.surrogate_peacemann
    best_pressure = models.best_pressure
    best_gas = models.best_gas
    best_saturation = models.best_saturation
    best_oil = models.best_oil
    best_peacemann = models.best_peacemann

    labelled_loader_train = loaders.labelled_loader_train
    labelled_loader_trainp = loaders.labelled_loader_trainp
    labelled_loader_testt = loaders.labelled_loader_testt
    labelled_loader_testtp = loaders.labelled_loader_testtp
    labelled_loader_trainev = getattr(loaders, "labelled_loader_trainev", None)
    labelled_loader_trainevp = getattr(loaders, "labelled_loader_trainevp", None)

    output_variables = keys.output_variables
    input_keys = keys.input_keys
    input_keys_peacemann = keys.input_keys_peacemann
    output_keys_pressure = keys.output_keys_pressure
    output_keys_gas = keys.output_keys_gas
    output_keys_saturation = keys.output_keys_saturation
    output_keys_oil = keys.output_keys_oil
    output_keys_peacemann = keys.output_keys_peacemann

    _nx, _ny, _nz = physics.nx, physics.ny, physics.nz
    steppi = physics.steppi
    neededM = physics.neededM
    neededMx = physics.neededMx
    neededMxt = physics.neededMxt
    _UO, _BO, _UW, _BW = physics.UO, physics.BO, physics.UW, physics.BW
    _DZ, _RE = physics.DZ, physics.RE
    _p_bub, _p_atm, _CFO = physics.p_bub, physics.p_atm, physics.CFO
    _SWI, _SWR = physics.SWI, physics.SWR
    _SWOW, _SWOG = physics.SWOW, physics.SWOG
    _unique_entries = physics.unique_entries
    _time_physics = physics.time_physics

    _target_min, _target_max = norm.target_min, norm.target_max
    _minK, _maxK = norm.minK, norm.maxK
    _minP, _maxP = norm.minP, norm.maxP

    optimizer_pressure = optimizers.optimizer_pressure
    optimizer_saturation = optimizers.optimizer_saturation
    optimizer_oil = optimizers.optimizer_oil
    optimizer_gas = optimizers.optimizer_gas
    optimizer_peacemann = optimizers.optimizer_peacemann

    scheduler_pressure = schedulers.scheduler_pressure
    scheduler_saturation = schedulers.scheduler_saturation
    scheduler_oil = schedulers.scheduler_oil
    scheduler_gas = schedulers.scheduler_gas
    scheduler_peacemann = schedulers.scheduler_peacemann

    training_step = state.training_step
    validation_step = state.validation_step
    training_step_metrics = state.training_step_metrics
    val_step_metrics = state.val_step_metrics

    if dist.rank == 0:
        logger.info(
            "|-----------------------------------------------------------------|"
        )
        logger.info(
            "|                     START PHYSICSNEMO SOLVER                    |"
        )
        logger.info(
            "|-----------------------------------------------------------------|"
        )
        if mlflow.active_run() is None:
            logger.info("[MLflow] Ensuring an active run before logging...")
            mlflow.start_run()
            logger.info("[MLflow] Active run confirmed.")
    if cfg.custom.model_Distributed == 1:
        torch.distributed.barrier()
    training_loss, validation_loss = 0, 0
    validation_loss_history, training_loss_history = [], []
    best_cost = float("inf")  # initialize so the first comparison always triggers a save
    # NORNE_MAX_STEPS sets the epochs (default Norne's 1000 when unrolled); the LR schedule reads the same
    from forward.epoch_log_format import install as _install_epoch_format
    max_epoch = int(os.environ.get("NORNE_MAX_STEPS", 1000)) if cfg.custom.unroll == "TRUE" else cfg.training.max_steps
    _install_epoch_format(total=max_epoch)  # one row per group, 'Epoch n/N'
    # Time budget (NORNE_TIME_BUDGET_H, as resopt's --time-budget-h): the LR follows
    # lr0 (lr_final / lr0)^(elapsed / budget) instead of the per-batch gamma, so the decay ends when
    # the budget does whatever the epoch time; training stops at the budget (the best model is
    # already saved on every improvement).
    import time as _time
    _budget = float(os.environ.get("NORNE_TIME_BUDGET_H", 0) or 0) * 3600.0
    _log_every = max(1, int(os.environ.get("NORNE_LOG_EVERY", 10)))  # Norne: 100
    _ckpt_every = max(1, int(os.environ.get("NORNE_CKPT_EVERY", 25)))
    _t0 = _time.time()
    _opts = [o for o in (optimizers.optimizer_pressure, optimizers.optimizer_saturation,
                         getattr(optimizers, "optimizer_oil", None), optimizers.optimizer_gas,
                         optimizers.optimizer_peacemann) if o is not None]
    _lr0 = [[g["lr"] for g in o.param_groups] for o in _opts]
    # The start LR is scaled with the global batch (seq_misc_operation_1.py); every run ends at lr_final.
    _lr_end = float(cfg.optimizer.get("lr_final", cfg.optimizer.lr))
    if _budget > 0:
        _start = _lr0[0][0] if _lr0 and _lr0[0] else float(cfg.optimizer.lr)
        logger.info(f"time budget {_budget / 3600:.2f} h: LR {_start:.2e} -> {_lr_end:.2e} over the budget, then stop")
    # Best model and early stopping (as the MPS flow maps, resopt/generic_ar/train.py --select
    # combined --patience): score = 0.5 x (training runs + held-out runs), both from the same
    # evaluator, so neither over-fitting the training runs nor a lucky held-out epoch is picked.
    # Stop once the best score has improved by less than NORNE_MIN_DELTA (relative) over the last
    # NORNE_PATIENCE epochs.  Without a training-run check set: Norne's lowest training loss.
    _combined = labelled_loader_trainev is not None
    _patience = int(os.environ.get("NORNE_PATIENCE", 50))
    _min_delta = float(os.environ.get("NORNE_MIN_DELTA", 0.01))
    _best_hist = []

    def _eval_loss(loader, loaderp):
        """Mean validation-step loss over a loader pair (rank 0, no gradients)."""
        tot, nb = 0.0, 0
        for data_e, datape_e in zip(loader, loaderp, strict=False):
            tg = {}
            if "PRESSURE" in output_variables:
                tg["PRESSURE"] = {k: data_e[k] for k in output_keys_pressure}
            if "SGAS" in output_variables:
                tg["GAS"] = {k: data_e[k] for k in output_keys_gas}
            if "SWAT" in output_variables:
                tg["SATURATION"] = {k: data_e[k] for k in output_keys_saturation}
            if "SOIL" in output_variables:
                tg["OIL"] = {k: data_e[k] for k in output_keys_oil}
            tg["PEACEMANN"] = {k: datape_e[k] for k in output_keys_peacemann}
            bl = validation_step(
                composite_model, {k: data_e[k] for k in input_keys},
                {k: datape_e[k] for k in input_keys_peacemann}, tg, cfg, dist.device, input_keys,
                output_keys_saturation, steppi, output_variables, neededM, neededMxt,
                val_step_metrics, physics, norm,
            )
            tot += float(bl.item())
            nb += 1
        return tot / max(1, nb)

    if dist.rank == 0:
        from utils.setup_table import add as _st_add
        if _combined:
            # logger.info(f"best model: 0.5 x (training runs + held-out runs); early stopping when it improves "
            #             f"< {_min_delta * 100:g} % over {_patience} epochs (max {max_epoch} epochs)")
            _st_add("best model", "0.5 x (training-run score + held-out score)")
            _st_add("early stopping", f"improvement < {_min_delta * 100:g} % over {_patience} epochs")
        else:
            # logger.info("best model: lowest training loss (no held-out set)")
            _st_add("best model", "lowest training loss (no held-out set)")
        _st_add("epochs (max)", f"{max_epoch}")
    _stop_flag = torch.zeros(1, device=dist.device)

    # Adaptive gradient clipping, per model.  The 7 Dec run blew up at epoch 110 (pressure
    # residual 4e4 -> 2.6e14) after one oversized step.  Each model's gradient norm is clipped to
    # clip_factor x its running mean norm (an EMA of the clipped norms, after 20 warm-up steps), so
    # no threshold has to be guessed; a non-finite gradient is zeroed so that step changes nothing.
    _clip_factor = float(os.environ.get("NORNE_CLIP_FACTOR", cfg.optimizer.get("clip_factor", 3.0)))
    _clip_state = {}
    _clip_count = [0, 0, 0]  # clipped, non-finite, total

    def _clip(name, model):
        if model is None:
            return
        params = [p for p in model.parameters() if p.grad is not None]
        if not params:
            return
        ema, n = _clip_state.get(name, (0.0, 0))
        mx = _clip_factor * ema if n >= 20 else float("inf")
        gn = float(torch.nn.utils.clip_grad_norm_(params, mx))
        _clip_count[2] += 1
        if not math.isfinite(gn):
            for p in params:
                p.grad.zero_()
            _clip_count[1] += 1
            return
        if gn > mx:
            _clip_count[0] += 1
        g = min(gn, mx)
        _clip_state[name] = (g if n == 0 else 0.98 * ema + 0.02 * g, n + 1)

    if dist.rank == 0:
        # logger.info(f"gradient clipping: each model's gradient norm capped at {_clip_factor:g} x its running "
        #             f"mean (after 20 steps); non-finite gradients are zeroed")
        from utils.setup_table import add as _st_add, flush as _st_flush
        _st_add("gradient clipping", f"norm capped at {_clip_factor:g} x running mean (after 20 steps)")
        _st_add("non-finite gradients", "zeroed")
        _wl = (cfg.loss.get("well_loss", {}) or {}).get("sources", {}) or {}
        _st_add("well head trained on", f"NVRS states {float(_wl.get('nvrs', 1)):g}, surrogate states "
                                        f"{float(_wl.get('predicted', 0)):g}")
        _st_flush(logger)
    _ep_t0 = [None]  # start time of the current epoch (NORNE_WALL_H)
    for epoch in range(max(1, use_epoch + 1), max_epoch + 1):
        _ep_t0[0] = _time.time()
        if _budget > 0 and _time.time() - _t0 > _budget:
            logger.info(f"time budget reached after epoch {epoch - 1} ({(_time.time() - _t0) / 3600:.2f} h): stopping")
            break
        if "PRESSURE" in output_variables:
            surrogate_pressure.train()
        if "SGAS" in output_variables:
            surrogate_gas.train()
        if "SWAT" in output_variables:
            surrogate_saturation.train()
        if "SOIL" in output_variables:
            surrogate_oil.train()
        surrogate_peacemann.train()
        with LaunchLogger(
            "train",
            epoch=epoch,
            num_mini_batch=len(labelled_loader_train),
            epoch_alert_freq=1,
        ) as log:
            total_losst = 0
            num_batchest = 0
            total_losspt = 0
            total_losswt = 0
            total_lossot = 0
            total_lossgt = 0
            total_losspet = 0
            total_nw = 0.0
            total_fg = 0.0
            d3, d4, d6, d7 = 0, 0, 0, 0
            for data, datape in zip(labelled_loader_train, labelled_loader_trainp, strict=False):
                if "PRESSURE" in output_variables:
                    optimizer_pressure.zero_grad()
                if "SGAS" in output_variables:
                    optimizer_gas.zero_grad()
                if "SWAT" in output_variables:
                    optimizer_saturation.zero_grad()
                if "SOIL" in output_variables:
                    optimizer_oil.zero_grad()
                optimizer_peacemann.zero_grad()
                inputin = {key: data[key] for key in input_keys}
                inputin_p = {key: datape[key] for key in input_keys_peacemann}
                TARGETS = {}
                if "PRESSURE" in output_variables:
                    target_pressure = {key: data[key] for key in output_keys_pressure}
                    TARGETS["PRESSURE"] = target_pressure
                if "SGAS" in output_variables:
                    target_gas = {key: data[key] for key in output_keys_gas}
                    TARGETS["GAS"] = target_gas
                if "SWAT" in output_variables:
                    target_saturation = {
                        key: data[key] for key in output_keys_saturation
                    }
                    TARGETS["SATURATION"] = target_saturation
                if "SOIL" in output_variables:
                    target_oil = {key: data[key] for key in output_keys_oil}
                    TARGETS["OIL"] = target_oil
                target_peacemann = {key: datape[key] for key in output_keys_peacemann}
                TARGETS["PEACEMANN"] = target_peacemann
                loss = training_step(
                    composite_model,
                    inputin,
                    inputin_p,
                    TARGETS,
                    cfg,
                    dist.device,
                    input_keys,
                    output_keys_saturation,
                    steppi,
                    output_variables,
                    training_step_metrics,
                    neededM,
                    neededMx,
                    epoch,
                    physics,
                    norm,
                )
                if "PRESSURE" in output_variables:
                    _clip("pressure", surrogate_pressure)
                if "SWAT" in output_variables:
                    _clip("saturation", surrogate_saturation)
                if "SOIL" in output_variables:
                    _clip("oil", surrogate_oil)
                if "SGAS" in output_variables:
                    _clip("gas", surrogate_gas)
                _clip("peacemann", surrogate_peacemann)
                if "PRESSURE" in output_variables:
                    total_losspt += training_step_metrics.get("pressure_loss", 0.0)
                    optimizer_pressure.step()
                if "SWAT" in output_variables:
                    total_losswt += training_step_metrics.get("water_loss", 0.0)
                    optimizer_saturation.step()
                if "SOIL" in output_variables:
                    total_lossot += training_step_metrics.get("oil_loss", 0.0)
                    optimizer_oil.step()
                if "SGAS" in output_variables:
                    total_lossgt += training_step_metrics.get("gas_loss", 0.0)
                    optimizer_gas.step()
                total_losspet += training_step_metrics.get("peacemann_loss", 0.0)
                total_nw += training_step_metrics.get("near_well_loss", 0.0)
                total_fg += training_step_metrics.get("front_grad_loss", 0.0)
                optimizer_peacemann.step()
                num_batchest += 1
                if cfg.custom.fno_type == "PINO":
                    d3 += training_step_metrics.get("pressured", 0.0)
                    d4 += training_step_metrics.get("saturationd", 0.0)
                    d6 += training_step_metrics.get("gasd", 0.0)
                    d7 += training_step_metrics.get("peacemanned", 0.0)
                total_losst += loss#.item()
                if "PRESSURE" in output_variables:
                    scheduler_pressure.step()
                if "SWAT" in output_variables:
                    scheduler_saturation.step()
                if "SOIL" in output_variables:
                    scheduler_oil.step()
                if "SGAS" in output_variables:
                    scheduler_gas.step()
                scheduler_peacemann.step()
                if _budget > 0:
                    _f = min(1.0, (_time.time() - _t0) / _budget)
                    for _o, _l in zip(_opts, _lr0):
                        for _g, _lg in zip(_o.param_groups, _l):
                            # from this group's start LR (scaled with the global batch) to lr_final
                            _g["lr"] = _lg * (_lr_end / _lg) ** _f
            loss_train = total_losst / num_batchest
            if "PRESSURE" in output_variables:
                pressure_loss = total_losspt / num_batchest
            if "SWAT" in output_variables:
                water_loss = total_losswt / num_batchest
            if "SOIL" in output_variables:
                oil_loss = total_lossot / num_batchest
            if "SGAS" in output_variables:
                gas_loss = total_lossgt / num_batchest
            peacemann_loss = total_losspet / num_batchest
            if cfg.custom.fno_type == "PINO":
                f_pressure2 = d3 / num_batchest
                f_water2 = d4 / num_batchest
                # loss_pde3 = d5 / num_batchest
                f_gas2 = d6 / num_batchest
                f_peacemann2 = d7 / num_batchest
            current_training_loss = loss_train
            training_loss_history.append(current_training_loss)
            if (epoch % _log_every == 0 or epoch == 1) and dist.rank == 0:
            #if (epoch % max(1, int(0.4 * max_epoch)) == 0 or epoch ==1 or epoch == max_epoch) and dist.rank == 0:
                mlflow.log_metric("training_loss", loss_train, step=epoch)
                if "PRESSURE" in output_variables:
                    mlflow.log_metric(
                        "training_data_pressure_loss", pressure_loss, step=epoch
                    )
                if "SWAT" in output_variables:
                    mlflow.log_metric(
                        "training_data_water_loss", water_loss, step=epoch
                    )
                if "SOIL" in output_variables:
                    mlflow.log_metric("training_data_oil_loss", oil_loss, step=epoch)
                if "SGAS" in output_variables:
                    mlflow.log_metric("training_data_gas_loss", gas_loss, step=epoch)
                mlflow.log_metric(
                    "training_data_peacemann_loss", peacemann_loss, step=epoch
                )
                if cfg.custom.fno_type == "PINO":
                    mlflow.log_metric(
                        "training_physics_pressure_loss", f_pressure2, step=epoch
                    )
                    mlflow.log_metric(
                        "training_physics_water_loss", f_water2, step=epoch
                    )
                    # mlflow.log_metric("training_closed_form_loss", loss_pde3, step=epoch)
                    mlflow.log_metric("training_physics_gas_loss", f_gas2, step=epoch)
                    mlflow.log_metric(
                        "training_physics_peacemann_loss", f_peacemann2, step=epoch
                    )
                logger.debug(f"[MLflow] Logged training metrics for epoch {epoch}")
                log_data = {}
                if "PRESSURE" in output_variables:
                    log_data["training_data_pressure_loss"] = pressure_loss
                if "SWAT" in output_variables:
                    log_data["training_data_water_loss"] = water_loss
                if "SOIL" in output_variables:
                    log_data["training_data_oil_loss"] = oil_loss
                if "SGAS" in output_variables:
                    log_data["training_data_gas_loss"] = gas_loss
                log_data["training_loss"] = loss_train
                log_data["training_data_peacemann_loss"] = peacemann_loss
                if "near_well_loss" in training_step_metrics:
                    log_data["near-well loss"] = total_nw / max(num_batchest, 1)
                    mlflow.log_metric("training_near_well_loss", total_nw / max(num_batchest, 1), step=epoch)
                if "front_grad_loss" in training_step_metrics:
                    log_data["front-gradient loss"] = total_fg / max(num_batchest, 1)
                    mlflow.log_metric("training_front_grad_loss", total_fg / max(num_batchest, 1), step=epoch)
                # model updates clipped this epoch (out of all), and non-finite gradients zeroed
                log_data["grad steps clipped"] = float(_clip_count[0])
                log_data["grad steps non-finite"] = float(_clip_count[1])
                log_data["grad steps total"] = float(_clip_count[2])
                mlflow.log_metric("grad_clipped_steps", _clip_count[0], step=epoch)
                _clip_count[:] = [0, 0, 0]
                if cfg.custom.fno_type == "PINO":
                    log_data.update(
                        {
                            "training_physics_pressure_loss": f_pressure2,
                            "training_physics_water_loss": f_water2,
                            "training_physics_gas_loss": f_gas2,
                            "training_physics_peacemann_loss": f_peacemann2,
                        }
                    )
                # learned loss weights (forward/learned_weights.py): lambda per term, next to the losses
                from forward.learned_weights import LW as _LW
                _lam = {f"lambda_{k}": v for k, v in sorted(_LW.summary().items())}
                log_data.update(_lam)
                # epoch-mean unweighted loss of each term, shown next to its lambda in the epoch table
                _tl = {f"termloss_{k}": v for k, v in sorted(_LW.epoch_losses().items())}
                log_data.update(_tl)
                # data loss of each well-model output block (cfg.loss.well_loss.outputs)
                from forward.learned_weights import WELL_BLOCKS as _WB
                _wb = {f"training_data_well_{k}_loss": v for k, v in _WB.pop("train").items()}
                log_data.update(_wb); _tl = {**_tl, **_wb}
                for _k, _v in {**_lam, **_tl}.items():
                    mlflow.log_metric(_k, _v, step=epoch)
                from forward.learned_weights import prof_report as _prof_report
                _pr = _prof_report()
                if _pr:
                    logger.info(_pr)
                log.log_epoch(log_data)
                if training_loss < current_training_loss:
                    log.log_epoch(
                        {
                            "Loss increased by": abs(
                                training_loss - current_training_loss
                            )
                        }
                    )
                elif training_loss > current_training_loss:
                    log.log_epoch(
                        {
                            "Loss decreased by ": abs(
                                training_loss - current_training_loss
                            )
                        }
                    )
                else:
                    log.log_epoch({"No change in loss ": 0})
                log.log_epoch(
                    {
                        "Learning Rate - pressure": optimizer_pressure.param_groups[0][
                            "lr"
                        ],
                        "Learning Rate - saturation": optimizer_saturation.param_groups[
                            0
                        ]["lr"],
                        "Learning Rate - peacemann": optimizer_peacemann.param_groups[
                            0
                        ]["lr"],
                    }
                )
        if dist.rank == 0:
            with LaunchLogger("validation", epoch=epoch) as log:
                total_loss = 0
                num_batches = 0
                total_lossp = 0
                total_lossw = 0
                total_losso = 0
                total_lossg = 0
                total_losspe = 0
                for data, datape in zip(labelled_loader_testt, labelled_loader_testtp, strict=False):
                    inputin = {key: data[key] for key in input_keys}
                    inputin_p = {key: datape[key] for key in input_keys_peacemann}
                    TARGETS = {}
                    if "PRESSURE" in output_variables:
                        target_pressure = {
                            key: data[key] for key in output_keys_pressure
                        }
                        TARGETS["PRESSURE"] = target_pressure
                    if "SGAS" in output_variables:
                        target_gas = {key: data[key] for key in output_keys_gas}
                        TARGETS["GAS"] = target_gas
                    if "SWAT" in output_variables:
                        target_saturation = {
                            key: data[key] for key in output_keys_saturation
                        }
                        TARGETS["SATURATION"] = target_saturation
                    if "SOIL" in output_variables:
                        target_oil = {key: data[key] for key in output_keys_oil}
                        TARGETS["OIL"] = target_oil
                    target_peacemann = {
                        key: datape[key] for key in output_keys_peacemann
                    }
                    TARGETS["PEACEMANN"] = target_peacemann
                    batch_loss = validation_step(
                        composite_model,
                        inputin,
                        inputin_p,
                        TARGETS,
                        cfg,
                        dist.device,
                        input_keys,
                        output_keys_saturation,
                        steppi,
                        output_variables,
                        neededM,
                        neededMxt,
                        val_step_metrics,
                        physics,
                        norm,
                    )
                    total_loss += batch_loss.item()
                    if "PRESSURE" in output_variables:
                        total_lossp += val_step_metrics.get("pressure_loss", 0.0)
                    if "SWAT" in output_variables:
                        total_lossw += val_step_metrics.get("water_loss", 0.0)
                    if "SOIL" in output_variables:
                        total_losso += val_step_metrics.get("oil_loss", 0.0)
                    if "SGAS" in output_variables:
                        total_lossg += val_step_metrics.get("gas_loss", 0.0)
                    total_losspe += val_step_metrics.get("peacemann_loss", 0.0)
                    num_batches += 1
                loss_test = total_loss / num_batches
                if "PRESSURE" in output_variables:
                    pressure_loss = total_lossp / num_batches
                if "SWAT" in output_variables:
                    water_loss = total_lossw / num_batches
                if "SOIL" in output_variables:
                    oil_loss = total_losso / num_batches
                if "SGAS" in output_variables:
                    gas_loss = total_lossg / num_batches
                peacemann_loss = total_losspe / num_batches
                current_validation_loss = loss_test
                validation_loss_history.append(current_validation_loss)
                if epoch % _log_every == 0 or epoch == 1 or epoch == max_epoch:
                    mlflow.log_metric("Validation_loss", loss_test, step=epoch)
                    if "PRESSURE" in output_variables:
                        mlflow.log_metric(
                            "Validation_data_pressure_loss", pressure_loss, step=epoch
                        )
                    if "SWAT" in output_variables:
                        mlflow.log_metric(
                            "Validation_data_water_loss", water_loss, step=epoch
                        )
                    if "SOIL" in output_variables:
                        mlflow.log_metric(
                            "Validation_data_oil_loss", oil_loss, step=epoch
                        )
                    if "SGAS" in output_variables:
                        mlflow.log_metric(
                            "Validation_data_gas_loss", gas_loss, step=epoch
                        )
                    mlflow.log_metric(
                        "Validation_data_peacemann_loss", peacemann_loss, step=epoch
                    )
                    logger.debug(f"[MLflow] Logged validation metrics for epoch {epoch}")
                    validation_log_data = {}
                    if "PRESSURE" in output_variables:
                        validation_log_data["Validation_data_pressure_loss"] = (
                            pressure_loss
                        )
                    if "SWAT" in output_variables:
                        validation_log_data["Validation_data_water_loss"] = water_loss
                    if "SOIL" in output_variables:
                        validation_log_data["Validation_data_oil_loss"] = oil_loss
                    if "SGAS" in output_variables:
                        validation_log_data["Validation_data_gas_loss"] = gas_loss
                    validation_log_data["Validation_loss"] = loss_test
                    validation_log_data["Validation_data_peacemann_loss"] = (
                        peacemann_loss
                    )
                    from forward.learned_weights import WELL_BLOCKS as _WB
                    for _k, _v in _WB.pop("validation").items():
                        validation_log_data[f"Validation_data_well_{_k}_loss"] = _v
                    log.log_epoch(validation_log_data)
                    if validation_loss < current_validation_loss:
                        log.log_epoch(
                            {
                                "Test loss increased by ": abs(
                                    validation_loss - current_validation_loss
                                )
                            }
                        )
                    elif validation_loss > current_validation_loss:
                        log.log_epoch(
                            {
                                "Test loss decreased by": abs(
                                    validation_loss - current_validation_loss
                                )
                            }
                        )
                    else:
                        log.log_epoch({"No change in loss": 0})
                training_loss = current_training_loss
                validation_loss = current_validation_loss
                # if epoch == 1:
                    # best_cost = training_loss
                # else:
                    # pass
                forward_model_log = {}
                if _combined:
                    _train_score = _eval_loss(labelled_loader_trainev, labelled_loader_trainevp)
                    _epoch_cost = 0.5 * (_train_score + current_validation_loss)
                    mlflow.log_metric("training_runs_score", _train_score, step=epoch)
                    mlflow.log_metric("selection_score", _epoch_cost, step=epoch)
                else:
                    _epoch_cost = current_training_loss
                if best_cost > _epoch_cost:
                    forward_model_log["model saved"] = 1
                    forward_model_log["current_best_cost"] = best_cost
                    forward_model_log["current_epoch_cost"] = _epoch_cost
                    best_cost = _epoch_cost
                    if _combined:  # shown in the validation block (forward/epoch_log_format.py)
                        forward_model_log["selection: training runs"] = _train_score
                        forward_model_log["selection: held-out runs"] = current_validation_loss
                    del (
                        best_pressure,
                        best_saturation,
                        best_gas,
                        best_peacemann,
                        best_oil,
                    )
                    best_pressure = copy.deepcopy(surrogate_pressure)
                    best_gas = copy.deepcopy(surrogate_gas)
                    best_peacemann = copy.deepcopy(surrogate_peacemann)
                    best_saturation = copy.deepcopy(surrogate_saturation)
                    best_oil = copy.deepcopy(surrogate_oil)
                else:
                    forward_model_log["model NOT saved"] = 0
                    forward_model_log["current_best_cost"] = best_cost
                    forward_model_log["current_epoch_cost"] = _epoch_cost
                log.log_epoch(forward_model_log)
                # early stopping: the best score now against the best score PATIENCE epochs ago
                _best_hist.append(best_cost)
                if _combined and _patience > 0 and len(_best_hist) > _patience:
                    _ref = _best_hist[-1 - _patience]
                    if math.isfinite(_ref) and best_cost > (1.0 - _min_delta) * _ref:
                        logger.info(f"early stopping at epoch {epoch}: best score {best_cost:.4e} improved "
                                    f"{(1.0 - best_cost / _ref) * 100:.2f} % over the last {_patience} epochs "
                                    f"(< {_min_delta * 100:g} %)")
                        _stop_flag.fill_(1.0)
        # NORNE_WALL_H (cluster sessions with a wall-clock limit, e.g. 4 h on GB200): when the next epoch
        # would not fit before the limit, save a checkpoint now and stop; a rerun resumes from it.
        # Unlike NORNE_TIME_BUDGET_H the learning-rate schedule is left alone (rank 0 decides for all).
        _wall = float(os.environ.get("NORNE_WALL_H", 0) or 0) * 3600.0
        _wall_flag = torch.zeros(1, device=dist.device)
        if _wall > 0 and dist.rank == 0:
            _ep_dt = _time.time() - _ep_t0[0] if _ep_t0[0] else 0.0
            if _time.time() - _t0 + 1.2 * _ep_dt > _wall:
                _wall_flag.fill_(1.0)
        if (
            torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            torch.distributed.barrier()
            torch.distributed.broadcast(_stop_flag, 0)  # rank 0 decides early stopping for all ranks
            torch.distributed.broadcast(_wall_flag, 0)
            # the two GPUs learn the loss weights on their own halves of the batch; average them
            # once per epoch so both train on one set of weights
            from forward.learned_weights import LW as _LWs
            _LWs.sync()
        _early_stop = bool(_stop_flag.item() > 0)
        #if (epoch % 500 == 0 or epoch == 1) and dist.rank == 0:
        # ~9 GB per save (4 heads + Adam states + best copies) through WSL's /mnt/g: every
        # NORNE_CKPT_EVERY epochs, the last epoch, the epoch the time budget runs out and the
        # early-stopping epoch
        _wall_stop = bool(_wall_flag.item() > 0)
        # _last = epoch == max_epoch or _early_stop or (_budget > 0 and _time.time() - _t0 > _budget)
        _last = epoch == max_epoch or _early_stop or _wall_stop or (_budget > 0 and _time.time() - _t0 > _budget)
        if (epoch % _ckpt_every == 0 or epoch == 1 or _last) and dist.rank == 0:
            logger.info(f"Saving all models at epoch {epoch}...")
            if cfg.custom.model_type == "FNO":
                if "PRESSURE" in output_variables:
                    if cfg.custom.fno_type == "PINO":
                        save_model_to_buffer(
                            best_pressure,
                            "../MODELS/PINO/checkpoints_pressure/pino_pressure_forward_model.pth",
                        )
                    else:
                        save_model_to_buffer(
                            best_pressure,
                            "../MODELS/FNO/checkpoints_pressure/fno_pressure_forward_model.pth",
                        )
                if "SGAS" in output_variables:
                    if cfg.custom.fno_type == "PINO":
                        save_model_to_buffer(
                            best_gas,
                            "../MODELS/PINO/checkpoints_gas/pino_gas_forward_model.pth",
                        )
                    else:
                        save_model_to_buffer(
                            best_gas,
                            "../MODELS/FNO/checkpoints_gas/fno_gas_forward_model.pth",
                        )
                if "SWAT" in output_variables:
                    if cfg.custom.fno_type == "PINO":
                        save_model_to_buffer(
                            best_saturation,
                            "../MODELS/PINO/checkpoints_saturation/pino_saturation_forward_model.pth",
                        )
                    else:
                        save_model_to_buffer(
                            best_saturation,
                            "../MODELS/FNO/checkpoints_saturation/fno_saturation_forward_model.pth",
                        )
                if "SOIL" in output_variables:
                    if cfg.custom.fno_type == "PINO":
                        save_model_to_buffer(
                            best_oil,
                            "../MODELS/PINO/checkpoints_oil/pino_oil_forward_model.pth",
                        )
                    else:
                        save_model_to_buffer(
                            best_oil,
                            "../MODELS/FNO/checkpoints_oil/fno_oil_forward_model.pth",
                        )
                if cfg.custom.fno_type == "PINO":
                    save_model_to_buffer(
                        best_peacemann,
                        "../MODELS/PINO/checkpoints_peacemann/pino_peacemann_forward_model.pth",
                    )
                else:
                    save_model_to_buffer(
                        best_peacemann,
                        "../MODELS/FNO/checkpoints_peacemann/fno_peacemann_forward_model.pth",
                    )
                if cfg.custom.fno_type == "FNO":
                    if "PRESSURE" in output_variables:
                        torch.save(
                            {
                                "surrogate_state_dict": surrogate_pressure.state_dict(),
                                "optimizer_state_dict": optimizer_pressure.state_dict(),
                                "scheduler_state_dict": scheduler_pressure.state_dict(),
                                "epoch": epoch,  
                            },
                            "../MODELS/FNO/checkpoints_pressure/checkpoint.pth",
                        )  
                    if "SGAS" in output_variables:
                        torch.save(
                            {
                                "surrogate_state_dict": surrogate_gas.state_dict(),
                                "optimizer_state_dict": optimizer_gas.state_dict(),
                                "scheduler_state_dict": scheduler_gas.state_dict(),
                                "epoch": epoch,  
                            },
                            "../MODELS/FNO/checkpoints_gas/checkpoint.pth",
                        )  
                    if "SWAT" in output_variables:
                        torch.save(
                            {
                                "surrogate_state_dict": surrogate_saturation.state_dict(),
                                "optimizer_state_dict": optimizer_saturation.state_dict(),
                                "scheduler_state_dict": scheduler_saturation.state_dict(),
                                "epoch": epoch,  
                            },
                            "../MODELS/FNO/checkpoints_saturation/checkpoint.pth",
                        )  
                    if "SOIL" in output_variables:
                        torch.save(
                            {
                                "surrogate_state_dict": surrogate_oil.state_dict(),
                                "optimizer_state_dict": optimizer_oil.state_dict(),
                                "scheduler_state_dict": scheduler_oil.state_dict(),
                                "epoch": epoch,  
                            },
                            "../MODELS/FNO/checkpoints_oil/checkpoint.pth",
                        )  
                    torch.save(
                        {
                            "surrogate_state_dict": surrogate_peacemann.state_dict(),
                            "optimizer_state_dict": optimizer_peacemann.state_dict(),
                            "scheduler_state_dict": scheduler_peacemann.state_dict(),
                            "epoch": epoch,  
                        },
                        "../MODELS/FNO/checkpoints_peacemann/checkpoint.pth",
                    )  
                else:
                    if "PRESSURE" in output_variables:
                        torch.save(
                            {
                                "surrogate_state_dict": surrogate_pressure.state_dict(),
                                "optimizer_state_dict": optimizer_pressure.state_dict(),
                                "scheduler_state_dict": scheduler_pressure.state_dict(),
                                "epoch": epoch,  
                            },
                            "../MODELS/PINO/checkpoints_pressure/checkpoint.pth",
                        )  
                    if "SGAS" in output_variables:
                        torch.save(
                            {
                                "surrogate_state_dict": surrogate_gas.state_dict(),
                                "optimizer_state_dict": optimizer_gas.state_dict(),
                                "scheduler_state_dict": scheduler_gas.state_dict(),
                                "epoch": epoch,  
                            },
                            "../MODELS/PINO/checkpoints_gas/checkpoint.pth",
                        )  
                    if "SWAT" in output_variables:
                        torch.save(
                            {
                                "surrogate_state_dict": surrogate_saturation.state_dict(),
                                "optimizer_state_dict": optimizer_saturation.state_dict(),
                                "scheduler_state_dict": scheduler_saturation.state_dict(),
                                "epoch": epoch,  
                            },
                            "../MODELS/PINO/checkpoints_saturation/checkpoint.pth",
                        )  
                    if "SOIL" in output_variables:
                        torch.save(
                            {
                                "surrogate_state_dict": surrogate_oil.state_dict(),
                                "optimizer_state_dict": optimizer_oil.state_dict(),
                                "scheduler_state_dict": scheduler_oil.state_dict(),
                                "epoch": epoch, 
                            },
                            "../MODELS/PINO/checkpoints_oil/checkpoint.pth",
                        ) 
                    torch.save(
                        {
                            "surrogate_state_dict": surrogate_peacemann.state_dict(),
                            "optimizer_state_dict": optimizer_peacemann.state_dict(),
                            "scheduler_state_dict": scheduler_peacemann.state_dict(),
                            "epoch": epoch, 
                        },
                        "../MODELS/PINO/checkpoints_peacemann/checkpoint.pth",
                    )
            else:
                if "PRESSURE" in output_variables:
                    if cfg.custom.fno_type == "PINO":
                        save_model_to_buffer(
                            best_pressure,
                            "../MODELS/PI-TRANSOLVER/checkpoints_pressure/pi-transolver_pressure_forward_model.pth",
                        )
                    else:
                        save_model_to_buffer(
                            best_pressure,
                            "../MODELS/TRANSOLVER/checkpoints_pressure/transolver_pressure_forward_model.pth",
                        )
                if "SGAS" in output_variables:
                    if cfg.custom.fno_type == "PINO":
                        save_model_to_buffer(
                            best_gas,
                            "../MODELS/PI-TRANSOLVER/checkpoints_gas/pi-transolver_gas_forward_model.pth",
                        )
                    else:
                        save_model_to_buffer(
                            best_gas,
                            "../MODELS/TRANSOLVER/checkpoints_gas/transolver_gas_forward_model.pth",
                        )
                if "SWAT" in output_variables:
                    if cfg.custom.fno_type == "PINO":
                        save_model_to_buffer(
                            best_saturation,
                            "../MODELS/PI-TRANSOLVER/checkpoints_saturation/pi-transolver_saturation_forward_model.pth",
                        )
                    else:
                        save_model_to_buffer(
                            best_saturation,
                            "../MODELS/TRANSOLVER/checkpoints_saturation/transolver_saturation_forward_model.pth",
                        )
                if "SOIL" in output_variables:
                    if cfg.custom.fno_type == "PINO":
                        save_model_to_buffer(
                            best_oil,
                            "../MODELS/PI-TRANSOLVER/checkpoints_oil/pi-transolver_oil_forward_model.pth",
                        )
                    else:
                        save_model_to_buffer(
                            best_oil,
                            "../MODELS/TRANSOLVER/checkpoints_oil/transolver_oil_forward_model.pth",
                        )
                if cfg.custom.fno_type == "PINO":
                    save_model_to_buffer(
                        best_peacemann,
                        "../MODELS/PI-TRANSOLVER/checkpoints_peacemann/pi-transolver_peacemann_forward_model.pth",
                    )
                else:
                    save_model_to_buffer(
                        best_peacemann,
                        "../MODELS/TRANSOLVER/checkpoints_peacemann/fno_peacemann_forward_model.pth",
                    )
                if cfg.custom.fno_type == "FNO":
                    if "PRESSURE" in output_variables:
                        torch.save(
                            {
                                "surrogate_state_dict": surrogate_pressure.state_dict(),
                                "optimizer_state_dict": optimizer_pressure.state_dict(),
                                "scheduler_state_dict": scheduler_pressure.state_dict(),
                                "epoch": epoch,
                            },
                            "../MODELS/TRANSOLVER/checkpoints_pressure/checkpoint.pth",
                        ) 
                    if "SGAS" in output_variables:
                        torch.save(
                            {
                                "surrogate_state_dict": surrogate_gas.state_dict(),
                                "optimizer_state_dict": optimizer_gas.state_dict(),
                                "scheduler_state_dict": scheduler_gas.state_dict(),
                                "epoch": epoch, 
                            },
                            "../MODELS/TRANSOLVER/checkpoints_gas/checkpoint.pth",
                        )  
                    if "SWAT" in output_variables:
                        torch.save(
                            {
                                "surrogate_state_dict": surrogate_saturation.state_dict(),
                                "optimizer_state_dict": optimizer_saturation.state_dict(),
                                "scheduler_state_dict": scheduler_saturation.state_dict(),
                                "epoch": epoch,  
                            },
                            "../MODELS/TRANSOLVER/checkpoints_saturation/checkpoint.pth",
                        ) 
                    if "SOIL" in output_variables:
                        torch.save(
                            {
                                "surrogate_state_dict": surrogate_oil.state_dict(),
                                "optimizer_state_dict": optimizer_oil.state_dict(),
                                "scheduler_state_dict": scheduler_oil.state_dict(),
                                "epoch": epoch,  #
                            },
                            "../MODELS/TRANSOLVER/checkpoints_oil/checkpoint.pth",
                        )  
                    torch.save(
                        {
                            "surrogate_state_dict": surrogate_peacemann.state_dict(),
                            "optimizer_state_dict": optimizer_peacemann.state_dict(),
                            "scheduler_state_dict": scheduler_peacemann.state_dict(),
                            "epoch": epoch,  
                        },
                        "../MODELS/TRANSOLVER/checkpoints_peacemann/checkpoint.pth",
                    )  
                else:
                    if "PRESSURE" in output_variables:
                        torch.save(
                            {
                                "surrogate_state_dict": surrogate_pressure.state_dict(),
                                "optimizer_state_dict": optimizer_pressure.state_dict(),
                                "scheduler_state_dict": scheduler_pressure.state_dict(),
                                "epoch": epoch,  
                            },
                            "../MODELS/PI-TRANSOLVER/checkpoints_pressure/checkpoint.pth",
                        )  
                    if "SGAS" in output_variables:
                        torch.save(
                            {
                                "surrogate_state_dict": surrogate_gas.state_dict(),
                                "optimizer_state_dict": optimizer_gas.state_dict(),
                                "scheduler_state_dict": scheduler_gas.state_dict(),
                                "epoch": epoch, 
                            },
                            "../MODELS/PI-TRANSOLVER/checkpoints_gas/checkpoint.pth",
                        )  
                    if "SWAT" in output_variables:
                        torch.save(
                            {
                                "surrogate_state_dict": surrogate_saturation.state_dict(),
                                "optimizer_state_dict": optimizer_saturation.state_dict(),
                                "scheduler_state_dict": scheduler_saturation.state_dict(),
                                "epoch": epoch, 
                            },
                            "../MODELS/PI-TRANSOLVER/checkpoints_saturation/checkpoint.pth",
                        )
                    if "SOIL" in output_variables:
                        torch.save(
                            {
                                "surrogate_state_dict": surrogate_oil.state_dict(),
                                "optimizer_state_dict": optimizer_oil.state_dict(),
                                "scheduler_state_dict": scheduler_oil.state_dict(),
                                "epoch": epoch,  
                            },
                            "../MODELS/PI-TRANSOLVER/checkpoints_oil/checkpoint.pth",
                        )  
                    torch.save(
                        {
                            "surrogate_state_dict": surrogate_peacemann.state_dict(),
                            "optimizer_state_dict": optimizer_peacemann.state_dict(),
                            "scheduler_state_dict": scheduler_peacemann.state_dict(),
                            "epoch": epoch,  
                        },
                        "../MODELS/PI-TRANSOLVER/checkpoints_peacemann/checkpoint.pth",
                    )
        if _early_stop:
            if dist.rank == 0:
                logger.info(f"training stopped early at epoch {epoch}; best model saved")
            break
        if _wall_stop:
            if dist.rank == 0:
                logger.info(f"wall-clock limit (NORNE_WALL_H={os.environ.get('NORNE_WALL_H')}) reached after epoch "
                            f"{epoch}: checkpoint saved, run the same command again to resume")
            break
