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
                    SEQUENTIAL MISC OPERATIONS
=====================================================================

This module provides sequential processing utilities for reservoir simulation
forward modeling. It includes functions for data loading, dataset creation,
and distributed training setup for sequential processing.

Key Features:
- Sequential data loading and processing
- Distributed training setup
- Dataset creation and management
- GPU detection and configuration

Usage:
    from forward.utils.sequential.seq_misc_operation_1 import (
        load_and_setup_training_data,
        create_dataset,
        setup_distributed_training
    )

@Author : Clement Etienam
"""

# Standard Library
import os
import sys
import pickle
import logging
import warnings
import gzip
import gc
import math

# Third-party Libraries
import numpy as np
from cpuinfo import get_cpu_info

# Torch & PhysicsNeMo
import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel
from hydra.utils import to_absolute_path

# MLFlow & Logging
try:  # optional: only watches the models when a wandb run is active
    import wandb
except ImportError:
    wandb = None

# Local Modules
from utils.model_utils import create_pressure_model, create_state_model  # FNO or U-FNO per head (arch.json)
from forward.machine_extract import (
    create_fno_model,
    create_transolver_model,
    CompositeModel,
    CompositeOptimizer,
)
from forward.gradients_extract import (
    clip_and_convert_to_float32,
    clip_and_convert_to_float3,
    replace_nans_and_infs,
    Labelledset,
)
from utils.io_utils import is_available


def setup_logging() -> logging.Logger:
    """Configure and return the main logger with green INFO console output."""
    logger = logging.getLogger("forward problem")
    logger.propagate = False  # own handlers: no second copy via hydra's root logger
    logger.setLevel(logging.INFO)
    logger.handlers.clear()  # avoid duplicate handlers on re-entry

    formatter = logging.Formatter(" %(asctime)s - %(levelname)s - %(message)s")

    # File handler — plain, no colors (keeps log file clean)
    f_handler = logging.FileHandler(filename="read_vectors.log", mode="w")
    f_handler.setFormatter(formatter)
    logger.addHandler(f_handler)

    # Console handler — colored
    class _ColorFormatter(logging.Formatter):
        COLORS = {
            logging.DEBUG:    "\033[0;36m",  # cyan
            logging.INFO:     "\033[0;32m",  # green
            logging.WARNING:  "\033[1;33m",  # yellow
            logging.ERROR:    "\033[0;31m",  # red
            logging.CRITICAL: "\033[1;31m",  # bold red
        }
        RESET = "\033[0m"
        def format(self, record):
            msg = super().format(record)
            if sys.stdout.isatty():
                color = self.COLORS.get(record.levelno, "")
                return f"{color}{msg}{self.RESET}"
            return msg

    c_handler = logging.StreamHandler(sys.stdout)
    c_handler.setFormatter(_ColorFormatter(" %(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(c_handler)

    return logger


# Initialize environment
gpu_available = is_available()
use_gpu = 0 if gpu_available else 1

# Display CPU Info
logger = setup_logging()
from utils.array_utils import log_system_info
log_system_info(logger)

# Suppress Warnings
warnings.filterwarnings("ignore")


def create_param_groupss(model, weight_decay):
    """Create parameter groups for AdamW with selective weight decay.

    Splits parameters into decayed and non-decayed sets following best
    practices: biases, norm statistics, and embeddings are excluded from
    weight decay; higher-dimensional weights are decayed.

    Parameters
    ----------
    model : torch.nn.Module
        Model whose parameters will be grouped.
    weight_decay : float
        Weight decay value to apply to decayed parameters.

    Returns
    -------
    list[dict]
        Parameter groups compatible with AdamW optimizers.
    """
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # Parameters that should NOT have weight decay:
        # - 1D parameters (biases, etc.)
        # - Normalization layers (batch norm, layer norm, etc.)
        # - Embedding layers
        if (
            param.ndim < 2
            or "bias" in name.lower()
            or "norm" in name.lower()
            or "bn" in name.lower()
            or "ln" in name.lower()
            or "embed" in name.lower()
        ):
            no_decay.append(param)
        else:
            decay.append(param)

    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]

def load_model_checkpoint(path, model, optimizer=None, scheduler=None, device="cuda"):
    """
    Load model, optimizer and scheduler from a checkpoint.pth file.
    Returns the saved epoch number, or 0 if the file does not exist.
    """
    if not os.path.exists(path):
        logger.info(f"No checkpoint found at {path} — starting from scratch")
        return 0

    ckpt = torch.load(path, map_location=device)

    # Handle all key naming conventions used across the save calls:
    # "surrogate_state_dict", "surrogate_oil_state_dict",
    # "surrogate_peacemann_wopr_state_dict", etc.
    model_key = next(
        (k for k in ckpt
         if "state_dict" in k
         and "optim" not in k
         and "sched" not in k),
        None,
    )
    if model_key is None:
        raise KeyError(
            f"No model state_dict found in checkpoint at {path}. "
            f"Available keys: {list(ckpt.keys())}"
        )
    # model.load_state_dict(ckpt[model_key])
    # a checkpoint saved under DDP has "module." keys and one saved on one GPU has none: match the model
    # being resumed, so a run can move between --gpus 1 and --gpus N across sessions
    _sd = ckpt[model_key]
    _want = any(k.startswith("module.") for k in model.state_dict())
    _have = any(k.startswith("module.") for k in _sd)
    if _have and not _want:
        _sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in _sd.items()}
    elif _want and not _have:
        _sd = {"module." + k: v for k, v in _sd.items()}
    model.load_state_dict(_sd)

    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    epoch = int(np.asarray(ckpt.get("epoch", 0)).flat[0])
    logger.info(f"  [OK] Loaded checkpoint: {path}  (epoch {epoch})")
    return epoch

def load_and_setup_training_data(
    # Configuration
    input_variables,
    output_variables,
    cfg,
    dist,
    # Model parameters
    N_ens,
    nx,
    ny,
    nz,
    steppi,
    maxP,
    # Well configuration
    N_pr,
    lenwels,
    # Additional parameters
    effective_i,
):
    """Prepare datasets, dataloaders, models, and optimizers for training.

    Loads sequential training/test data, cleans and normalizes arrays,
    materializes input/output tensors per variable, sets up distributed
    samplers and data loaders, creates required FNO/PINO models (including
    the Peaceman mapping), optionally wraps them with DDP, configures
    optimizers and LR schedulers, restores from checkpoints when available,
    and returns a dictionary bundling all training artifacts.

    See the batch counterpart for a similar API; this function differs mainly
    in tensor layout/time-handling to suit sequential processing.

    Returns
    -------
    dict
        Aggregated training setup including tensors, dataloaders, models,
        optimizers, schedulers, I/O keys, and helper tensors (e.g., dt, flows).
    """
    device = dist.device
    # Ranks load one after another: each rank's host-memory peak while unpacking the pickles is
    # several times its final footprint (a 200-member Norne set reached ~31 GB per rank), so
    # concurrent loading under DDP exhausts host RAM.  Rank r waits for a flag file written by
    # rank r-1 once its data are on its GPU.  A file flag, not a collective barrier, so a long
    # load cannot trip the NCCL watchdog timeout.
    _stagger = dist.world_size > 1
    _run_id = os.environ.get("TORCHELASTIC_RUN_ID", os.environ.get("MASTER_PORT", "run"))
    _flag = lambda r: os.path.join(  # noqa: E731
        os.environ.get("TMPDIR", "/tmp"), f"norne_load_{_run_id}_rank{r}.done"
    )
    if _stagger and dist.rank > 0:
        import time as _time

        _t0 = _time.time()
        while not os.path.exists(_flag(dist.rank - 1)):
            _time.sleep(2.0)
        logger.debug(
            f"Rank {dist.rank}: rank {dist.rank - 1} finished loading after "
            f"{_time.time() - _t0:.0f} s; loading now"
        )
    if dist.rank == 0:
        logger.info("")
        logger.info("Loading labelled training data")
    with gzip.open(to_absolute_path("../data/data_train.pkl.gz"), "rb") as f2:
        mat = pickle.load(f2)
    X_data1 = mat
    from utils.array_utils import log_data_check; log_data_check(X_data1, logger, "data_train.pkl.gz")
    for key in X_data1:
        X_data1[key][np.isnan(X_data1[key])] = 0.0
        X_data1[key][np.isinf(X_data1[key])] = 0.0
        X_data1[key] = clip_and_convert_to_float32(X_data1[key])
    unique_times = np.unique(X_data1["Time"])
    logger.info(f"  report times ({len(unique_times)} steps, days): " + ", ".join(f"{t:g}" for t in unique_times))
    # time_values = np.array(
    #     [8.0, 252.0, 475.0, 637.0, 846.0, 1039.0, 1334.0, 1576.0, 1851.0, 2105.0]
    # )
    # 2026-12-14: the days of the labelled report steps themselves (data_train.pkl.gz "Time", written by
    # extract_data.py at conversions.mat's steppi_indices).  The hard-coded days above were the old steps
    # 1..164 (to day 2105): with the new steps (1, 247 and 8 random) the time and dT inputs of training no
    # longer matched the labels nor what inference feeds (the real report days / maxT).
    time_values = np.asarray(unique_times, dtype=np.float64)
    if len(time_values) != steppi:
        raise ValueError(f"data_train.pkl.gz holds {len(time_values)} report days, steppi is {steppi}")
    # guard (user 2026-12-14: never hard-coded again): the days must be the deck's report days at
    # conversions.mat's steppi_indices, the ones inference, the HM and placement feed the networks
    try:
        import scipy.io as _sio
        from utils.well_open_mask import deck_days as _dd
        _si = np.ravel(_sio.loadmat(to_absolute_path("../data/conversions.mat"))["steppi_indices"]).astype(int)
        _deck = _dd(to_absolute_path(os.path.join(cfg.custom.file_location, os.path.basename(cfg.custom.DECK))))
        _want = np.asarray(_deck)[_si - 1]
    except Exception as _e:  # no deck or conversions.mat: nothing to compare against
        _want = None
        logger.info(f"  report-day check skipped ({_e})")
    if _want is not None and (len(_want) != len(time_values) or np.abs(_want - time_values).max() > 0.5):
        raise ValueError(f"training report days {time_values.tolist()} differ from the deck's days at "
                         f"steppi_indices {_want.tolist()}: relabel (extract_data.py) or fix conversions.mat")
    logger.info(f"  time inputs: report days {', '.join(f'{v:g}' for v in time_values)} (from the data, checked "
                f"against the deck), maxT {time_values.max():g}")

    # Compute safe normalizers
    def _safe_max(arr, default=1.0):
        """Return the finite positive maximum of an array, or a fallback default.

        Parameters
        ----------
        arr : array-like or scalar
            Array from which to compute the maximum; NaNs are ignored.
        default : float, optional
            Fallback value returned when the maximum is non-finite, zero, or an
            exception is raised (default 1.0).

        Returns
        -------
        float
            Positive finite maximum of ``arr``, or ``default`` if unavailable.
        """
        try:
            m = float(np.nanmax(arr))
            return m if m and np.isfinite(m) and m > 0 else default
        except Exception:
            return default

    maxQ = _safe_max(X_data1.get("Q", 1.0))
    maxQw = _safe_max(X_data1.get("Qw", 1.0))
    maxQg = _safe_max(X_data1.get("Qg", 1.0))
    maxT = _safe_max(time_values)
    _pini = np.asarray(X_data1.get("Pini", np.zeros(1)))
    _pini_placeholder = bool(_pini.size > 1 and np.ptp(_pini) == 0.0)
    if _pini_placeholder:
        logging.getLogger(__name__).warning(
            "Pini is a constant placeholder (PROPS.P1); using the first report's "
            "pressure as the initial state. Re-run extract_data.py to store the "
            "restart's initial state."
        )
    if "PERM" in input_variables:
        cPerm = np.zeros((N_ens, 1, nz, nx, ny), dtype=np.float32)  # Permeability
    if "PORO" in input_variables:
        cPhi = np.zeros((N_ens, 1, nz, nx, ny), dtype=np.float32)  # Porosity
    if "PINI" in input_variables:
        cPini = np.zeros((N_ens, 1, nz, nx, ny), dtype=np.float32)  # Initial pressure
    if "SINI" in input_variables:
        cSini = np.zeros(
            (N_ens, 1, nz, nx, ny), dtype=np.float32
        )  # Initial water saturation
    if "FAULT" in input_variables:
        cfault = np.zeros((N_ens, 1, nz, nx, ny), dtype=np.float32)  # Fault
    if "SGINI" in input_variables:
        cSgini = 1e-3 * np.ones(
            (N_ens, 1, nz, nx, ny), dtype=np.float32
        )  # Initial gas saturation
        cSgini = clip_and_convert_to_float3(cSgini)
    if "SOINI" in input_variables:
        cSoini = cfg.custom.PROPS.SO1 * np.ones(
            (N_ens, 1, nz, nx, ny), dtype=np.float32
        )  # Initial gas saturation
        cSoini = clip_and_convert_to_float3(cSoini)
    cQ = np.zeros((N_ens, steppi, nz, nx, ny), dtype=np.float32)
    cQw = np.zeros((N_ens, steppi, nz, nx, ny), dtype=np.float32)
    cQg = np.zeros((N_ens, steppi, nz, nx, ny), dtype=np.float32)
    cQo = np.zeros((N_ens, steppi, nz, nx, ny), dtype=np.float32)
    cTime = np.zeros((N_ens, steppi, nz, nx, ny), dtype=np.float32)
    cactnum = np.zeros((1, 1, nz, nx, ny), dtype=np.float32)
    if "PRESSURE" in output_variables:
        cPress = np.zeros((N_ens, steppi, nz, nx, ny), dtype=np.float32)  # Pressure
    if "SWAT" in output_variables:
        cSat = np.zeros(
            (N_ens, steppi, nz, nx, ny), dtype=np.float32
        )  # Water saturation
    if "SGAS" in output_variables:
        cSatg = np.zeros(
            (N_ens, steppi, nz, nx, ny), dtype=np.float32
        )  # gas saturation
    if "SOIL" in output_variables:
        cSato = np.zeros(
            (N_ens, steppi, nz, nx, ny), dtype=np.float32
        )  # oil saturation
    # Producer completions carry only a -1 flag (no per-cell rate); remember them
    # before the clip so the physics residual can mask them instead of seeing q = 0.
    prod_mask_np = (
        (np.asarray(X_data1["Qo"])[0] < 0).any(axis=0).transpose(2, 0, 1)[None, None]
    ).astype(np.float32)
    X_data1["Q"][X_data1["Q"] <= 0] = 0
    X_data1["Qw"][X_data1["Qw"] <= 0] = 0
    X_data1["Qg"][X_data1["Qg"] <= 0] = 0
    X_data1["Qo"][X_data1["Qo"] <= 0] = 0
    for kk in range(N_ens):
        for mv in range(steppi):
            for i in range(nz):
                X_data1["Q"][kk, mv, :, :, i] = np.where(
                    X_data1["Q"][kk, mv, :, :, i] < 0, 0, X_data1["Q"][kk, mv, :, :, i]
                )
                X_data1["Qw"][kk, mv, :, :, i] = np.where(
                    X_data1["Qw"][kk, mv, :, :, i] < 0,
                    0,
                    X_data1["Qw"][kk, mv, :, :, i],
                )
                X_data1["Qg"][kk, mv, :, :, i] = np.where(
                    X_data1["Qg"][kk, mv, :, :, i] < 0,
                    0,
                    X_data1["Qg"][kk, mv, :, :, i],
                )
                X_data1["Qo"][kk, mv, :, :, i] = np.where(
                    X_data1["Qo"][kk, mv, :, :, i] < 0,
                    0,
                    X_data1["Qo"][kk, mv, :, :, i],
                )
                cQ[kk, mv, i, :, :] = X_data1["Q"][kk, mv, :, :, i]
                cQw[kk, mv, i, :, :] = X_data1["Qw"][kk, mv, :, :, i]
                cQg[kk, mv, i, :, :] = X_data1["Qg"][kk, mv, :, :, i]
                cQo[kk, mv, i, :, :] = X_data1["Qo"][kk, mv, :, :, i]
                cactnum[0, 0, i, :, :] = X_data1["actnum"][0, 0, :, :, i]
            cTime[kk, :, :, :, :] = time_values[mv] * np.ones(
                (steppi, nz, nx, ny), dtype=np.float32
            )
    neededM = {
        "Q": torch.from_numpy(cQ[0:1, :, :, :, :]).to(device, torch.float32),
        "Qw": torch.from_numpy(cQw[0:1, :, :, :, :]).to(device, dtype=torch.float32),
        "Qg": torch.from_numpy(cQg[0:1, :, :, :, :]).to(device, dtype=torch.float32),
        "Qo": torch.from_numpy(cQo[0:1, :, :, :, :]).to(device, dtype=torch.float32),
        "actnum": torch.from_numpy(cactnum[0:1, :, :, :, :]).to(
            device, dtype=torch.float32
        ),
        "Time": torch.from_numpy(cTime[0:1, :, :, :, :]).to(
            device, dtype=torch.float32
        ),
    }
    for key in neededM:
        neededM[key] = replace_nans_and_infs(neededM[key])
    neededM["prod_mask"] = torch.from_numpy(prod_mask_np).to(device, torch.float32)
    cQ = cQ / maxQ
    cQw = cQw / maxQw
    cQg = cQg / maxQg
    Timebefore = np.zeros(steppi)
    Timebefore[1:] = time_values[:-1]
    dT = time_values - Timebefore
    cdT = np.zeros((N_ens, steppi, nz, nx, ny), dtype=np.float32)
    cT = np.zeros((N_ens, steppi, nz, nx, ny), dtype=np.float32)
    Time_in = time_values
    for kk in range(N_ens):
        for tt in range(steppi):
            cdT[kk, tt, :, :, :] = dT[tt] * np.ones((nz, nx, ny), dtype=np.float32)
            cT[kk, tt, :, :, :] = Time_in[tt] * np.ones((nz, nx, ny), dtype=np.float32)
    for kk in range(N_ens):
        for i in range(nz):
            if "permeability" in X_data1:
                cPerm[kk, 0, i, :, :] = clip_and_convert_to_float3(
                    X_data1["permeability"][kk, 0, :, :, i]
                )
            if "Fault" in X_data1:
                cfault[kk, 0, i, :, :] = clip_and_convert_to_float3(
                    X_data1["Fault"][kk, 0, :, :, i]
                )
            if "porosity" in X_data1:
                cPhi[kk, 0, i, :, :] = clip_and_convert_to_float3(
                    X_data1["porosity"][kk, 0, :, :, i]
                )
            if "Pini" in X_data1:
                cPini[kk, 0, i, :, :] = (
                    clip_and_convert_to_float3(X_data1["Pini"][kk, 0, :, :, i])
                )
                if _pini_placeholder and "Pressure" in X_data1:
                    # data extracted before the fix: Pini = PROPS.P1 placeholder
                    # (3000 vs ~270 bar). The first report (t = 8 d) is the closest state.
                    cPini[kk, 0, i, :, :] = X_data1["Pressure"][kk, 0, :, :, i]
            if "Sini" in X_data1:
                cSini[kk, 0, i, :, :] = clip_and_convert_to_float3(
                    X_data1["Sini"][kk, 0, :, :, i]
                )
        for mv in range(steppi):
            for i in range(nz):
                if "Pressure" in X_data1:
                    cPress[kk, mv, i, :, :] = clip_and_convert_to_float3(
                        X_data1["Pressure"][kk, mv, :, :, i]
                    )
                if "Water_saturation" in X_data1:
                    cSat[kk, mv, i, :, :] = clip_and_convert_to_float3(
                        X_data1["Water_saturation"][kk, mv, :, :, i]
                    )
                if "Gas_saturation" in X_data1:
                    cSatg[kk, mv, i, :, :] = clip_and_convert_to_float3(
                        X_data1["Gas_saturation"][kk, mv, :, :, i]
                    )
                if "Oil_saturation" in X_data1:
                    cSato[kk, mv, i, :, :] = clip_and_convert_to_float3(
                        X_data1["Oil_saturation"][kk, mv, :, :, i]
                    )
    active_mask_5d = np.zeros((1, 1, nz, nx, ny), dtype=np.float32)
    for i in range(nz):
        active_mask_5d[:, :, i, :, :] = effective_i[:, :, i]  # Reorder dimensions
    cQ[cQ == 0] = 0.1
    cQw[cQw == 0] = 0.1
    cQg[cQg == 0] = 0.1
    cQo[cQo == 0] = 0.1
    cdT = cdT / maxT
    cT = cT / maxT
    neededMx = {
        "Q": torch.from_numpy(cQ[0:1, :, :, :, :]).to(device, torch.float32),
        "Qw": torch.from_numpy(cQw[0:1, :, :, :, :]).to(device, dtype=torch.float32),
        "Qg": torch.from_numpy(cQg[0:1, :, :, :, :]).to(device, dtype=torch.float32),
        "Qo": torch.from_numpy(cQo[0:1, :, :, :, :]).to(device, dtype=torch.float32),
        "dt": torch.from_numpy(cdT[0:1, :, :, :, :]).to(device, dtype=torch.float32),
    }
    p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15, p16 = [
        [] for _ in range(16)
    ]
    for yy in range(N_ens):
        temp1 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # permeability
        temp2 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # porosity
        temp3 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # Initial pressure
        temp4 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # Initial water sat
        temp5 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # Initial gas sat
        temp6 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # Initial oil sat
        temp7 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # Fault
        temp8 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # QG
        temp9 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # Qw
        temp10 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # dT
        temp11 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # pressure
        temp12 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # water
        temp13 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # gas
        temp14 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # oil
        temp15 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # QG
        temp16 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # Time
        for kk in range(steppi):
            temp1[kk, :, :, :] = cPerm[yy, 0, :, :, :]
            temp2[kk, :, :, :] = cPhi[yy, 0, :, :, :]
            temp7[kk, :, :, :] = cfault[yy, 0, :, :, :]
            temp8[kk, :, :, :] = cQg[yy, kk, :, :, :]
            temp9[kk, :, :, :] = cQw[yy, kk, :, :, :]
            temp10[kk, :, :, :] = cdT[yy, kk, :, :, :]
            temp16[kk, :, :, :] = cT[yy, kk, :, :, :]
            temp11[kk, :, :, :] = cPress[yy, kk, :, :, :]
            temp12[kk, :, :, :] = cSat[yy, kk, :, :, :]
            temp13[kk, :, :, :] = cSatg[yy, kk, :, :, :]
            temp14[kk, :, :, :] = cSato[yy, kk, :, :, :]
            temp15[kk, :, :, :] = cQ[yy, kk, :, :, :]
            if kk == 0:
                temp3[kk, :, :, :] = cPini[yy, 0, :, :, :]
                temp4[kk, :, :, :] = cSini[yy, 0, :, :, :]
                temp5[kk, :, :, :] = cSgini[yy, 0, :, :, :]
                temp6[kk, :, :, :] = cSoini[yy, 0, :, :, :]
            else:
                temp3[kk, :, :, :] = cPress[yy, kk - 1, :, :, :]
                temp4[kk, :, :, :] = cSat[yy, kk - 1, :, :, :]
                temp5[kk, :, :, :] = cSatg[yy, kk - 1, :, :, :]
                temp6[kk, :, :, :] = cSato[yy, kk - 1, :, :, :]
        p1.append(temp1)
        p2.append(temp2)
        p3.append(temp3)
        p4.append(temp4)
        p5.append(temp5)
        p6.append(temp6)
        p7.append(temp7)
        p8.append(temp8)
        p9.append(temp9)
        p10.append(temp10)
        p11.append(temp11)
        p12.append(temp12)
        p13.append(temp13)
        p14.append(temp14)
        p15.append(temp15)
        p16.append(temp16)

    if cfg.custom.unroll=="FALSE":
        cPerm = np.concatenate(p1, axis=0)[:, None, :, :, :]
        cPhi = np.concatenate(p2, axis=0)[:, None, :, :, :]
        cPini = np.concatenate(p3, axis=0)[:, None, :, :, :]
        cSini = np.concatenate(p4, axis=0)[:, None, :, :, :]
        cSgini = np.concatenate(p5, axis=0)[:, None, :, :, :]
        cSoini = np.concatenate(p6, axis=0)[:, None, :, :, :]
        cfault = np.concatenate(p7, axis=0)[:, None, :, :, :]
        cQg = np.concatenate(p8, axis=0)[:, None, :, :, :]
        cQ = np.concatenate(p15, axis=0)[:, None, :, :, :]
        cQw = np.concatenate(p9, axis=0)[:, None, :, :, :]
        cdT = np.concatenate(p10, axis=0)[:, None, :, :, :]
        cT = np.concatenate(p16, axis=0)[:, None, :, :, :]
        cPress = np.concatenate(p11, axis=0)[:, None, :, :, :]
        cSat = np.concatenate(p12, axis=0)[:, None, :, :, :]
        cSatg = np.concatenate(p13, axis=0)[:, None, :, :, :]
        cSato = np.concatenate(p14, axis=0)[:, None, :, :, :]
    else:
        cPerm  = np.stack(p1, axis=0)   # (N_ens, steppi, nz, nx, ny)
        cPhi   = np.stack(p2, axis=0)
        cPini  = np.stack(p3, axis=0)
        cSini  = np.stack(p4, axis=0)
        cSgini = np.stack(p5, axis=0)
        cSoini = np.stack(p6, axis=0)
        cfault = np.stack(p7, axis=0)
        cQg    = np.stack(p8, axis=0)
        cQw    = np.stack(p9, axis=0)
        cdT    = np.stack(p10, axis=0)
        cPress = np.stack(p11, axis=0)
        cSat   = np.stack(p12, axis=0)
        cSatg  = np.stack(p13, axis=0)
        cSato  = np.stack(p14, axis=0)
        cQ     = np.stack(p15, axis=0)
        cT     = np.stack(p16, axis=0)
    data = {}
    if "permeability" in X_data1:
        data["perm"] = cPerm
    if "porosity" in X_data1:
        data["poro"] = cPhi
    if "Pini" in X_data1:
        data["pini"] = cPini
    if "Sini" in X_data1:
        data["sini"] = cSini
    if "SGAS" in output_variables:
        data["sgini"] = cSgini
    if "SOIL" in output_variables:
        data["soini"] = cSoini
    if "Q" in X_data1:
        data["Q"] = cQ
    if "Fault" in X_data1:
        data["fault"] = cfault/100
    if "Qg" in X_data1:
        data["Qg"] = cQg  # [:, 0:1, :, :, :]
    if "Qw" in X_data1:
        data["Qw"] = cQw  # [:, 0:1, :, :, :]
    if "Time" in X_data1:
        data["dt"] = cdT  # [:, 0:1, :, :, :]
        data["t"] = cT  # [:, 0:1, :, :, :]
    if "Pressure" in X_data1:
        data["pressure"] = cPress  # * active_mask_5d
    if "Water_saturation" in X_data1:
        data["water_sat"] = cSat  # * active_mask_5d
    if "Gas_saturation" in X_data1:
        data["gas_sat"] = cSatg  # * active_mask_5d
    if "Oil_saturation" in X_data1:
        data["oil_sat"] = cSato
    # Free the raw pickle and the per-member lists now that `data` holds the stacked arrays;
    # only the key set of X_data1 is consulted from here on.
    _keys_train = list(X_data1)
    del mat, X_data1
    del p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15, p16
    X_data1 = dict.fromkeys(_keys_train)
    gc.collect()
    if dist.rank == 0:
        logger.info("")
        logger.info("Loading labelled training data for peacemann")
    with gzip.open(
        to_absolute_path("../data/data_train_peaceman.pkl.gz"), "rb"
    ) as f:
        mat = pickle.load(f)
    X_data2 = mat
    data2 = X_data2
    data2n = {key: value.transpose(0, 2, 1) for key, value in data2.items()}
    for key in data2n:
        data2n[key][data2n[key] <= 0] = 0
    # the per-well head also reads well-cell pressure and the well controls (utils/well_extras.py)
    from utils.well_extras import extras_on, extend_saved
    if extras_on():
        data2n["X"] = extend_saved(data2n["X"], "data_train.pkl.gz")
        if dist.rank == 0:
            logger.info(f"  well-model inputs + well-cell pressure and controls: {data2n['X'].shape}")
    # extract_data.py writes the same members to data_train and data_test (only the gzip header,
    # which stores the file name, differs).  When the compressed payloads are identical, reuse the
    # training arrays instead of loading and processing a second copy: at 200 members that copy
    # raised a rank's host peak to about 56 GB, over the 62 GB WSL limit.
    def _gz_payload_equal(fa, fb):
        def _skip_header(fh):
            hdr = fh.read(10)
            flg = hdr[3]
            if flg & 4:
                xlen = int.from_bytes(fh.read(2), "little")
                fh.read(xlen)
            for bit in (8, 16):
                if flg & bit:
                    while fh.read(1) not in (b"\x00", b""):
                        pass
            if flg & 2:
                fh.read(2)
        try:
            with open(fa, "rb") as ha, open(fb, "rb") as hb:
                _skip_header(ha)
                _skip_header(hb)
                while True:
                    ca, cb = ha.read(1 << 24), hb.read(1 << 24)
                    if ca != cb:
                        return False
                    if not ca:
                        return True
        except OSError:
            return False

    _test_is_train = os.environ.get("NORNE_TEST_COPY", "auto") != "load" and _gz_payload_equal(
        to_absolute_path("../data/data_train.pkl.gz"), to_absolute_path("../data/data_test.pkl.gz")
    )
    if _test_is_train:
        if dist.rank == 0:
            logger.info("  data_test.pkl.gz holds the training members: test arrays reuse the training arrays")
        data_test = data
        neededMxt = neededMx
        _keys_test = list(_keys_train)
        X_data1t = dict.fromkeys(_keys_test)
    else:
        if dist.rank == 0:
            logger.info("")
            logger.info("Loading labelled test data from .gz file")
        with gzip.open(to_absolute_path("../data/data_test.pkl.gz"), "rb") as f:
            mat = pickle.load(f)
        X_data1t = mat
        from utils.array_utils import log_data_check; log_data_check(X_data1t, logger, "data_test.pkl.gz")
        unique_times = np.unique(X_data1t["Time"])
        logger.info(f"  report times ({len(unique_times)} steps, days): " + ", ".join(f"{t:g}" for t in unique_times))
        for key in X_data1t:
            X_data1t[key][np.isnan(X_data1t[key])] = 0
            X_data1t[key][np.isinf(X_data1t[key])] = 0
            X_data1t[key] = clip_and_convert_to_float32(X_data1t[key])
        if "PERM" in input_variables:
            cPerm = np.zeros((N_ens, 1, nz, nx, ny), dtype=np.float32)  # Permeability
        if "PORO" in input_variables:
            cPhi = np.zeros((N_ens, 1, nz, nx, ny), dtype=np.float32)  # Porosity
        if "PINI" in input_variables:
            cPini = np.zeros((N_ens, 1, nz, nx, ny), dtype=np.float32)  # Initial pressure
        if "SINI" in input_variables:
            cSini = np.zeros((N_ens, 1, nz, nx, ny), dtype=np.float32)
        if "FAULT" in input_variables:
            cfault = np.zeros((N_ens, 1, nz, nx, ny), dtype=np.float32)  # Fault
        if "SGINI" in input_variables:
            cSgini = 1e-3 * np.ones(
                (N_ens, 1, nz, nx, ny), dtype=np.float32
            )  # Initial gas saturation
            cSgini = clip_and_convert_to_float3(cSgini)
        if "SOINI" in input_variables:
            cSoini = cfg.custom.PROPS.SO1 * np.ones(
                (N_ens, 1, nz, nx, ny), dtype=np.float32
            )  # Initial gas saturation
            cSoini = clip_and_convert_to_float3(cSoini)
        cQ = np.zeros((N_ens, steppi, nz, nx, ny), dtype=np.float32)
        cQw = np.zeros((N_ens, steppi, nz, nx, ny), dtype=np.float32)
        cQg = np.zeros((N_ens, steppi, nz, nx, ny), dtype=np.float32)
        cQo = np.zeros((N_ens, steppi, nz, nx, ny), dtype=np.float32)
        cTime = np.zeros((N_ens, steppi, nz, nx, ny), dtype=np.float32)
        if "PRESSURE" in output_variables:
            cPress = np.zeros((N_ens, steppi, nz, nx, ny), dtype=np.float32)  # Pressure
        if "SWAT" in output_variables:
            cSat = np.zeros(
                (N_ens, steppi, nz, nx, ny), dtype=np.float32
            )  # Water saturation
        if "SGAS" in output_variables:
            cSatg = np.zeros(
                (N_ens, steppi, nz, nx, ny), dtype=np.float32
            )  # gas saturation
        if "SOIL" in output_variables:
            cSato = np.zeros(
                (N_ens, steppi, nz, nx, ny), dtype=np.float32
            )  # oil saturation
        for kk in range(N_ens):
            for i in range(nz):
                if "permeability" in X_data1t:
                    cPerm[kk, 0, i, :, :] = X_data1t["permeability"][kk, 0, :, :, i]
                if "Fault" in X_data1t:
                    cfault[kk, 0, i, :, :] = X_data1t["Fault"][kk, 0, :, :, i]
                if "porosity" in X_data1t:
                    cPhi[kk, 0, i, :, :] = X_data1t["porosity"][kk, 0, :, :, i]
                if "Pini" in X_data1t:
                    cPini[kk, 0, i, :, :] = X_data1t["Pini"][kk, 0, :, :, i]
                if "Sini" in X_data1t:
                    cSini[kk, 0, i, :, :] = X_data1t["Sini"][kk, 0, :, :, i]
            for mv in range(steppi):
                for i in range(nz):
                    if "Pressure" in X_data1t:
                        cPress[kk, mv, i, :, :] = X_data1t["Pressure"][kk, mv, :, :, i]
                    if "Water_saturation" in X_data1t:
                        cSat[kk, mv, i, :, :] = X_data1t["Water_saturation"][
                            kk, mv, :, :, i
                        ]
                    if "Gas_saturation" in X_data1t:
                        cSatg[kk, mv, i, :, :] = X_data1t["Gas_saturation"][kk, mv, :, :, i]
                    if "Oil_saturation" in X_data1t:
                        cSato[kk, mv, i, :, :] = X_data1t["Oil_saturation"][kk, mv, :, :, i]
                    cTime[kk, :, :, :, :] = time_values[mv] * np.ones(
                        (steppi, nz, nx, ny), dtype=np.float32
                    )
        X_data1t["Q"][X_data1t["Q"] <= 0] = 0
        X_data1t["Qw"][X_data1t["Qw"] <= 0] = 0
        X_data1t["Qg"][X_data1t["Qg"] <= 0] = 0
        X_data1t["Qo"][X_data1t["Qo"] <= 0] = 0
        for kk in range(N_ens):
            for mv in range(steppi):
                for i in range(nz):
                    X_data1t["Q"][kk, mv, :, :, i] = np.where(
                        X_data1t["Q"][kk, mv, :, :, i] < 0,
                        0,
                        X_data1t["Q"][kk, mv, :, :, i],
                    )
                    X_data1t["Qw"][kk, mv, :, :, i] = np.where(
                        X_data1t["Qw"][kk, mv, :, :, i] < 0,
                        0,
                        X_data1t["Qw"][kk, mv, :, :, i],
                    )
                    X_data1t["Qg"][kk, mv, :, :, i] = np.where(
                        X_data1t["Qg"][kk, mv, :, :, i] < 0,
                        0,
                        X_data1t["Qg"][kk, mv, :, :, i],
                    )
                    X_data1t["Qo"][kk, mv, :, :, i] = np.where(
                        X_data1t["Qo"][kk, mv, :, :, i] < 0,
                        0,
                        X_data1t["Qo"][kk, mv, :, :, i],
                    )
                    cQ[kk, mv, i, :, :] = X_data1t["Q"][kk, mv, :, :, i]
                    cQw[kk, mv, i, :, :] = X_data1t["Qw"][kk, mv, :, :, i]
                    cQg[kk, mv, i, :, :] = X_data1t["Qg"][kk, mv, :, :, i]
                    cQo[kk, mv, i, :, :] = X_data1t["Qo"][kk, mv, :, :, i]
        cQ = cQ / maxQ
        cQw = cQw / maxQw
        cQg = cQg / maxQg
        # Removed unused variable Tact
        Timebefore = np.zeros(steppi)
        Timebefore[1:] = time_values[:-1]
        dT = time_values - Timebefore
        cdT = np.zeros((N_ens, steppi, nz, nx, ny), dtype=np.float32)
        cT = np.zeros((N_ens, steppi, nz, nx, ny), dtype=np.float32)
        for kk in range(N_ens):
            for tt in range(steppi):
                cdT[kk, tt, :, :, :] = dT[tt] * np.ones((nz, nx, ny), dtype=np.float32)
                cT[kk, tt, :, :, :] = time_values[tt] * np.ones((nz, nx, ny), dtype=np.float32)
        cQ[cQ == 0] = 0.1
        cQw[cQw == 0] = 0.1
        cQg[cQg == 0] = 0.1
        cQo[cQo == 0] = 0.1
        cdT = cdT / maxT
        cT = cT / maxT
        neededMxt = {
            "Q": torch.from_numpy(cQ[0:1, :, :, :, :]).to(device, torch.float32),
            "Qw": torch.from_numpy(cQw[0:1, :, :, :, :]).to(device, dtype=torch.float32),
            "Qg": torch.from_numpy(cQg[0:1, :, :, :, :]).to(device, dtype=torch.float32),
            "Qo": torch.from_numpy(cQo[0:1, :, :, :, :]).to(device, dtype=torch.float32),
            "dt": torch.from_numpy(cdT[0:1, :, :, :, :]).to(device, dtype=torch.float32),
        }
        p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15,p16 = [
            [] for _ in range(16)
        ]
        for yy in range(N_ens):
            temp1 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # permeability
            temp2 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # porosity
            temp3 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # Initial pressure
            temp4 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # Initial water sat
            temp5 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # Initial gas sat
            temp6 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # Initial oil sat
            temp7 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # Fault
            temp8 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # QG
            temp9 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # Qw
            temp10 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # dT
            temp16 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # dT
            temp11 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # pressure
            temp12 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # water
            temp13 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # gas
            temp14 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # oil
            temp15 = np.zeros((steppi, nz, nx, ny), dtype=np.float32)  # Qw
            for kk in range(steppi):
                temp1[kk, :, :, :] = cPerm[yy, 0, :, :, :]
                temp2[kk, :, :, :] = cPhi[yy, 0, :, :, :]
                temp7[kk, :, :, :] = cfault[yy, 0, :, :, :]
                temp8[kk, :, :, :] = cQg[yy, kk, :, :, :]
                temp9[kk, :, :, :] = cQw[yy, kk, :, :, :]
                temp10[kk, :, :, :] = cdT[yy, kk, :, :, :]
                temp16[kk, :, :, :] = cT[yy, kk, :, :, :]
                temp11[kk, :, :, :] = cPress[yy, kk, :, :, :]
                temp12[kk, :, :, :] = cSat[yy, kk, :, :, :]
                temp13[kk, :, :, :] = cSatg[yy, kk, :, :, :]
                temp14[kk, :, :, :] = cSato[yy, kk, :, :, :]
                temp15[kk, :, :, :] = cQ[yy, kk, :, :, :]
                if kk == 0:
                    temp3[kk, :, :, :] = cPini[yy, 0, :, :, :]
                    temp4[kk, :, :, :] = cSini[yy, 0, :, :, :]
                    temp5[kk, :, :, :] = cSgini[yy, 0, :, :, :]
                    temp6[kk, :, :, :] = cSoini[yy, 0, :, :, :]
                else:
                    temp3[kk, :, :, :] = cPress[yy, kk - 1, :, :, :]
                    temp4[kk, :, :, :] = cSat[yy, kk - 1, :, :, :]
                    temp5[kk, :, :, :] = cSatg[yy, kk - 1, :, :, :]
                    temp6[kk, :, :, :] = cSato[yy, kk - 1, :, :, :]
            p1.append(temp1)
            p2.append(temp2)
            p3.append(temp3)
            p4.append(temp4)
            p5.append(temp5)
            p6.append(temp6)
            p7.append(temp7)
            p8.append(temp8)
            p9.append(temp9)
            p10.append(temp10)
            p16.append(temp16)
            p11.append(temp11)
            p12.append(temp12)
            p13.append(temp13)
            p14.append(temp14)
            p15.append(temp15)

        if cfg.custom.unroll=="FALSE":
            cPerm = np.concatenate(p1, axis=0)[:, None, :, :, :]
            cPhi = np.concatenate(p2, axis=0)[:, None, :, :, :]
            cPini = np.concatenate(p3, axis=0)[:, None, :, :, :]
            cSini = np.concatenate(p4, axis=0)[:, None, :, :, :]
            cSgini = np.concatenate(p5, axis=0)[:, None, :, :, :]
            cSoini = np.concatenate(p6, axis=0)[:, None, :, :, :]
            cfault = np.concatenate(p7, axis=0)[:, None, :, :, :]
            cQg = np.concatenate(p8, axis=0)[:, None, :, :, :]
            cQ = np.concatenate(p15, axis=0)[:, None, :, :, :]
            cQw = np.concatenate(p9, axis=0)[:, None, :, :, :]
            cdT = np.concatenate(p10, axis=0)[:, None, :, :, :]
            cT = np.concatenate(p16, axis=0)[:, None, :, :, :]
            cPress = np.concatenate(p11, axis=0)[:, None, :, :, :]
            cSat = np.concatenate(p12, axis=0)[:, None, :, :, :]
            cSatg = np.concatenate(p13, axis=0)[:, None, :, :, :]
            cSato = np.concatenate(p14, axis=0)[:, None, :, :, :]
        else:
            cPerm  = np.stack(p1, axis=0)   # (N_ens, steppi, nz, nx, ny)
            cPhi   = np.stack(p2, axis=0)
            cPini  = np.stack(p3, axis=0)
            cSini  = np.stack(p4, axis=0)
            cSgini = np.stack(p5, axis=0)
            cSoini = np.stack(p6, axis=0)
            cfault = np.stack(p7, axis=0)
            cQg    = np.stack(p8, axis=0)
            cQw    = np.stack(p9, axis=0)
            cdT    = np.stack(p10, axis=0)
            cPress = np.stack(p11, axis=0)
            cSat   = np.stack(p12, axis=0)
            cSatg  = np.stack(p13, axis=0)
            cSato  = np.stack(p14, axis=0)
            cQ     = np.stack(p15, axis=0)
            cT     = np.stack(p16, axis=0)
        data_test = {}
        if "permeability" in X_data1t:
            data_test["perm"] = cPerm  # * active_mask_5d
        if "porosity" in X_data1t:
            data_test["poro"] = cPhi  # * active_mask_5d
        if "Pini" in X_data1t:
            data_test["pini"] = cPini  # * active_mask_5d
        if "Sini" in X_data1t:
            data_test["sini"] = cSini  # * active_mask_5d
        if "SGAS" in output_variables:
            data_test["sgini"] = cSgini
        if "SOIL" in output_variables:
            data_test["soini"] = cSoini
        if "Fault" in X_data1t:
            data_test["fault"] = cfault/100   # * active_mask_5d
        if "Q" in X_data1t:
            data_test["Q"] = cQ
        if "Qg" in X_data1t:
            data_test["Qg"] = cQg  # [:, 0:1, :, :, :]
        if "Qw" in X_data1t:
            data_test["Qw"] = cQw  # [:, 0:1, :, :, :]
        if "Time" in X_data1t:
            data_test["dt"] = cdT  # [:, 0:1, :, :, :]
            data_test["t"] = cT  # [:, 0:1, :, :, :]
        if "Pressure" in X_data1t:
            data_test["pressure"] = cPress  # * active_mask_5d
        if "Water_saturation" in X_data1t:
            data_test["water_sat"] = cSat  # * active_mask_5d
        if "Gas_saturation" in X_data1t:
            data_test["gas_sat"] = cSatg  # * active_mask_5d
        if "Oil_saturation" in X_data1t:
            data_test["oil_sat"] = cSato
        _keys_test = list(X_data1t)
        del mat, X_data1t
        del p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15, p16
        X_data1t = dict.fromkeys(_keys_test)
        gc.collect()
    if dist.rank == 0:
        logger.info("")
        logger.info("Loading labelled test data for peacemann modelling")
    with gzip.open(to_absolute_path("../data/data_test_peaceman.pkl.gz"), "rb") as f:
        mat = pickle.load(f)
    X_data2t = mat
    data2_test = X_data2t
    data2n_test = {key: value.transpose(0, 2, 1) for key, value in data2_test.items()}
    for key in data2n_test:
        data2n_test[key][data2n_test[key] <= 0] = 0
    if extras_on():
        data2n_test["X"] = extend_saved(data2n_test["X"], "data_train.pkl.gz" if _test_is_train else "data_test.pkl.gz")
    input_keys = []
    if "PERM" in input_variables:
        input_keys.append("perm")
    if "PORO" in input_variables:
        input_keys.append("poro")
    if "PINI" in input_variables:
        input_keys.append("pini")
    if "SINI" in input_variables:
        input_keys.append("sini")
    if "SGINI" in input_variables:
        input_keys.append("sgini")
    if "SOINI" in input_variables:
        input_keys.append("soini")
    if "FAULT" in input_variables:
        input_keys.append("fault")
    # input_variables2 = input_variables
    if "WTIR" in cfg.custom.input_properties2:
        input_keys.append("Q")
    if "WGIR" in cfg.custom.input_properties2:
        input_keys.append("Qg")
    if "WWIR" in cfg.custom.input_properties2:
        input_keys.append("Qw")
    if "DELTA_TIME" in cfg.custom.input_properties2:
        input_keys.append("dt")
        input_keys.append("t")
    input_keys_peacemann = []
    input_keys_peacemann.append("X")
    output_keys_peacemann = []
    output_keys_peacemann.append("Y")
    output_keys_pressure = []
    if "PRESSURE" in output_variables:
        output_keys_pressure.append("pressure")
    output_keys_saturation = []
    output_keys_oil = []
    output_keys_gas = []
    if "SWAT" in output_variables:
        output_keys_saturation.append("water_sat")
    if "SGAS" in output_variables:
        output_keys_gas.append("gas_sat")
    if "SOIL" in output_variables:
        output_keys_oil.append("oil_sat")
    logger.info("--------------------------------------------------------------")
    for key in data:
        data[key][np.isnan(data[key])] = np.min(data[key])  # Convert NaN to 0
        data[key][np.isinf(data[key])] = np.min(data[key])  # Convert infinity to 0
        data[key] = clip_and_convert_to_float32(data[key])
        data[key] = np.clip(data[key], 0, None)  # Clip negative values to 0
    from utils.array_utils import log_data_check; log_data_check(data, logger, "Training data (after cleaning)")
    for key in data_test:
        data_test[key][np.isnan(data_test[key])] = np.min(
            data_test[key]
        )  # Convert NaN to 0
        data_test[key][np.isinf(data_test[key])] = np.min(
            data_test[key]
        )  # Convert infinity to 0
        data_test[key] = clip_and_convert_to_float32(data_test[key])
        data_test[key] = np.clip(data_test[key], 0, None)
    from utils.array_utils import log_data_check; log_data_check(data_test, logger, "Test data (after cleaning)")
    if dist.rank == 0:
        logger.info(
            "|-----------------------------------------------------------------|"
        )
        logger.info(
            "|                     DATASET AND DATALOADER                      |"
        )
        logger.info(
            "|-----------------------------------------------------------------|"
        )
    if cfg.custom.model_Distributed == 2:
        batch_sizee = cfg.batch_size.grid_fno
    else:
        if cfg.custom.model_type == "FNO":
            temp = cfg.batch_size.grid_fno
            num_ranks = dist.world_size
            if dist.rank == 0:
                logger.info(f"Number of GPU ranks in use: {num_ranks}")
            temp = temp / num_ranks
            batch_sizee = int(temp)
            if batch_sizee < 1:
                batch_sizee = 1
        else:
            # temp = cfg.batch_size.grid_fno
            # num_ranks = dist.world_size
            # if dist.rank == 0:
                # logger.info(f"Number of GPU ranks in use: {num_ranks}")
            # temp = temp / num_ranks
            # batch_sizee = int(temp)
            # if batch_sizee < 1:
            batch_sizee = 1
    dataset_train = Labelledset(data, dist.device)
    datasetp_train = Labelledset(data2n, dist.device)
    # Held-out validation (as the MPS flow maps): when data_test is a copy of data_train there is no
    # independent test set, so the last NORNE_VAL_FRAC of the members (default 10 %) are held out
    # of training.  Train, held-out and the training-run check set are index subsets of the one
    # dataset already on the GPU, so no memory is added.
    from torch.utils.data import Subset as _Subset
    _n_all = len(dataset_train)
    _val_frac = float(os.environ.get("NORNE_VAL_FRAC", "0.1"))
    _n_val = int(round(_val_frac * _n_all)) if _test_is_train else 0
    _peace_aligned = len(datasetp_train) == _n_all
    if _n_val > 0 and _n_all - _n_val >= 1:
        _idx_tr = list(range(_n_all - _n_val))
        _idx_val = list(range(_n_all - _n_val, _n_all))
        # training runs scored like the held-out ones: an evenly spaced subset of the same size
        _idx_trev = [int(round(i)) for i in np.linspace(0, len(_idx_tr) - 1, _n_val)]
        _sub = lambda ds, idx: _Subset(ds, idx)  # noqa: E731
        _subp = (lambda ds, idx: _Subset(ds, idx)) if _peace_aligned else (lambda ds, idx: ds)  # noqa: E731
        ds_tr, dsp_tr = _sub(dataset_train, _idx_tr), _subp(datasetp_train, _idx_tr)
        ds_val, dsp_val = _sub(dataset_train, _idx_val), _subp(datasetp_train, _idx_val)
        ds_trev, dsp_trev = _sub(dataset_train, _idx_trev), _subp(datasetp_train, _idx_trev)
        if dist.rank == 0:
            # logger.info(f"Held-out validation: {len(_idx_tr)} training members, {_n_val} held out "
            #             f"(members {_idx_val[0]}-{_idx_val[-1]}); best model and early stopping use "
            #             f"0.5 x (training-run score + held-out score)")
            from utils.setup_table import add as _st_add
            _st_add("training members", f"{len(_idx_tr)}")
            _st_add("held-out members", f"{_n_val} (members {_idx_val[0]}-{_idx_val[-1]})")
    else:
        ds_tr, dsp_tr = dataset_train, datasetp_train
        ds_val = dataset_train if _test_is_train else Labelledset(data_test, dist.device)
        dsp_val = Labelledset(data2n_test, dist.device)
        ds_trev, dsp_trev = None, None

    def _dist_loader(ds, bs):
        smp = DistributedSampler(ds, num_replicas=dist.world_size, rank=dist.local_rank,
                                 shuffle=True, drop_last=False)
        return DataLoader(ds, batch_size=bs, shuffle=False, sampler=smp)

    labelled_loader_train = _dist_loader(ds_tr, batch_sizee)
    labelled_loader_trainp = _dist_loader(dsp_tr, batch_sizee)
    # Validation runs on rank 0 only, so its loaders see every held-out member (no sampler).
    labelled_loader_testt = DataLoader(ds_val, batch_size=cfg.batch_size.test, shuffle=False)
    labelled_loader_testtp = DataLoader(dsp_val, batch_size=cfg.batch_size.test, shuffle=False)
    labelled_loader_trainev = (DataLoader(ds_trev, batch_size=cfg.batch_size.test, shuffle=False)
                               if ds_trev is not None else None)
    labelled_loader_trainevp = (DataLoader(dsp_trev, batch_size=cfg.batch_size.test, shuffle=False)
                                if dsp_trev is not None else None)
    # Data are now on this rank's GPU (Labelledset copies them).  The host NumPy copies are not
    # read again, and at 200 members they held about 50 GB per rank, so two ranks exhausted the
    # 62 GB WSL RAM.  Empty the dicts (they stay in the returned dict as empty placeholders) and
    # drop the local arrays before releasing the next rank.
    for _d in (data, data_test, data2n, data2n_test, data2, data2_test):
        _d.clear()
    X_data2 = X_data2t = mat = None
    cPerm = cPhi = cPini = cSini = cSgini = cSoini = cfault = None
    cQ = cQw = cQg = cQo = cTime = cdT = cT = None
    cPress = cSat = cSatg = cSato = None
    # Data are now on this rank's GPU; release the next rank (see the staggered load above).
    gc.collect()
    if _stagger:
        with open(_flag(dist.rank), "w") as _fh:
            _fh.write("loaded\n")
    if dist.rank == 0:
        logger.info(
            "|-----------------------------------------------------------------|"
        )
        logger.info(
            "|               SET UP SURROGATE ARCHITECTURE                     |"
        )
        logger.info(
            "|-----------------------------------------------------------------|"
        )

    if cfg.custom.model_type == "FNO":
        if "PRESSURE" in output_variables:
            surrogate_pressure = create_pressure_model(len(input_keys), len(output_keys_pressure), dist.device, for_training=True)
        surrogate_peacemann = create_fno_model(
            2 + (4 * N_pr),
            lenwels * N_pr,
            len(output_keys_peacemann),
            dist.device,
            num_fno_modes=13,            
            decoder_layers=1,        
            padding=20,              
            num_fno_layers=5,        
            dimension=1,
        )
        if "SGAS" in output_variables:
            surrogate_gas = create_state_model("gas", len(input_keys), len(output_keys_gas), dist.device, for_training=True)
        if "SWAT" in output_variables:
            surrogate_saturation = create_state_model("saturation", len(input_keys), len(output_keys_saturation), dist.device, for_training=True)

        if "SOIL" in output_variables:
            surrogate_oil = create_state_model("oil", len(input_keys), len(output_keys_oil), dist.device, for_training=True)
    else:
        if "PRESSURE" in output_variables:
            surrogate_pressure = create_transolver_model(
                functional_dim=len(input_keys),
                out_dim=len(output_keys_pressure),
                device=device,
                n_layers=4,
                n_hidden=24,
                n_head=12,
                structured_shape=(nx, ny),
                use_te=True,
            )
        surrogate_peacemann = create_fno_model(
            2 + (4 * N_pr),
            lenwels * N_pr,
            len(output_keys_peacemann),
            dist.device,
            num_fno_modes=13,            
            decoder_layers=1,        
            padding=20,              
            num_fno_layers=5,        
            dimension=1,
        )
        if "SGAS" in output_variables:
            surrogate_gas = create_transolver_model(
                functional_dim=len(input_keys),
                out_dim=len(output_keys_gas),
                device=device,
                n_layers=4,
                n_hidden=24,
                n_head=12,
                structured_shape=(nx, ny),
                use_te=True,
            )
        if "SWAT" in output_variables:
            surrogate_saturation = create_transolver_model(
                functional_dim=len(input_keys),
                out_dim=len(output_keys_saturation),
                device=device,
                n_layers=4,
                n_hidden=24,
                n_head=12,
                structured_shape=(nx, ny),
                use_te=True,
            )

        if "SOIL" in output_variables:
            surrogate_oil = create_transolver_model(
                functional_dim=len(input_keys),
                out_dim=len(output_keys_oil),
                device=device,
                n_layers=4,
                n_hidden=24,
                n_head=12,
                structured_shape=(nx, ny),
                use_te=True,
            )

    if cfg.custom.model_type == "FNO":
        if cfg.custom.fno_type == "FNO":
            if dist.rank == 0:
                logger.info(
                    "|-----------------------------------------------------------------|"
                )
                logger.info(
                    "|   PRESSURE MODEL = FNO   SATUARATION MODEL = FNO   :            |"
                )
                logger.info(
                    "|-----------------------------------------------------------------|"
                )
        else:
            if dist.rank == 0:
                logger.info(
                    "|-----------------------------------------------------------------|"
                )
                logger.info(
                    "|   PRESSURE MODEL = PINO   SATUARATION MODEL = PINO   :            |"
                )
                logger.info(
                    "|-----------------------------------------------------------------|"
                )
    else:
        if cfg.custom.fno_type == "FNO":
            if dist.rank == 0:
                logger.info(
                    "|-----------------------------------------------------------------|"
                )
                logger.info(
                    "|   PRESSURE MODEL = TRANSOLVER   SATUARATION MODEL = TRANSOLVER   :|"
                )
                logger.info(
                    "|-----------------------------------------------------------------|"
                )
        else:
            if dist.rank == 0:
                logger.info(
                    "|-----------------------------------------------------------------|"
                )
                logger.info(
                    "|   PRESSURE MODEL = PI-TRANSOLVER SATUARATION MODEL = PI-TRANSOLVER   :|"
                )
                logger.info(
                    "|-----------------------------------------------------------------|"
                )
    if dist.rank == 0 and wandb is not None and wandb.run is not None:
        if "PRESSURE" in output_variables:
            wandb.watch(surrogate_pressure, log="all", log_freq=1000, log_graph=(True))
        if "SWAT" in output_variables:
            wandb.watch(
                surrogate_saturation, log="all", log_freq=1000, log_graph=(True)
            )
        if "SOIL" in output_variables:
            wandb.watch(surrogate_oil, log="all", log_freq=1000, log_graph=(True))
        wandb.watch(surrogate_peacemann, log="all", log_freq=1000, log_graph=(True))
        if "SGAS" in output_variables:
            wandb.watch(surrogate_gas, log="all", log_freq=1000, log_graph=(True))
    if dist.rank == 0:
        logger.info(
            "|-----------------------------------------------------------------|"
        )
        logger.info(
            "|                   SETUP DISTRIBUTED LEARNING                    |"
        )
        logger.info(
            "|-----------------------------------------------------------------|"
        )
    if dist.world_size > 1:
        ddps = torch.cuda.Stream()
        with torch.cuda.stream(ddps):
            if "PRESSURE" in output_variables:
                surrogate_pressure = DistributedDataParallel(
                    surrogate_pressure,
                    device_ids=[dist.local_rank],
                    output_device=dist.device,
                    broadcast_buffers=dist.broadcast_buffers,
                    find_unused_parameters=dist.find_unused_parameters,
                )
            if "SWAT" in output_variables:
                surrogate_saturation = DistributedDataParallel(
                    surrogate_saturation,
                    device_ids=[dist.local_rank],
                    output_device=dist.device,
                    broadcast_buffers=dist.broadcast_buffers,
                    find_unused_parameters=dist.find_unused_parameters,
                )
            if "SOIL" in output_variables:
                surrogate_oil = DistributedDataParallel(
                    surrogate_oil,
                    device_ids=[dist.local_rank],
                    output_device=dist.device,
                    broadcast_buffers=dist.broadcast_buffers,
                    find_unused_parameters=dist.find_unused_parameters,
                )
            if "SGAS" in output_variables:
                surrogate_gas = DistributedDataParallel(
                    surrogate_gas,
                    device_ids=[dist.local_rank],
                    output_device=dist.device,
                    broadcast_buffers=dist.broadcast_buffers,
                    find_unused_parameters=dist.find_unused_parameters,
                )
            surrogate_peacemann = DistributedDataParallel(
                surrogate_peacemann,
                device_ids=[dist.local_rank],
                output_device=dist.device,
                broadcast_buffers=dist.broadcast_buffers,
                find_unused_parameters=dist.find_unused_parameters,
            )
    

    # Starting LR follows the global batch (members per optimiser step, all GPUs together) by the
    # square-root rule used with Adam: lr = optimizer.lr * sqrt(global_batch / optimizer.lr_ref_batch).
    # optimizer.lr is the LR for a global batch of lr_ref_batch, so changing the GPU count or the
    # batch size rescales the start automatically (linear scaling diverges for FNO; sqrt is stable).
    num_ranks = dist.world_size if cfg.custom.model_Distributed != 2 else 1
    _global_batch = max(1, int(batch_sizee)) * num_ranks
    _ref_batch = max(1, int(cfg.optimizer.get("lr_ref_batch", 4)))
    lr = float(cfg.optimizer.lr) * math.sqrt(_global_batch / _ref_batch)
    weight_decay = cfg.optimizer.weight_decay

    # NVRS-CUDA resopt LR schedule (the one fixed for the MPS flow maps): from lr to
    # optimizer.lr_final by the last optimiser step, exponentially per batch (the schedulers step
    # once per batch).  Without lr_final: Norne's constant gamma per batch.
    _gamma = float(cfg.optimizer.gamma)
    _lr_final = cfg.optimizer.get("lr_final", None)
    if _lr_final:
        _epochs = (int(os.environ.get("NORNE_MAX_STEPS", 1000)) if str(cfg.custom.unroll) == "TRUE"
                   else int(cfg.training.max_steps))
        _nb = max(1, math.ceil(len(ds_tr) / _global_batch))  # optimiser steps per epoch (training members)
        _gamma = (float(_lr_final) / lr) ** (1.0 / max(1, _epochs * _nb))
    if dist.rank == 0:
        _rows = [("GPUs", f"{num_ranks}" + (" (DDP)" if num_ranks > 1 else "")),
                 ("members per GPU step", f"{int(batch_sizee)}"),
                 ("global batch", f"{_global_batch}"),
                 ("learning rate", f"{lr:.3e} = {float(cfg.optimizer.lr):.2e} x sqrt({_global_batch}/{_ref_batch})")]
        if _lr_final:
            _rows += [("LR schedule", f"{lr:.1e} -> {float(_lr_final):.1e}, exponential per batch"),
                      ("epochs x batches", f"{_epochs} x {_nb} (gamma {_gamma:.8f} per batch)")]
        logger.info("=" * 78)
        logger.info("  Training setup")
        logger.info("=" * 78)
        for _k, _v in _rows:
            logger.info(f"    {_k:<22s}{_v}")
        logger.info("=" * 78)
        # is_distributed = True
    optimizer_config = {
        "lr": lr,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "fused": True,        
    }

    if "PRESSURE" in output_variables:
        optimizer_pressure = torch.optim.AdamW(
            create_param_groupss(surrogate_pressure, weight_decay), **optimizer_config
        )

        scheduler_pressure = torch.optim.lr_scheduler.ExponentialLR(
            optimizer_pressure, gamma=_gamma
        )
    if "SGAS" in output_variables:
        optimizer_gas = torch.optim.AdamW(
            create_param_groupss(surrogate_gas, weight_decay), **optimizer_config
        )
        scheduler_gas = torch.optim.lr_scheduler.ExponentialLR(
            optimizer_gas, gamma=_gamma
        )
    if "SWAT" in output_variables:
        optimizer_saturation = torch.optim.AdamW(
            create_param_groupss(surrogate_saturation, weight_decay), **optimizer_config
        )
        scheduler_saturation = torch.optim.lr_scheduler.ExponentialLR(
            optimizer_saturation, gamma=_gamma
        )

    if "SOIL" in output_variables:
        optimizer_oil = torch.optim.AdamW(
            create_param_groupss(surrogate_oil, weight_decay), **optimizer_config
        )
        scheduler_oil = torch.optim.lr_scheduler.ExponentialLR(
            optimizer_oil, gamma=_gamma
        )

    optimizer_peacemann = torch.optim.AdamW(
        create_param_groupss(surrogate_peacemann, weight_decay), **optimizer_config
    )

    scheduler_peacemann = torch.optim.lr_scheduler.ExponentialLR(
        optimizer_peacemann, gamma=_gamma
    )

    MODELS_C = {}
    if "PRESSURE" in output_variables:
        MODELS_C["pressure"] = optimizer_pressure
    if "SWAT" in output_variables:
        MODELS_C["saturation"] = optimizer_saturation
    if "SOIL" in output_variables:
        MODELS_C["oil"] = optimizer_oil
    MODELS_C["peacemann"] = optimizer_peacemann
    if "SGAS" in output_variables:
        MODELS_C["gas"] = optimizer_gas
    combined_optimizer = CompositeOptimizer(MODELS_C)


    # ── Checkpoint loading ─────────────────────────────────────────────────────
    if cfg.custom.enter == "Yes":
        logger.info("|-----------------------------------------------------------------|")
        logger.info("|              LOADING CHECKPOINTS                                |")
        logger.info("|-----------------------------------------------------------------|")

        epochs_loaded = []

        if cfg.custom.model_type == "FNO":
            base = "../MODELS/FNO" if cfg.custom.fno_type == "FNO" else "../MODELS/PINO"
        else:
            if cfg.custom.fno_type == "FNO":
                base = "../MODELS/TRANSOLVER"
            else:
                base = "../MODELS/PI-TRANSOLVER"

        logger.info(f"Loading from base path: {base}")

        if "PRESSURE" in output_variables:
            epochs_loaded.append(load_model_checkpoint(
                to_absolute_path(f"{base}/checkpoints_pressure/checkpoint.pth"),
                model=surrogate_pressure,
                optimizer=optimizer_pressure,
                scheduler=scheduler_pressure,
                device=dist.device,
            ))


        if "SWAT" in output_variables:
            epochs_loaded.append(load_model_checkpoint(
                to_absolute_path(f"{base}/checkpoints_saturation/checkpoint.pth"),
                model=surrogate_saturation,
                optimizer=optimizer_saturation,
                scheduler=scheduler_saturation,
                device=dist.device,
            ))


        if "SOIL" in output_variables:
            epochs_loaded.append(load_model_checkpoint(
                to_absolute_path(f"{base}/checkpoints_oil/checkpoint.pth"),
                model=surrogate_oil,
                optimizer=optimizer_oil,
                scheduler=scheduler_oil,
                device=dist.device,
            ))

        if "SGAS" in output_variables:
            epochs_loaded.append(load_model_checkpoint(
                to_absolute_path(f"{base}/checkpoints_gas/checkpoint.pth"),
                model=surrogate_gas,
                optimizer=optimizer_gas,
                scheduler=scheduler_gas,
                device=dist.device,
            ))


        epochs_loaded.append(load_model_checkpoint(
            to_absolute_path(f"{base}/checkpoints_peacemann/checkpoint.pth"),
            model=surrogate_peacemann,
            optimizer=optimizer_peacemann,
            scheduler=scheduler_peacemann,
            device=dist.device,
        ))
        # Resume from the highest epoch seen across all models
        use_epoch = max(epochs_loaded) if epochs_loaded else 0
        logger.info(f"    start                 epoch {use_epoch} (resumed from the saved checkpoints)")

    else:
        use_epoch = 0
        if dist.rank == 0:
            logger.info("    start                 epoch 0 (no checkpoint loaded)")

    MODELS = {}
    SCHEDULER = {}
    if "PRESSURE" in output_variables:
        MODELS["PRESSURE"] = surrogate_pressure
        SCHEDULER["PRESSURE"] = scheduler_pressure
    if "SGAS" in output_variables:
        MODELS["SGAS"] = surrogate_gas
        SCHEDULER["SGAS"] = scheduler_gas  # was scheduler_pressure: pressure LR stepped twice, gas never
    if "SWAT" in output_variables:
        MODELS["SATURATION"] = surrogate_saturation
        SCHEDULER["SATURATION"] = scheduler_saturation
    if "SOIL" in output_variables:
        MODELS["SOIL"] = surrogate_oil
        SCHEDULER["SOIL"] = scheduler_oil
    MODELS["PEACEMANN"] = surrogate_peacemann
    SCHEDULER["PEACEMANN"] = scheduler_peacemann
    #composite_model = CompositeModel(MODELS, output_variables)
    composite_model = CompositeModel(MODELS, 1, output_variables, model_type=cfg.custom.model_type)

    return {
        "data_train": data,  # Training data dictionary
        "data_test": data_test,  # Test data dictionary
        "labelled_loader_train": labelled_loader_train,  # Training dataloader
        "labelled_loader_trainp": labelled_loader_trainp,  # Training dataloader
        "labelled_loader_testt": labelled_loader_testt,  # Test dataloader
        "labelled_loader_testtp": labelled_loader_testtp,  # Test dataloader
        "labelled_loader_trainev": labelled_loader_trainev,  # training-run check set (or None)
        "labelled_loader_trainevp": labelled_loader_trainevp,
        "models": MODELS,  # Dictionary of FNO/PINO models
        "composite_model": composite_model,  # Combined model
        "combined_optimizer": combined_optimizer,  # Combined optimizer
        "input_keys": input_keys,  # Input variable keys
        "input_keys_peacemann": input_keys_peacemann,  # Input variable keys
        "output_keys_peacemann": output_keys_peacemann,  # Input variable keys
        "output_keys_pressure": output_keys_pressure,  # Pressure output keys
        "output_keys_saturation": output_keys_saturation,  # Saturation output keys
        "output_keys_gas": output_keys_gas,  # Gas output keys
        "output_keys_oil": output_keys_oil,  # Oil output keys
        "MODELS": MODELS,  # MODELS
        "MODELS_C": MODELS_C,  # OPTIMIZERS
        "SCHEDULER": SCHEDULER,  # OPTIMIZERS
        "neededMx": neededMx,
        "neededMxt": neededMxt,
        "use_epoch": use_epoch,  # OPTIMIZERS
        "neededM": neededM,  # Additional needed tensors
    }
