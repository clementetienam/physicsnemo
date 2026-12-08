# SPDX-FileCopyrightText: Copyright (c) 2024 - 2026 NVIDIA CORPORATION & AFFILIATES.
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
                            BINARIES EXTRACTION
=====================================================================

This module provides binary data extraction capabilities for reservoir
simulation forward modeling. It includes functions for processing binary
data files, extracting simulation results, and preparing data for
machine learning models.

Key Features:
- Binary data extraction and processing
- Black oil model calculations
- Data validation and quality checks
- Integration with simulation workflows

Usage:
    from forward.binaries_extract import (
        Black_oil2,
        process_and_print,
        extract_binary_data
    )

@Author : Clement Etienam
"""

# Standard Library
import logging
import sys

# Third-party Libraries
import numpy as np
import numpy.linalg
import numpy.matlib
from scipy.interpolate import interp1d

# Torch & PhysicsNeMo
import torch
import torch.optim as optim
import torch.nn as nn


# Local Modules
from forward.simulator import (
    calc_mu_g,
    calc_rs,
    calc_bg,
    calc_bo,
    linear_interp,
    StoneIIModel,
    compute_peacemannoil,
)
from data_extract.opm_extract_rates import normalize_tensors_adjusted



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


def Black_oil_seq(
    input_var,
    neededM,
    SWI,
    SWR,
    UW,
    BW,
    UO,
    BO,
    nx,
    ny,
    nz,
    SWOW,
    SWOG,
    target_min,
    target_max,
    minK,
    maxK,
    minP,
    maxP,
    p_bub,
    p_atm,
    CFO,
    Relperm,
    params,
    pde_method,
    RE,
    max_inn_fcn,
    max_out_fcn,
    DZ,
    device,
    params1_swow,
    params2_swow,
    params1_swog,
    params2_swog,
    maxQw,
    maxQg,
    maxQ,
    maxT,
):
    """Compute black-oil PDE residuals using sequential (time-varying) rate inputs.

    Parameters
    ----------
    input_var : dict
        Dict of torch.Tensor fields: ``"pressure"``, ``"perm"``, ``"Q"``, ``"Qw"``,
        ``"dt"``, ``"pini"``, ``"poro"``, ``"sini"``, ``"sgini"``, ``"water_sat"``,
        ``"gas_sat"``, ``"Qg"``, ``"fault"``.
    neededM : dict
        Dict containing ``"actnum"`` active-cell mask as torch.Tensor.
    SWI : torch.Tensor
        Irreducible water saturation.
    SWR : torch.Tensor
        Residual water saturation.
    UW : float
        Water viscosity.
    BW : float
        Water formation volume factor.
    UO : float
        Oil viscosity.
    BO : float
        Oil formation volume factor (overwritten internally).
    nx : int
        Number of grid cells in the x direction.
    ny : int
        Number of grid cells in the y direction.
    nz : int
        Number of grid cells in the z direction.
    SWOW : torch.Tensor
        Water-oil relative permeability table of shape ``(n, 3)``.
    SWOG : torch.Tensor
        Gas-oil relative permeability table of shape ``(n, 3)``.
    target_min : float
        Normalisation target minimum (currently unused).
    target_max : float
        Normalisation target maximum (currently unused).
    minK : float
        Minimum permeability (currently unused).
    maxK : float or np.ndarray
        Permeability scale factor for denormalisation.
    minP : float
        Minimum pressure (currently unused).
    maxP : float or np.ndarray
        Pressure scale factor for denormalisation.
    p_bub : torch.Tensor
        Bubble-point pressure scalar.
    p_atm : torch.Tensor
        Atmospheric pressure scalar.
    CFO : float
        Oil compressibility above bubble point.
    Relperm : int
        Flag selecting relative-permeability model (1 = table, else Stone-II).
    params : dict
        Stone-II model parameters (used when ``Relperm != 1``).
    pde_method : int
        PDE discretisation method flag (currently unused; FDM always applied).
    RE : float
        Drainage radius (currently unused in this variant).
    max_inn_fcn : float
        Input normalisation scale (currently unused).
    max_out_fcn : float
        Output normalisation scale (currently unused).
    DZ : float
        Perforation thickness (currently unused in this variant).
    device : str
        PyTorch device string.
    params1_swow : tuple
        Cubic polynomial coefficients for ``KROW`` vs. water saturation.
    params2_swow : tuple
        Cubic polynomial coefficients for ``KRW`` vs. water saturation.
    params1_swog : tuple
        Cubic polynomial coefficients for ``KROG`` vs. gas saturation.
    params2_swog : tuple
        Cubic polynomial coefficients for ``KRG`` vs. gas saturation.
    maxQw : np.ndarray
        Scale factors for water injection rates.
    maxQg : np.ndarray
        Scale factors for gas injection rates.
    maxQ : np.ndarray
        Scale factors for total injection rates.
    maxT : np.ndarray
        Scale factors for time steps.

    Returns
    -------
    dict
        Normalised residual dictionary with keys ``"pressured"``, ``"saturationd"``,
        and ``"gasd"`` as torch.Tensor fields.
    """
    from forward.tpfa_residual import norne_pino_residual, stone2_tables

    if Relperm == 1:
        def kr(sw, sg):
            return stone2_tables(sw, sg, torch.as_tensor(SWOW), torch.as_tensor(SWOG))
    else:
        def kr(sw, sg):
            return StoneIIModel(params, device, sg, sw)

    well_mask = neededM.get("prod_mask") if hasattr(neededM, "get") else None
    # Conservative TPFA residual (forward/tpfa_residual.py); the arguments kept for
    # the old signature (UW, BW, UO, BO, CFO, p_bub, p_atm, SWI, SWR, ...) are now
    # read from the deck PVT instead.
    return norne_pino_residual(
        input_var, neededM["actnum"], maxP, maxK, maxQw, maxQg, maxT, kr, well_mask
    )


def Black_oil(
    input_var,
    neededM,
    SWI,
    SWR,
    UW,
    BW,
    UO,
    BO,
    nx,
    ny,
    nz,
    SWOW,
    SWOG,
    target_min,
    target_max,
    minK,
    maxK,
    minP,
    maxP,
    p_bub,
    p_atm,
    CFO,
    Relperm,
    params,
    pde_method,
    RE,
    max_inn_fcn,
    max_out_fcn,
    DZ,
    device,
    params1_swow,
    params2_swow,
    params1_swog,
    params2_swog,
):
    """Compute black-oil PDE residuals using static (neededM) rate and time inputs.

    Parameters
    ----------
    input_var : dict
        Dict of torch.Tensor fields: ``"pressure"``, ``"perm"``, ``"pini"``,
        ``"poro"``, ``"sini"``, ``"water_sat"``, ``"gas_sat"``, ``"fault"``.
    neededM : dict
        Dict with static fields: ``"Q"``, ``"Qw"``, ``"Qg"``, ``"Qo"``,
        ``"Time"``, ``"actnum"`` as torch.Tensor.
    SWI : torch.Tensor
        Irreducible water saturation.
    SWR : torch.Tensor
        Residual water saturation.
    UW : float
        Water viscosity.
    BW : float
        Water formation volume factor.
    UO : float
        Oil viscosity.
    BO : float
        Oil FVF (overwritten internally by ``calc_bo``).
    nx : int
        Number of grid cells in the x direction.
    ny : int
        Number of grid cells in the y direction.
    nz : int
        Number of grid cells in the z direction.
    SWOW : torch.Tensor
        Water-oil relative permeability table of shape ``(n, 3)``.
    SWOG : torch.Tensor
        Gas-oil relative permeability table of shape ``(n, 3)``.
    target_min : float
        Normalisation target minimum (currently unused).
    target_max : float
        Normalisation target maximum (currently unused).
    minK : float
        Minimum permeability (currently unused).
    maxK : float or np.ndarray
        Permeability scale factor for denormalisation.
    minP : float
        Minimum pressure (currently unused).
    maxP : float or np.ndarray
        Pressure scale factor for denormalisation.
    p_bub : torch.Tensor
        Bubble-point pressure scalar.
    p_atm : torch.Tensor
        Atmospheric pressure scalar.
    CFO : float
        Oil compressibility above bubble point.
    Relperm : int
        Flag selecting relative-permeability model (1 = table, else Stone-II).
    params : dict
        Stone-II model parameters (used when ``Relperm != 1``).
    pde_method : int
        PDE discretisation flag (currently unused; FDM always applied).
    RE : float
        Drainage radius passed to ``compute_peacemannoil``.
    max_inn_fcn : float
        Input normalisation scale passed to ``compute_peacemannoil``.
    max_out_fcn : float
        Output normalisation scale passed to ``compute_peacemannoil``.
    DZ : float
        Perforation thickness passed to ``compute_peacemannoil``.
    device : str
        PyTorch device string.
    params1_swow : tuple
        Cubic polynomial coefficients for ``KROW`` vs. water saturation.
    params2_swow : tuple
        Cubic polynomial coefficients for ``KRW`` vs. water saturation.
    params1_swog : tuple
        Cubic polynomial coefficients for ``KROG`` vs. gas saturation.
    params2_swog : tuple
        Cubic polynomial coefficients for ``KRG`` vs. gas saturation.

    Returns
    -------
    dict
        Normalised residual dictionary with keys ``"pressured"``, ``"saturationd"``,
        and ``"gasd"`` as torch.Tensor fields.
    """
    from forward.tpfa_residual import norne_pino_residual, stone2_tables

    if Relperm == 1:
        def kr(sw, sg):
            return stone2_tables(sw, sg, torch.as_tensor(SWOW), torch.as_tensor(SWOG))
    else:
        def kr(sw, sg):
            return StoneIIModel(params, device, sg, sw)

    well_mask = neededM.get("prod_mask") if hasattr(neededM, "get") else None
    # Whole-trajectory variant: rates and times come unnormalised from neededM,
    # and neededM["Time"] is the cumulative time, so dt is its first difference.
    u = input_var["pressure"]
    B = u.shape[0]
    t_abs = neededM["Time"].to(u.device, torch.float32).repeat(B, 1, 1, 1, 1)
    dt = torch.diff(t_abs, dim=1, prepend=torch.zeros_like(t_abs[:, :1]))
    iv = dict(input_var)
    iv["dt"] = dt.clamp(min=1e-6)
    iv["Qw"] = neededM["Qw"].to(u.device, torch.float32).repeat(B, 1, 1, 1, 1)
    iv["Qg"] = neededM["Qg"].to(u.device, torch.float32).repeat(B, 1, 1, 1, 1)
    iv.setdefault("sgini", torch.zeros_like(input_var["sini"]))
    one = np.float32(1.0)
    return norne_pino_residual(
        iv, neededM["actnum"], maxP, maxK, one, one, one, kr, well_mask
    )


def interpolate_pytorch_gpu(x_new, x, y):
    """Interpolate a 1-D function on GPU tensors via a CPU-side scipy interpolator.

    Parameters
    ----------
    x_new : torch.Tensor
        Query points at which to evaluate the interpolant.
    x : torch.Tensor
        Known x-coordinates of the function (sorted, finite values used).
    y : torch.Tensor
        Known y-values corresponding to ``x``.

    Returns
    -------
    torch.Tensor
        Interpolated values at ``x_new``, clamped to ``[0, 1]`` and on the same device as ``x``.
    """
    x_np = x.float().detach().cpu().numpy()
    y_np = y.float().detach().cpu().numpy()
    x_new_np = x_new.float().detach().cpu().numpy()
    # Remove NaNs and Infs from x and y
    valid_indices = np.isfinite(x_np) & np.isfinite(y_np)
    x_np_clean = x_np[valid_indices]
    y_np_clean = y_np[valid_indices]
    interpolator = interp1d(
        x_np_clean, y_np_clean, kind="linear", fill_value="extrapolate"
    )
    y_new_np = interpolator(x_new_np)
    y_new_tensor = torch.from_numpy(y_new_np).float()
    y_new_tensor = torch.clamp(y_new_tensor, min=0, max=1)
    y_new_tensor = replace_with_mean(y_new_tensor)
    y_new_tensor = y_new_tensor.to(x.device)
    return torch.clamp(y_new_tensor, 0, 1)


def linear_interp2D(x, xp, fp):
    """Apply column-wise 1-D linear interpolation to a 2-D tensor.

    Parameters
    ----------
    x : torch.Tensor
        Query tensor of shape ``(T, num_vars)``; each column interpolated independently.
    xp : torch.Tensor
        1-D sorted breakpoint coordinate tensor.
    fp : torch.Tensor
        1-D function values at each breakpoint in ``xp``.

    Returns
    -------
    torch.Tensor
        Interpolated tensor of shape ``(T, num_vars)``, clamped to ``[0, 1]``.
    """
    # Ensure inputs are contiguous for performance
    xp_contiguous = xp.contiguous()
    fp_contiguous = fp.contiguous()
    _T, num_vars = x.shape  # num_vars is 10 in this context
    interpolated_values = torch.zeros_like(x)
    for var in range(num_vars):
        x_col = x[:, var]
        left_indices = torch.clamp(
            torch.searchsorted(xp_contiguous, x_col) - 1, 0, len(xp_contiguous) - 2
        )
        denominators = xp_contiguous[left_indices + 1] - xp_contiguous[left_indices]
        close_to_zero = denominators.abs() < 1e-6
        denominators[close_to_zero] = 1  # Avoid division by zero
        interpolated_col = (
            (
                (fp_contiguous[left_indices + 1] - fp_contiguous[left_indices])
                / denominators
            )
            * (x_col - xp_contiguous[left_indices])
        ) + fp_contiguous[left_indices]
        interpolated_col = torch.where(
            torch.isnan(interpolated_col) | torch.isinf(interpolated_col),
            torch.zeros_like(interpolated_col),
            interpolated_col,
        )
        interpolated_values[:, var] = interpolated_col
    interpolated_values = replace_with_mean(interpolated_values)
    return torch.clamp(interpolated_values, 0, 1)


class Polynomial3(nn.Module):
    def __init__(self):
        """Initialise learnable cubic polynomial parameters (a, b, c, d)."""
        super().__init__()
        self.a = nn.Parameter(torch.randn(1))
        self.b = nn.Parameter(torch.randn(1))
        self.c = nn.Parameter(torch.randn(1))
        self.d = nn.Parameter(torch.randn(1))

    def forward(self, x):
        """Evaluate ``a*x³ + b*x² + c*x + d``.

        Parameters
        ----------
        x : torch.Tensor
            Input values of any shape.

        Returns
        -------
        torch.Tensor
            Polynomial output of the same shape as ``x``.
        """
        return self.a * x**3 + self.b * x**2 + self.c * x + self.d


def train(model, optimizer, x, y, criterion, epochs=5000):
    """Run a simple training loop for a PyTorch model.

    Parameters
    ----------
    model : torch.nn.Module
        Model to train; modified in-place via the optimizer.
    optimizer : torch.optim.Optimizer
        Optimiser used to update model parameters.
    x : torch.Tensor
        Input training tensor.
    y : torch.Tensor
        Target training tensor.
    criterion : torch.nn.Module
        Loss function (e.g., ``nn.MSELoss``).
    epochs : int, optional
        Number of training iterations. Default is 5000.
    """
    for _epoch in range(epochs):
        output = model(x)
        loss = criterion(output, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def train_polynomial_models(data, device):
    """Fit two independent cubic polynomial models to relative-permeability table data.

    Parameters
    ----------
    data : np.ndarray
        Array of shape ``(n, 3)`` where column 0 is input saturation,
        column 1 is the first output (e.g., ``KROW``), and column 2 is the second
        (e.g., ``KRW``).
    device : str
        PyTorch device string for model placement.

    Returns
    -------
    params1 : list of float
        Fitted ``[a, b, c, d]`` coefficients for the first polynomial model.
    params2 : list of float
        Fitted ``[a, b, c, d]`` coefficients for the second polynomial model.
    """
    data = torch.tensor(data, dtype=torch.float32)
    x = data[:, 0].unsqueeze(1)  # Input
    y1 = data[:, 1].unsqueeze(1)  # Output for machine 1
    y2 = data[:, 2].unsqueeze(1)  # Output for machine 2
    machine1 = Polynomial3().to(device)
    machine2 = Polynomial3().to(device)
    criterion = nn.MSELoss().to(device)
    optimizer1 = optim.SGD(machine1.parameters(), lr=0.01)
    optimizer2 = optim.SGD(machine2.parameters(), lr=0.01)
    train(machine1, optimizer1, x, y1, criterion)
    train(machine2, optimizer2, x, y2, criterion)
    params1 = [
        machine1.a.item(),
        machine1.b.item(),
        machine1.c.item(),
        machine1.d.item(),
    ]
    params2 = [
        machine2.a.item(),
        machine2.b.item(),
        machine2.c.item(),
        machine2.d.item(),
    ]
    return params1, params2


def replace_with_mean(tensor):
    """Replace NaN and Inf values in a tensor with a perturbed finite mean.

    Parameters
    ----------
    tensor : torch.Tensor
        Input tensor of any shape that may contain NaN or Inf values.

    Returns
    -------
    torch.Tensor
        Float32 tensor with invalid entries replaced and values clamped to 1e-6.
    """
    tensor = tensor.to(torch.float32)
    valid_elements = tensor[torch.isfinite(tensor)]
    if valid_elements.numel() > 0:  # Check if there are any valid elements
        mean_value = valid_elements.mean()  # [OK] Retains gradients
        perturbation = torch.normal(mean=0.0, std=0.01, size=(1,), device=tensor.device)
        perturbed_mean_value = mean_value + perturbation
    else:
        perturbed_mean_value = torch.tensor(
            1e-4, device=tensor.device, dtype=torch.float32, requires_grad=True
        )
    ouut = torch.where(
        torch.isnan(tensor) | torch.isinf(tensor), perturbed_mean_value, tensor
    )
    return torch.clamp(ouut, min=1e-6)  # [OK] Keeps gradients flowing
def safe_mean_std(data):
    """Compute the global mean and standard deviation of an array, guarding against Inf std.

    Parameters
    ----------
    data : np.ndarray
        Input array of any shape.

    Returns
    -------
    mean : float
        Global mean of all elements.
    std : float or None
        Global standard deviation (ddof=1), or ``None`` if the result is infinite.
    """
    mean = np.mean(data, axis=None)
    std = np.std(data, axis=None, ddof=1)
    if np.isinf(std):
        std = None
    return mean, std
