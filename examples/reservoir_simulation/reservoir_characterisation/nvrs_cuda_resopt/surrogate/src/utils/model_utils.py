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
                    SHARED MODEL UTILITIES
=====================================================================

Shared factory functions and model classes for FNO and Transolver
surrogate models used across forward, inverse and compare sub-packages.

Public API
----------
FNOModel               - PhysicsNeMo Module wrapping a Fourier Neural Operator.
TransolverModel        - PhysicsNeMo Module wrapping a Transolver.
create_fno_model(...)  - Factory for FNOModel.
create_transolver_model(...) - Factory for TransolverModel.
load_modell(...)       - Load model weights from a checkpoint file.

@Author : Clement Etienam
"""

# Standard Library
from collections import OrderedDict

# Third-party Libraries
import os
import torch
import torch.utils.checkpoint
import torch.nn as nn
from torch import Tensor
from physicsnemo.models.fno import FNO
from physicsnemo.models.module import Module
from physicsnemo.models.transolver import Transolver

from utils.logging_utils import setup_logging


class ConvFullyConnectedDecoder(nn.Module):
    """
    Conv-based decoder mirroring PhysicsNeMo Sym's ConvFullyConnectedArch.

    Operates on a grid of shape (B, C_latent, *spatial). Internally flattens
    the spatial dims to 1D and applies Conv1d layers with kernel_size=1.
    Mathematically a per-cell MLP, but matches Sym's exact data flow:
    no weight norm, SiLU activation, Xavier-uniform init.

    Defaults (6 layers x 512 width) match Sym's ConvFullyConnectedArch
    defaults, giving a much higher-capacity per-cell mapping than a
    1-layer 32-wide MLP. Important for sharp-feature fields like pressure
    near wells and water saturation displacement fronts.

    Uses .reshape() rather than .view() for the spatial flatten/unflatten so
    the decoder is robust to non-contiguous input (FNO spectral encoder
    outputs are typically non-contiguous after FFT operations).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        layer_size: int = 256,
        nr_layers: int = 6,
        activation_fn=nn.SiLU,
    ):
        super().__init__()

        layers = []
        layer_in = in_channels
        for _ in range(nr_layers):
            layers.append(nn.Conv1d(layer_in, layer_size, kernel_size=1))
            layers.append(activation_fn())
            layer_in = layer_size

        # Final projection: kernel_size=1, no activation
        layers.append(nn.Conv1d(layer_in, out_channels, kernel_size=1))

        self.net = nn.Sequential(*layers)

        # Sym-style Xavier-uniform init to match FCLayer/Conv1dFCLayer behaviour
        self.apply(self._sym_style_init)

    @staticmethod
    def _sym_style_init(m):
        if isinstance(m, nn.Conv1d):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, C_latent, *spatial)
        x_shape = list(x.size())
        # Flatten spatial dims -> (B, C_latent, prod(spatial))
        # Use reshape (not view) to handle non-contiguous FFT outputs.
        x = x.reshape(x.shape[0], x.shape[1], -1)
        y = self.net(x)
        # Reshape back -> (B, out_channels, *spatial)
        x_shape[1] = y.shape[1]
        return y.reshape(x_shape)


# The flow maps' (dt, t) time encoding: the same as forward/machine_extract.py (training), so a
# trained checkpoint loads and runs identically in inference and history matching.
N_DT_ENC, N_T_ENC = 9, 5


def time_encoding_mode():
    import os
    return os.environ.get("NVRS_TIME_ENCODING", "fourier").strip().lower()


def encode_time_channels(x):
    """(B, C, ...) with dt/maxT, t/maxT as the last two channels -> (B, C - 2 + 14, ...)."""
    import math
    dt = x[:, -2:-1].clamp(min=1e-6)
    t = x[:, -1:]
    tau = torch.log(dt)
    f = [x[:, :-2], tau]
    for k in range(4):
        a = tau * (2.0 ** k) / 4.0
        f += [torch.sin(a), torch.cos(a)]
    f.append(t)
    for m in (1, 2):
        f += [torch.sin(2.0 * math.pi * m * t), torch.cos(2.0 * math.pi * m * t)]
    return torch.cat(f, 1)


class FNOModel(Module):
    def __init__(
        self,
        input_dim,
        steppi,
        output_shape,
        device,
        num_layers=4,
        decoder_layers=6,            
        decoder_layer_size=256,      
        dimension=3,
        latent_channels=32,
        num_fno_layers=4,
        padding=8,
        num_fno_modes=16,
        time_encoding=None,
    ):
        super().__init__()
        if time_encoding is None:
            time_encoding = time_encoding_mode() if dimension == 3 else "norne"
        self.time_encoding = time_encoding
        self.n_in_raw = input_dim
        if time_encoding == "fourier":
            input_dim = input_dim - 2 + N_DT_ENC + N_T_ENC

        # Build the FNO. Pass minimal decoder args because we overwrite
        # the decoder immediately after construction.
        self.fno = FNO(
            in_channels=input_dim,
            out_channels=output_shape * steppi,
            decoder_layers=1,
            decoder_layer_size=decoder_layer_size,
            decoder_activation_fn="silu",
            dimension=dimension,
            latent_channels=latent_channels,
            num_fno_layers=num_fno_layers,
            padding=padding,
            num_fno_modes=num_fno_modes,
        ).to(torch.device(device))

        # Replace the FNO's pointwise FullyConnected decoder with the
        # Sym-style Conv1d-based decoder.
        self.fno.decoder_net = ConvFullyConnectedDecoder(
            in_channels=latent_channels,
            out_channels=output_shape * steppi,
            layer_size=decoder_layer_size,
            nr_layers=decoder_layers,
            activation_fn=nn.SiLU,
        ).to(torch.device(device))

        # Patch the FNO forward to skip grid_to_points / points_to_grid
        # reshaping — the conv decoder operates on grids natively.
        # Pass in_channels and dimension explicitly because some versions
        # of FNO don't expose them as instance attributes.
        self._patch_fno_forward(in_channels=input_dim, dimension=dimension)

        self.meta = type("", (), {})()
        self.meta.name = "fno_model"

    def _patch_fno_forward(self, in_channels: int, dimension: int):
        """Bypass pointwise reshape path; conv decoder takes grid input."""
        fno = self.fno

        def new_forward(x):
            if not torch.compiler.is_compiling():
                expected_ndim = dimension + 2
                if x.ndim != expected_ndim or x.shape[1] != in_channels:
                    raise ValueError(
                        f"Expected {expected_ndim}D input "
                        f"(B, {in_channels}, ...) for {dimension}D FNO, "
                        f"got {x.ndim}D tensor with shape {tuple(x.shape)}"
                    )
            # Spectral encoder -> (B, latent_channels, *spatial)
            y_latent = fno.spec_encoder(x)
            # Conv decoder operates directly on the grid
            return fno.decoder_net(y_latent)

        fno.forward = new_forward

    def forward(self, x):
        if self.time_encoding == "fourier":
            x = encode_time_channels(x)
        # Activation checkpointing while training (NORNE_GRAD_CKPT=0 disables): the FNO's forward is
        # recomputed in the backward instead of holding its activations (~1.5 GB per member per head;
        # the TBPTT window x 4 heads overflowed a 48 GB GPU).  Inside the module, so a
        # DistributedDataParallel wrapper still sees exactly one forward and one backward per step.
        if self.training and torch.is_grad_enabled() and os.environ.get("NORNE_GRAD_CKPT", "1") != "0":
            return torch.utils.checkpoint.checkpoint(self.fno, x, use_reentrant=False)
        return self.fno(x)


class UFNOModel(Module):
    """Pressure head as a U-FNO (Wen et al. 2022; the saturation net of resopt/generic_ar/model.py):
    the same input channels, Fourier time encoding and activation checkpointing as FNOModel, so it
    drops into train.py, inference and the history match unchanged.  Output (B, 1, nz, nx, ny)."""

    def __init__(self, input_dim, device, width=32, modes=(8, 16, 24), layers=4, padding=8, n_unet=2,
                 decoder=128, time_encoding=None):
        super().__init__()
        import sys as _sys
        _root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        if _root not in _sys.path:
            _sys.path.insert(0, _root)
        from resopt.generic_ar.model import UFNO3d
        self.time_encoding = time_encoding or time_encoding_mode()
        cin = input_dim - 2 + N_DT_ENC + N_T_ENC if self.time_encoding == "fourier" else input_dim
        self.net = UFNO3d(cin, 1, width=width, modes=tuple(modes), layers=layers, padding=padding,
                          n_unet=n_unet, decoder=decoder).to(torch.device(device))
        self.meta = type("", (), {})()
        self.meta.name = "ufno_model"

    def forward(self, x):
        if self.time_encoding == "fourier":
            x = encode_time_channels(x)
        if self.training and torch.is_grad_enabled() and os.environ.get("NORNE_GRAD_CKPT", "1") != "0":
            return torch.utils.checkpoint.checkpoint(self.net, x, use_reentrant=False)
        return self.net(x)


_MODELS_PINO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "MODELS", "PINO")
PRESSURE_ARCH = os.path.join(_MODELS_PINO, "checkpoints_pressure", "arch.json")
# U-FNO settings per head: the saturations are hyperbolic, their fronts get more Fourier modes
# (the MPS saturation net); Norne's grid is (nz, nx, ny) = (22, 46, 112).
UFNO_ARCH = {
    "pressure": dict(width=32, modes=[8, 16, 24], layers=4, padding=8, n_unet=2, decoder=128),
    "saturation": dict(width=32, modes=[8, 20, 32], layers=4, padding=8, n_unet=2, decoder=128),
    "oil": dict(width=32, modes=[8, 20, 32], layers=4, padding=8, n_unet=2, decoder=128),
    "gas": dict(width=32, modes=[8, 20, 32], layers=4, padding=8, n_unet=2, decoder=128),
}


def create_state_model(head, input_dim, n_out, device, for_training=False):
    """A state head ("pressure", "saturation" (water), "oil", "gas").  Training writes its choice to
    MODELS/PINO/checkpoints_<head>/arch.json (NORNE_PRESSURE_MODEL / NORNE_SATURATION_MODEL = FNO or UFNO,
    or NORNE_UFNO_HEADS, comma list of heads built as U-FNO; default none); every loader builds what that file says, so inference is the trained
    architecture.  No file: the FNO (the earlier checkpoints)."""
    import json as _json
    path = os.path.join(_MODELS_PINO, f"checkpoints_{head}", "arch.json")
    if for_training:
        heads = {h.strip().lower() for h in os.environ.get("NORNE_UFNO_HEADS", "").split(",") if h.strip()}
        # DECK_CONFIG custom.state_model ("FNO" | "UFNO"): every state head, unless an env choice below
        try:
            import yaml as _yaml
            _cf = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "conf", "DECK_CONFIG.yaml")
            _sm = str((_yaml.safe_load(open(_cf)) or {}).get("custom", {}).get("state_model", "")).strip().upper().replace("-", "")
        except Exception:
            _sm = ""
        if _sm == "UFNO" and not os.environ.get("NORNE_UFNO_HEADS"):
            heads = {"pressure", "saturation", "oil", "gas"}
        elif _sm not in ("", "FNO", "UFNO"):
            raise ValueError(f"custom.state_model = {_sm}: use FNO or UFNO")
        # NORNE_PRESSURE_MODEL (pressure) and NORNE_SATURATION_MODEL (water, oil, gas): FNO or UFNO,
        # each overriding NORNE_UFNO_HEADS for its heads when set
        for var, hs in (("NORNE_PRESSURE_MODEL", ("pressure",)),
                        ("NORNE_SATURATION_MODEL", ("saturation", "oil", "gas"))):
            choice = os.environ.get(var, "").strip().upper().replace("-", "")
            if choice in ("FNO", "UFNO"):
                for h in hs:
                    (heads.add if choice == "UFNO" else heads.discard)(h)
            elif choice:
                raise ValueError(f"{var}={choice}: use FNO or UFNO")
        arch = {"model": "UFNO", **UFNO_ARCH[head]} if head in heads else {"model": "FNO"}
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            _json.dump(arch, fh)
    elif os.path.exists(path):
        with open(path) as fh:
            arch = _json.load(fh)
    else:
        arch = {"model": "FNO"}
    if arch["model"] == "UFNO":
        return UFNOModel(input_dim, device, **{k: v for k, v in arch.items() if k != "model"})
    return create_fno_model(input_dim, 1, n_out, device)


def create_pressure_model(input_dim, n_out, device, for_training=False):
    return create_state_model("pressure", input_dim, n_out, device, for_training)


def well_head_layout():
    """DECK_CONFIG custom.well_head_layout: "perwell" (default) or "fixed"."""
    try:
        import yaml as _yaml
        _cf = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "conf", "DECK_CONFIG.yaml")
        v = str((_yaml.safe_load(open(_cf)) or {}).get("custom", {}).get("well_head_layout", "perwell"))
    except Exception:
        v = "perwell"
    return os.environ.get("NORNE_WELL_HEAD_LAYOUT", v).strip().lower()


class PerWellFNO(Module):
    """1-D FNO well head shared by all wells.  Input (B, 4 n + 2, T) in the layout the training and
    inference code already build: [perm per well (n), pressure (1), So per well (n), Sg per well (n),
    Sw per well (n), time (1)].  Each well becomes its own row with 6 channels [perm_w, p, So_w, Sg_w,
    Sw_w, t]; one FNO maps it to (n_q, T); output (B, n_q n, T) in the block order [q0 wells, q1 wells,
    ...] the targets use.  n is read from the input at every call, so the number of wells is free."""

    def __init__(self, n_q, output_shape, device, n_extra=0, **kw):
        super().__init__()
        self.n_q = int(n_q)
        # n_extra (utils/well_extras.py, 2026-12-14): per-well columns after the 4 n + 2, here
        # well-cell pressure, open flag and scheduled ORAT / WRAT / GRAT (X: 9 n + 2)
        self.n_extra = int(n_extra)
        # self.inner = FNOModel(input_dim=6, steppi=self.n_q, output_shape=output_shape, device=device,
        #                       num_layers=4, dimension=1, **kw)
        self.inner = FNOModel(input_dim=6 + self.n_extra, steppi=self.n_q, output_shape=output_shape,
                              device=device, num_layers=4, dimension=1, **kw)
        self.meta = type("", (), {})()
        self.meta.name = "perwell_fno_model"

    def forward(self, x):
        B, C, T = x.shape
        # n = (C - 2) // 4
        n = (C - 2) // (4 + self.n_extra)
        if C != (4 + self.n_extra) * n + 2:
            raise ValueError(f"per-well head: {C} input columns, expected {4 + self.n_extra} n + 2 "
                             f"(n_extra {self.n_extra}); build the inputs with utils/well_extras.py")
        k, p = x[:, :n], x[:, n:n + 1]
        so, sg, sw = x[:, n + 1:2 * n + 1], x[:, 2 * n + 1:3 * n + 1], x[:, 3 * n + 1:4 * n + 1]
        t = x[:, 4 * n + 1:4 * n + 2]
        ch = [k, p.expand(B, n, T), so, sg, sw, t.expand(B, n, T)]
        for e in range(self.n_extra):  # well-cell pressure, open, ORAT, WRAT, GRAT: n columns each
            c0 = 4 * n + 2 + e * n
            ch.append(x[:, c0:c0 + n])
        rows = torch.stack(ch, 2)                                                   # (B, n, 6 + e, T)
        y = self.inner(rows.reshape(B * n, len(ch), T))                             # (B n, n_q o, T)
        y = y.reshape(B, n, -1, T).transpose(1, 2)                                  # (B, n_q o, n, T)
        return y.reshape(B, -1, T)


def create_fno_model(
    input_dim,
    steppi,
    output_shape,
    device,
    num_layers=4,
    decoder_layers=6,            
    decoder_layer_size=256,      
    dimension=3,
    latent_channels=32,
    num_fno_layers=4,
    padding=8,
    num_fno_modes=16,
    perwell=True,               # False: never the per-well well head (other 1-D FNOs)
):
    """
    Create a Fourier Neural Operator (FNO) with a Sym-equivalent
    ConvFullyConnected decoder (6-layer x 512-wide Conv1d, kernel_size=1,
    no weight norm, SiLU, Xavier-uniform init).

    Defaults reproduce PhysicsNeMo Sym's ConvFullyConnectedArch behaviour
    and give a much higher-capacity per-cell decoder mapping than the
    previous 1 x 32 default. Helps fields with sharp local features such
    as pressure near wells and water saturation fronts.

    Parameters
    ----------
    input_dim : int
        Number of input channels.
    steppi : int
        Number of timesteps in the output.
    output_shape : int
        Number of distinct output fields.
    device : str
        Device to place the model on.
    num_layers : int, optional
        Legacy/unused, kept for backward compatibility. Default 4.
    decoder_layers : int, optional
        Number of conv decoder layers. Default 6.
    decoder_layer_size : int, optional
        Width of each conv decoder layer. Default 512.
    dimension : int, optional
        Spatial dimensionality (1, 2, or 3). Default 3.
    latent_channels : int, optional
        Latent channels from the spectral encoder. Default 32.
    num_fno_layers : int, optional
        Number of spectral conv layers. Default 4.
    padding : int, optional
        FFT padding. Default 8.
    num_fno_modes : int, optional
        Number of Fourier modes retained. Default 16.

    Returns
    -------
    FNOModel
    """
    if dimension not in [1, 2, 3]:
        raise ValueError(f"Invalid dimension: {dimension}. Must be 1, 2 or 3.")
    # The 1-D well head (input 4 N_pr + 2 channels, output n_q N_pr): built per well, one FNO
    # shared by every well, so any number of wells (new wells in placement) goes through it.
    # DECK_CONFIG custom.well_head_layout: "perwell" (default) | "fixed" (the old 22-column head).
    if dimension == 1 and perwell and well_head_layout() == "perwell" and input_dim > 2 and (input_dim - 2) % 4 == 0:
        n_pr = (input_dim - 2) // 4
        if steppi % n_pr == 0:
            from utils.well_extras import N_EXTRA, extras_on
            return PerWellFNO(steppi // n_pr, output_shape, device, n_extra=N_EXTRA if extras_on() else 0,
                              decoder_layers=decoder_layers,
                              decoder_layer_size=decoder_layer_size, latent_channels=latent_channels,
                              num_fno_layers=num_fno_layers, padding=padding, num_fno_modes=num_fno_modes)
    return FNOModel(
        input_dim=input_dim,
        steppi=steppi,
        output_shape=output_shape,
        device=device,
        num_layers=num_layers,
        decoder_layers=decoder_layers,
        decoder_layer_size=decoder_layer_size,
        dimension=dimension,
        latent_channels=latent_channels,
        num_fno_layers=num_fno_layers,
        padding=padding,
        num_fno_modes=num_fno_modes,
    )


class TransolverModel(Module):
    def __init__(
        self,
        functional_dim,
        out_dim,
        device,
        embedding_dim=None,
        n_layers=4,
        n_hidden=60,
        dropout=0.0,
        n_head=12,
        act="gelu",
        mlp_ratio=4,
        slice_num=32,
        unified_pos=True,
        ref=8,
        structured_shape=(46, 112),
        use_te=True,
        time_input=False,
    ):
        """Initialise a TransolverModel wrapping a PhysicsNeMo Transolver backbone.

        Parameters
        ----------
        functional_dim : int
            Dimension of input function values (excluding embeddings).
        out_dim : int
            Output feature dimension per spatial point.
        device : str
            Device string for model placement (e.g., ``"cuda:0"`` or ``"cpu"``).
        embedding_dim : int or None, optional
            Spatial embedding dimension. Default is None.
        n_layers : int, optional
            Number of PhysicsAttention transformer layers. Default is 4.
        n_hidden : int, optional
            Hidden dimension of the transformer. Default is 60.
        dropout : float, optional
            Dropout probability. Default is 0.0.
        n_head : int, optional
            Number of attention heads. Default is 12.
        act : str, optional
            Activation function name. Default is ``"gelu"``.
        mlp_ratio : int, optional
            MLP hidden-to-model-dim ratio. Default is 4.
        slice_num : int, optional
            Number of physics-attention slices. Default is 32.
        unified_pos : bool, optional
            Whether to use unified positional embeddings. Default is True.
        ref : int, optional
            Reference dimension for unified positions. Default is 8.
        structured_shape : tuple of int, optional
            Shape of the structured latent space. Default is ``(46, 112)``.
        use_te : bool, optional
            Whether to use the transformer-engine backend. Default is True.
        time_input : bool, optional
            Whether to include time embeddings. Default is False.
        """
        super().__init__()
        self.transolver = Transolver(
            functional_dim=functional_dim,
            out_dim=out_dim,
            embedding_dim=embedding_dim,
            n_layers=n_layers,
            n_hidden=n_hidden,
            dropout=dropout,
            n_head=n_head,
            act=act,
            mlp_ratio=mlp_ratio,
            slice_num=slice_num,
            unified_pos=unified_pos,
            ref=ref,
            structured_shape=structured_shape,
            use_te=use_te,
            time_input=time_input,
        ).to(torch.device(device))
        self.meta = type("", (), {})()
        self.meta.name = "transolver_model"
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, nz, nx, ny, C)
        returns: (B, nz, nx, ny, out_dim)
        """
        B, nz, nx, ny, C = x.shape

        # Flatten the 3D field into 2D slices to feed PhysicsNeMo Transolver
        # x_2d: (B * nz, nx, ny, C)
        x_2d = x.reshape(B * nz, nx, ny, C)

        out_2d = self.transolver(x_2d)
        # out_2d should be (B * nz, nx, ny, out_dim)

        return out_2d.reshape(B, nz, nx, ny, self.out_dim)


def create_transolver_model(
    functional_dim,
    out_dim,
    device,
    embedding_dim=None,
    n_layers=4,
    n_hidden=60,
    dropout=0.0,
    n_head=12,
    act="gelu",
    mlp_ratio=2,
    slice_num=24,
    unified_pos=True,
    ref=8,
    structured_shape=(46, 112),
    use_te=True,
    time_input=False,
):
    """
    Create a Transolver model wrapped in a compatible PhysicsNeMo Module.

    Parameters:
    -----------
    functional_dim : int
        The dimension of the input values, not including any embeddings.
    out_dim : int
        The dimension of the output of the model.
    device : str
        Device to create the model on ('cpu' or 'cuda').
    embedding_dim : int | None, optional
        The spatial dimension of the input data embeddings. Default is None.
    n_layers : int, optional
        The number of transformer PhysicsAttention layers. Default is 4.
    n_hidden : int, optional
        The hidden dimension of the transformer. Default is 60.
    dropout : float, optional
        The dropout rate. Default is 0.0.
    n_head : int, optional
        The number of attention heads. Default is 12.
    act : str, optional
        The activation function. Default is "gelu".
    mlp_ratio : int, optional
        The ratio of hidden dimension in the MLP. Default is 2.
    slice_num : int, optional
        The number of slices in the PhysicsAttention layers. Default is 24.
    unified_pos : bool, optional
        Whether to use unified positional embeddings. Default is True.
    ref : int, optional
        The reference dimension size when using unified positions. Default is 8.
    structured_shape : tuple, optional
        The shape of the latent space for structured data. Default is (46, 112).
    use_te : bool, optional
        Whether to use transformer engine backend. Default is True.
    time_input : bool, optional
        Whether to include time embeddings. Default is False.

    Returns:
    --------
    transolver_model : TransolverModel
        Initialized Transolver model ready for inference or training.
    """
    # Validate arguments
    if n_hidden % n_head != 0:
        raise ValueError(f"n_hidden ({n_hidden}) must be divisible by n_head ({n_head})")

    if unified_pos and structured_shape is None:
        raise ValueError("structured_shape must be provided when unified_pos=True")

    if structured_shape is not None and len(structured_shape) not in [2, 3]:
        raise ValueError(f"structured_shape must be 2D or 3D, got {structured_shape}")

    return TransolverModel(
        functional_dim=functional_dim,
        out_dim=out_dim,
        device=device,
        embedding_dim=embedding_dim,
        n_layers=n_layers,
        n_hidden=n_hidden,
        dropout=dropout,
        n_head=n_head,
        act=act,
        mlp_ratio=mlp_ratio,
        slice_num=slice_num,
        unified_pos=unified_pos,
        ref=ref,
        structured_shape=structured_shape,
        use_te=use_te,
        time_input=time_input,
    )


def load_modell(model, model_path, is_distributed, device, express, namee):
    """
    Loads a PyTorch model from a checkpoint.

    Parameters:
    -----------
    model : nn.Module
        The PyTorch model instance.
    model_path : str
        Path to the saved model file.
    is_distributed : bool
        Whether the model was trained in a distributed setting.
    device : str
        The device to load the model onto ('cpu' or 'cuda').
    express : int
        If 1, load as a plain state_dict; otherwise load from a checkpoint dict
        with key ``"surrogate_state_dict"``.
    namee : str
        Unused in this canonical form; present for interface consistency.

    Returns:
    --------
    model : nn.Module
        The loaded model.
    """
    logger = setup_logging(__name__)
    # logger.info(f"Loading model from: {model_path}")  (one aligned table row instead)
    try:
        from compare.sequential import report as _rep
        _rep.loaded(model_path)
    except Exception:
        logger.info(f"Loading model from: {model_path}")

    if express == 1:
        state_dict = torch.load(model_path, map_location=device)

        # Handle Distributed Data Parallel (Remove `module.` prefix if needed)
        if is_distributed == 1:
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                new_state_dict[k[7:] if k.startswith("module.") else k] = v
            model.load_state_dict(new_state_dict)
        else:
            model.load_state_dict(state_dict)

        # Move model to correct device & set to eval mode
        model = model.to(device)
        model.eval()
    else:
        checkpoint = torch.load(model_path, map_location=device)
        state_dict = checkpoint["surrogate_state_dict"]
        # Handle Distributed Data Parallel (Remove `module.` prefix if needed)
        if is_distributed == 1:
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                new_state_dict[k[7:] if k.startswith("module.") else k] = v
            model.load_state_dict(new_state_dict)
        else:
            model.load_state_dict(state_dict)

        # Move model to correct device & set to eval mode
        model = model.to(device)
        model.eval()

    return model


class LSTMWellModel(nn.Module):
    """Learned well model (NVRS-CUDA resopt): the Peaceman inputs of Norne's well model
    (per producer the completion permeability, field pressure, So, Sg, Sw, and time; the
    (steppi, 4 N_pr + 2) rows of data_train_peaceman X) -> the scaled WOPR, WWPR, WGPR of every
    producer at every step (Y).  A causal two-layer LSTM over the report steps, so a rate at step
    k depends on the states up to k, as the 1-D FNO and CCR well models it sits beside."""

    def __init__(self, n_in, n_out, hidden=256, layers=2):
        super().__init__()
        self.n_in, self.n_out, self.hidden, self.layers = n_in, n_out, hidden, layers
        self.inp = nn.Linear(n_in, hidden)
        self.rnn = nn.LSTM(hidden, hidden, num_layers=layers, batch_first=True)
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, n_out))

    def forward(self, x):
        """(B, T, n_in) -> (B, T, n_out), outputs >= 0 (scaled rates)."""
        h, _ = self.rnn(torch.nn.functional.silu(self.inp(x)))
        return torch.nn.functional.softplus(self.out(h))

    def arch(self):
        return {"n_in": self.n_in, "n_out": self.n_out, "hidden": self.hidden, "layers": self.layers}


def lstm_hidden(net, x):
    """The LSTM well model's last hidden layer (B, T, hidden) and its output (B, T, n_out)."""
    box = {}
    hk = net.out[-1].register_forward_hook(lambda m, i, o: box.__setitem__("h", i[0]))
    try:
        y = net(x)
    finally:
        hk.remove()
    return box["h"], y


class LSTMGPWellModel(nn.Module):
    """The LSTM well model with a GP layer at the end (deep-kernel GP, as resopt's gp_heads.py):
    one exact GP per output on the PCA of the LSTM's last hidden layer, fitted to the LSTM's error
    on members it never trained on.  forward -> mean (LSTM + GP mean, >= 0); mean_var -> (mean,
    variance), in the labels' scaling."""

    def __init__(self, net, gps, h_mu, h_sd, pca):
        super().__init__()
        self.net, self.gps = net, nn.ModuleList(gps)
        self.register_buffer("h_mu", h_mu)
        self.register_buffer("h_sd", h_sd)
        self.register_buffer("pca", pca)
        self.n_out = net.n_out

    def z(self, h):
        return ((h - self.h_mu) / self.h_sd) @ self.pca

    @torch.no_grad()
    def mean_var(self, x):
        h, y = lstm_hidden(self.net, x)
        sh = y.shape
        z = self.z(h.reshape(-1, h.shape[-1]))
        mu, var = y.reshape(-1, self.n_out).clone(), torch.zeros(z.shape[0], self.n_out, device=z.device)
        for o, gp in enumerate(self.gps):
            m_, v_ = gp.predict(z)
            mu[:, o] += m_
            var[:, o] = v_
        return mu.clamp(min=0).reshape(sh), var.reshape(sh)

    def forward(self, x):
        return self.mean_var(x)[0]


def load_lstm_well_model(path, device):
    """The LSTM well model; with its GP layer when the checkpoint carries one (train_well_lstm.py
    --gp, the default) and NORNE_LSTM_GP is not 0."""
    ck = torch.load(path, map_location=device, weights_only=False)
    m = LSTMWellModel(**ck["arch"]).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    if ck.get("gp") and os.environ.get("NORNE_LSTM_GP", "1") != "0":
        import sys as _sys
        _root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
        if _root not in _sys.path:
            _sys.path.insert(0, _root)
        from resopt.generic_ar.gp_heads import ExactGP
        g = ck["gp"]
        gps = [ExactGP.from_state(s, device) for s in g["gps"]]
        m = LSTMGPWellModel(m, gps, g["h_mu"].to(device), g["h_sd"].to(device), g["pca"].to(device)).eval()
    return m
