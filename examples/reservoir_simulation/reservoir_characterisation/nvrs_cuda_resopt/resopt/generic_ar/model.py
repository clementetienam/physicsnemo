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

"""Grid-agnostic autoregressive flow map for any NVRS-CUDA case.

    u_{k+1} = u_k + G_theta( static, u_k, q_k, phi(dt_k) )

u = (p_hat, Sw, Sg); So = 1 - Sw - Sg is never predicted, so the saturation
closure holds by construction (fixes A3).  The network predicts the increment
(fixes A5), has no absolute-time input and sees dt only through
phi(dt) = [log(dt/1 day), Fourier features] (fixes A1).  One trunk, one forward
By default one FNOModel predicts all three increments (p, Sw, Sg): it fits a 48 GB
GPU with the unroll, semigroup and physics graphs held together.  split=True gives
Norne's sequential layout instead -- one network for pressure (elliptic) and one for
both saturations (hyperbolic), each a full FNOModel on the same inputs -- at twice the
memory.

G_theta is the Norne surrogate's PhysicsNeMo network: ``FNOModel`` from
surrogate/src/utils/model_utils.py (resopt's copy of norne/src/utils/model_utils.py,
identical) -- physicsnemo.models.fno.FNO with the Sym-style Conv1d decoder, inside a
physicsnemo Module.  FlowMap and WellHead are physicsnemo Modules too.  The earlier
hand-written spectral trunk (``backbone="spectral"``) is kept only so checkpoints
trained before the port still load.

Any (nz, nx, ny) works: the Fourier modes per axis are capped at what the padded
grid holds, and inactive cells are masked in the loss.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
from dataclasses import dataclass

from physicsnemo.models.meta import ModelMetaData
from physicsnemo.models.module import Module

N_DT = 9  # log-dt + 4 sin/cos pairs

# resopt's copy of the Norne surrogate (surrogate/src); its utils/model_utils.py holds FNOModel
_NORNE_SRC = Path(__file__).resolve().parents[2] / "surrogate" / "src"


@dataclass
class FlowMapMeta(ModelMetaData):
    name: str = "resopt_ar_flowmap"
    amp_cpu: bool = False
    amp_gpu: bool = False  # trained in FP32: the increment map is sensitive to rounding
    cuda_graphs: bool = True  # static shapes per step: the validation rollouts replay a CUDA graph (Norne)


@dataclass
class WellHeadMeta(ModelMetaData):
    name: str = "resopt_ar_wellhead"
    amp_cpu: bool = False
    amp_gpu: bool = False


def norne_fno_model():
    """The Norne ``FNOModel`` class (PhysicsNeMo FNO + Sym-style Conv1d decoder)."""
    if str(_NORNE_SRC) not in sys.path:
        sys.path.insert(0, str(_NORNE_SRC))
    from utils.model_utils import FNOModel  # noqa: E402  (surrogate/src/utils)
    return FNOModel


def fno_modes(grid_zxy, padding: int, modes) -> list[int]:
    """Fourier modes per axis (z, x, y), capped at what the padded axis can hold."""
    want = list(modes) if isinstance(modes, (list, tuple)) else [int(modes)] * 3
    return [max(1, min(int(m), (int(n) + padding) // 2)) for m, n in zip(want, grid_zxy)]


def dt_features(dt: torch.Tensor, dt_ref: float = 1.0) -> torch.Tensor:
    """(B,) days -> (B, 9): [log(dt/dt_ref), sin/cos of 4 octaves]."""
    tau = torch.log(dt / dt_ref)
    f = [tau]
    for k in range(4):
        a = tau * (2.0**k) / 4
        f += [torch.sin(a), torch.cos(a)]
    return torch.stack(f, -1)


def legacy_features(t: torch.Tensor, dt: torch.Tensor, maxT: float) -> torch.Tensor:
    """The Norne encoding, for comparison: [t/maxT, dt/maxT, 0 ...] (B, 9)."""
    z = torch.zeros(t.shape[0], N_DT - 2, device=t.device)
    return torch.cat([(t / maxT)[:, None], (dt / maxT)[:, None], z], 1)


class Spectral3d(nn.Module):
    def __init__(self, c, modes):
        super().__init__()
        self.modes = modes
        s = 1.0 / (c * c)
        self.w = nn.ParameterList(nn.Parameter(s * torch.randn(c, c, *modes, dtype=torch.cfloat)) for _ in range(4))

    def forward(self, x):
        B, C, Z, X, Y = x.shape
        F = torch.fft.rfftn(x, dim=(-3, -2, -1))
        mz, mx, my = min(self.modes[0], max(1, Z // 2)), min(self.modes[1], max(1, X // 2)), min(self.modes[2], Y // 2 + 1)
        out = torch.zeros_like(F)
        e = "bixyz,ioxyz->boxyz"
        w = [p[..., :mz, :mx, :my] for p in self.w]
        out[:, :, :mz, :mx, :my] = torch.einsum(e, F[:, :, :mz, :mx, :my], w[0])
        out[:, :, -mz:, :mx, :my] = torch.einsum(e, F[:, :, -mz:, :mx, :my], w[1])
        out[:, :, :mz, -mx:, :my] = torch.einsum(e, F[:, :, :mz, -mx:, :my], w[2])
        out[:, :, -mz:, -mx:, :my] = torch.einsum(e, F[:, :, -mz:, -mx:, :my], w[3])
        return torch.fft.irfftn(out, s=(Z, X, Y), dim=(-3, -2, -1))


class _UNet3d(nn.Module):
    """U-FNO's local path (Wen et al. 2022, U-FNO for multiphase flow): a small 3-D U-Net with two
    (1, 2, 2) downsamplings (the thin z axis kept), skip connections, back to the input size."""

    def __init__(self, c):
        super().__init__()

        def blk(i, o, s=1):
            return nn.Sequential(nn.Conv3d(i, o, 3, stride=(1, s, s), padding=1), nn.GELU())
        self.e1, self.e2, self.e3 = blk(c, c), blk(c, 2 * c, 2), blk(2 * c, 2 * c, 2)
        self.d2, self.d1 = blk(4 * c, c), blk(2 * c, c)
        self.out = nn.Conv3d(c, c, 1)

    def forward(self, x):
        a = self.e1(x)
        b = self.e2(a)
        u = nn.functional.interpolate(self.e3(b), size=b.shape[-3:], mode="trilinear", align_corners=False)
        u = self.d2(torch.cat([u, b], 1))
        u = nn.functional.interpolate(u, size=a.shape[-3:], mode="trilinear", align_corners=False)
        return self.out(self.d1(torch.cat([u, a], 1)))


class UFNO3d(nn.Module):
    """U-FNO (Wen et al. 2022) for the saturations, on PhysicsNeMo's FNO layers: a
    ``Conv3dFCLayer`` lift, ``layers`` Fourier layers (PhysicsNeMo ``SpectralConv3d`` + a
    ``Conv3dFCLayer`` 1x1 path, as in its FNO encoder), the last ``n_unet`` of them with a U-Net
    path added, and a ``Conv3dFCLayer`` decoder.  Saturation is hyperbolic: its fronts need more
    Fourier modes than pressure and a local path the truncated spectrum cannot give."""

    def __init__(self, cin, n_out, width=32, modes=(6, 24, 24), layers=4, padding=8, n_unet=2, decoder=128):
        super().__init__()
        from physicsnemo.models.layers import Conv3dFCLayer, SpectralConv3d
        self.padding = int(padding)
        self.lift = Conv3dFCLayer(cin, width)
        self.spec = nn.ModuleList(SpectralConv3d(width, width, *[int(v) for v in modes]) for _ in range(layers))
        self.loc = nn.ModuleList(Conv3dFCLayer(width, width) for _ in range(layers))
        self.unet = nn.ModuleList(_UNet3d(width) for _ in range(min(int(n_unet), layers)))
        self.proj = nn.Sequential(Conv3dFCLayer(width, decoder, activation_fn=nn.GELU()), Conv3dFCLayer(decoder, n_out))

    def forward(self, x):
        Z, X, Y = x.shape[-3:]
        h = self.lift(x)
        p = self.padding
        if p:  # non-periodic domain: zero padding at the far side, cropped after (as Norne's FNO)
            h = nn.functional.pad(h, (0, p, 0, p, 0, p))
        L, nu = len(self.spec), len(self.unet)
        for i, (sp, lc) in enumerate(zip(self.spec, self.loc)):
            v = sp(h) + lc(h)
            if i >= L - nu:
                v = v + self.unet[i - (L - nu)](h)
            h = nn.functional.gelu(v) if i < L - 1 else v
        return self.proj(h[..., :Z, :X, :Y])


def sat_box(v):
    """(B, 3, ...) state with the saturation box enforced: Sw, Sg in [0, 1], Sw + Sg <= 1.

    Straight-through: the values are boxed, the gradient passes as if unclamped.  A plain
    clamp gives zero gradient wherever a prediction overshoots below 0 -- for gas, which
    is 0 in almost every cell, that froze Sg at 0 and the gas loss never moved."""
    p, sw_raw, sg_raw = v[:, :1], v[:, 1:2], v[:, 2:3]
    sw, sg = sw_raw.clamp(0, 1), sg_raw.clamp(0, 1)
    excess = (sw + sg - 1).clamp(min=0)
    sw = sw - 0.5 * excess
    sg = sg - 0.5 * excess
    sw = sw_raw + (sw - sw_raw).detach()
    sg = sg_raw + (sg - sg_raw).detach()
    return torch.cat([p, sw, sg], 1)


@dataclass
class InitialStateMeta(ModelMetaData):
    name: str = "resopt_ar_initial_state"
    amp_cpu: bool = False
    amp_gpu: bool = False


def net_static(static, k_max=None):
    """The static channels as the networks see them.  The data keep log10 k_h, log10 k_v (the
    physics loss and the well features read them); with ``k_max`` the networks get Norne's
    permeability input instead, k / maxK on the active cells (norne extract_data: scale_command,
    perm / maxK; the user, 2026-12-06: the actual permeability, not its log)."""
    if not k_max:
        return static
    act = static[:, -1:]
    return torch.cat([torch.pow(10.0, static[:, 0:2]) / float(k_max) * act, static[:, 2:]], 1)


class InitialStateModel(Module):
    """The initial-state model: static fields -> (p_hat, Sw, Sg) at t = 0.

    Equilibration (pressure with depth, saturations from the contacts and capillary
    pressure, which depend on the rock) is a map from the static fields alone, so a new
    rock gets its own initial state without a simulator run.  The same Norne FNOModel
    as the flow map, on the static channels only (log k_h, log k_v, phi, depth, active
    -- and a fault / transmissibility-multiplier channel where a deck has faults)."""

    def __init__(self, n_static: int, width=32, modes=(6, 12, 12), layers=4, grid_zxy=None,
                 padding: int = 8, decoder_layers: int = 6, decoder_size: int = 256, device=None,
                 base=None, k_max=None):
        super().__init__(meta=InitialStateMeta())
        m = fno_modes(grid_zxy, padding, modes) if grid_zxy is not None else list(modes)
        self.arch = dict(n_static=n_static, latent=width, modes=m, layers=layers, padding=padding,
                         decoder_layers=decoder_layers, decoder_size=decoder_size,
                         grid=list(grid_zxy) if grid_zxy is not None else None, k_max=k_max)
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fno = norne_fno_model()(input_dim=n_static, steppi=1, output_shape=3, device=dev,
                                     decoder_layers=decoder_layers, decoder_layer_size=decoder_size,
                                     dimension=3, latent_channels=width, num_fno_layers=layers,
                                     padding=padding, num_fno_modes=m)
        # base = mean simulated initial state of the training runs (as the Peaceman estimate in the
        # well model): the FNO learns only each rock's deviation from it.  A near-constant target
        # learned from scratch stalls -- Norne's relative H1 term divides by its tiny gradient.
        shape = (3, *grid_zxy) if grid_zxy is not None else (3, 1, 1, 1)
        b = torch.zeros(shape) if base is None else torch.as_tensor(base, dtype=torch.float32)
        self.register_buffer("base", b)

    def forward(self, static):
        """static (B, S, Z, X, Y) -> (B, 3, Z, X, Y) scaled initial state, inactive cells 0."""
        return sat_box((self.base[None] + self.fno(net_static(static, self.arch.get("k_max")))) * static[:, -1:])


def build_init(ck: dict, device):
    """The checkpoint's initial-state model, or None for checkpoints without one."""
    if not ck.get("init_net"):
        return None
    a = ck["init_arch"]
    m = InitialStateModel(a["n_static"], width=a["latent"], modes=a["modes"], layers=a["layers"],
                          padding=a["padding"], decoder_layers=a["decoder_layers"],
                          decoder_size=a["decoder_size"], device=str(device),
                          grid_zxy=tuple(a["grid"]) if a.get("grid") else None, k_max=a.get("k_max"))
    m.load_state_dict(ck["init_net"])
    return m.to(device).eval()


def initial_state(net, static, fallback):
    """u at t = 0: the initial-state model's prediction for this rock when the checkpoint
    has one (net.init_model), else ``fallback`` (a simulated initial state)."""
    init = getattr(net, "init_model", None)
    return init(static) if init is not None else fallback


class FlowMap(Module):
    """Inputs per cell: static (n_static) + state (p, Sw, Sg, So = 1 - Sw - Sg) + controls (n_ctrl) + dt features (9).

    ``backbone="fno"`` (default): Norne's FNOModel(input_dim=cin, steppi=1, output_shape=3)
    with its defaults (latent 32, 4 FNO layers, padding 8, 6 x 256 Conv1d decoder);
    ``modes`` is capped per axis by ``fno_modes`` for the grid given in ``grid_zxy``."""

    def __init__(self, n_static: int, n_ctrl: int, width=32, modes=(6, 12, 12), layers=4,
                 backbone: str = "fno", grid_zxy=None, padding: int = 8, decoder_layers: int = 6,
                 decoder_size: int = 256, device=None, split: bool = False, sat_net: str = "fno",
                 modes_s=None, ufno_layers: int = 2, k_max=None, so_in: bool = True):
        super().__init__(meta=FlowMapMeta())
        self.k_max = k_max  # Norne's perm / maxK input (net_static); None: log10 k as stored
        # Norne's state inputs are pressure, Sw, Sg AND So: So = 1 - Sw - Sg rides as a fourth channel
        self.so_in = so_in
        cin = n_static + (4 if so_in else 3) + n_ctrl + N_DT
        self.backbone = backbone
        if backbone == "fno":
            m = fno_modes(grid_zxy, padding, modes) if grid_zxy is not None else list(modes)
            # the saturation network's own modes (split only): fronts need more than pressure
            ms = (fno_modes(grid_zxy, padding, modes_s) if grid_zxy is not None else list(modes_s)) if modes_s else m
            self.arch = dict(backbone="fno", latent=width, modes=m, layers=layers, padding=padding,
                             decoder_layers=decoder_layers, decoder_size=decoder_size, split=split,
                             n_ctrl=n_ctrl, sat_net=sat_net if split else "fno", modes_s=ms, ufno_layers=ufno_layers,
                             k_max=k_max, so_in=so_in)
            dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
            FNOModel = norne_fno_model()

            def fno(n_out, mm=m):
                return FNOModel(input_dim=cin, steppi=1, output_shape=n_out, device=dev,
                                decoder_layers=decoder_layers, decoder_layer_size=decoder_size,
                                dimension=3, latent_channels=width, num_fno_layers=layers,
                                padding=padding, num_fno_modes=mm)
            if split:  # Norne: surrogate_pressure + surrogate_saturation (Sw, Sg)
                self.fno_p = fno(1)
                if sat_net == "ufno":  # U-FNO for the hyperbolic saturations, with their own modes
                    self.fno_s = UFNO3d(cin, 2, width=width, modes=ms, layers=layers, padding=padding,
                                        n_unet=ufno_layers).to(dev)
                else:
                    self.fno_s = fno(2, ms)
            else:      # one trunk for all three (checkpoints from before the split)
                self.fno = fno(3)
        elif backbone == "spectral":  # pre-PhysicsNeMo checkpoints
            self.arch = dict(backbone="spectral", latent=width, modes=list(modes), layers=layers)
            self.lift = nn.Conv3d(cin, width, 1)
            self.spec = nn.ModuleList(Spectral3d(width, modes) for _ in range(layers))
            self.loc = nn.ModuleList(nn.Conv3d(width, width, 1) for _ in range(layers))
            self.norm = nn.ModuleList(nn.GroupNorm(4, width) for _ in range(layers))
            self.proj = nn.Sequential(nn.Conv3d(width, 64, 1), nn.GELU(), nn.Conv3d(64, 3, 1))
        else:
            raise ValueError(f"backbone must be fno or spectral, not {backbone!r}")

    def forward(self, static, u, q, feat):
        """static (B,S,Z,X,Y), u (B,3,Z,X,Y), q (B,Q,Z,X,Y), feat (B,9) -> (B,3,Z,X,Y)."""
        B, _, Z, X, Y = u.shape
        f = feat[:, :, None, None, None].expand(B, N_DT, Z, X, Y)
        uu = torch.cat([u, (1.0 - u[:, 1:2] - u[:, 2:3]).clamp(0.0, 1.0)], 1) if getattr(self, "so_in", False) else u
        x = torch.cat([net_static(static, self.k_max), uu, q, f], 1)
        if self.backbone == "fno":
            if self.arch.get("split"):
                return torch.cat([self.fno_p(x), self.fno_s(x)], 1)
            return self.fno(x)
        h = self.lift(x)
        for s, l, n in zip(self.spec, self.loc, self.norm):
            h = h + nn.functional.gelu(n(s(h) + l(h)))
        return self.proj(h)

    def step(self, static, u, q, dt, mask, feat=None, residual=True):
        """One step with the saturation box enforced: Sw, Sg in [0,1], Sw + Sg <= 1.

        Default: increment map with dt features.  ``feat``/``residual=False`` reproduce
        the legacy Norne formulation (absolute state from [t/maxT, dt/maxT])."""
        f = dt_features(dt) if feat is None else feat
        out = self.forward(static, u, q, f)
        v = (u + out * mask) if residual else out * mask
        return sat_box(v)


# Peaceman head: per-well features (see train.well_features) and outputs
HEAD_FEATS = 8 + 1 + N_DT + 3  # ... + [So, phi, fault multiplier] at the completions (appended last); mean p_hat, Sw, Sg, log k at the completions; rate target; BHP limit;
                           # is_inj; on BHP; T (step end / T_REF); dt_features(dt) -- the flow map's
                           # own 9-term dt encoding [log dt, sin/cos of 4 octaves]
T_REF = 3650.0   # days
HEAD_OUT = 4     # delivered oil, water, gas (scaled by r_scale) and BHP ((bhp - p_ref)/p_scale)


class WellHead(Module):
    """Norne's Peaceman model in per-well form: delivered rates AND bottom-hole pressure.

    From the predicted state at the completions and the well's control (rate target, BHP
    limit, which of the two binds), it gives what the simulator delivers -- the rate falls
    short of the target when the BHP limit binds, and the BHP follows from the rate and
    the cell pressure (Peaceman: q = WI * lambda * (p_cell - p_bhp)).  Shared across
    wells, so it applies to any number of wells and any deck."""

    def __init__(self, n_feat=HEAD_FEATS, width=128, n_out=HEAD_OUT, est=None, on_col: int = 5,
                 backbone: str = "mlp", device=None, bounded: bool = False, drop=None, fno_modes: int = 13):
        super().__init__(meta=WellHeadMeta())
        self.n_feat, self.n_out, self.backbone = n_feat, n_out, backbone
        # drop: (start, stop) of input columns the network never sees (the analytical Peaceman
        # estimate, user 2026-12-04: the well models learn from the state features and NVRS data only)
        self.drop = tuple(drop) if drop else None
        self.fno_modes = int(fno_modes)
        n_in = n_feat - (self.drop[1] - self.drop[0] if self.drop else 0)
        # bounded: rates = Peaceman estimate x exp(2 tanh(c)) (never negative, at most e^2 off the
        # estimate, zero where Peaceman says the phase does not flow), BHP = estimate + tanh(c);
        # c = gate x net(X) with the gate at 0 (ReZero), so training starts exactly at Peaceman and
        # the network can only move away from it where the data say so.  Unbounded (older
        # checkpoints): estimate + net(X), which can go negative and drift far from Peaceman.
        self.bounded = bool(bounded) and est is not None
        if self.bounded:
            self.gate = nn.Parameter(torch.zeros(n_out))
        # Peaceman mode: ``est`` = (start, stop) of the Peaceman estimate's columns in the
        # features; the network then learns the correction to it (output = estimate + net(X))
        self.est = tuple(est) if est else None
        self.on_col = on_col  # the BHP-limit column: 0 means the well has no control this step
        self.pm = None        # resopt.generic_ar.peaceman.PeacemanWells, set by train / build_head
        if backbone == "peaceman":
            # the raw Peaceman well model, nothing learned: rates and BHP are the Peaceman
            # estimate itself (peaceman.PeacemanWells: q = WI * lambda * (p_cell - p_bhp) per phase,
            # the rate target honoured until the BHP limit binds) on the predicted cell states
            if est is None:
                raise ValueError("the raw Peaceman well model needs the Peaceman estimate columns (est)")
            self.f = None
        elif backbone == "fno1d":
            # Norne's Peaceman model (seq_misc_operation_1.py): a 1D FNO over the time axis,
            # sequence to sequence -- modes 13, 5 FNO layers, padding 20, 1 decoder layer.  Shared
            # across wells (each well is a sample), so any number of wells and new wells work
            dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.f = norne_fno_model()(input_dim=n_in, steppi=1, output_shape=n_out, device=dev,
                                       decoder_layers=1, decoder_layer_size=256, dimension=1,
                                       latent_channels=32, num_fno_layers=5, padding=20,
                                       num_fno_modes=self.fno_modes)
        elif backbone == "lstm":
            # sequence to sequence over the time axis as the 1D FNO, but recurrent: a 2-layer
            # LSTM (wells as the batch) and a linear read-out; shared across wells
            self.f = nn.LSTM(n_in, width, num_layers=2, batch_first=False)
            self.dec = nn.Linear(width, n_out)
        else:  # the per-step MLP (older checkpoints)
            self.f = nn.Sequential(nn.Linear(n_in, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                   nn.Linear(width, n_out))

    def forward(self, feats):
        """(n_wells, n_feat) one step, or (T, n_wells, n_feat) a whole schedule -> (..., n_out)."""
        if self.backbone == "peaceman":
            return feats[..., self.est[0]:self.est[1]][..., :self.n_out]
        feats = feats[..., :self.n_feat]  # heads trained before the So / phi / fault columns
        e_in = feats
        if self.drop is not None:
            feats = torch.cat([feats[..., :self.drop[0]], feats[..., self.drop[1]:]], -1)
        if self.backbone == "fno1d":
            seq = feats if feats.dim() == 3 else feats[None]
            T_ = seq.shape[0]
            # the spectral layers need (T + padding 20) // 2 + 1 >= modes: a short schedule is
            # extended by repeating its last step, and the output cropped back to T
            t_min = max(0, 2 * (self.fno_modes - 1) - 20 + 2)
            if T_ < t_min:
                seq = torch.cat([seq, seq[-1:].expand(t_min - T_, -1, -1)], 0)
            out = self.f(seq.permute(1, 2, 0)).permute(2, 0, 1)[:T_]  # wells as batch, time as the 1D axis
            out = out if feats.dim() == 3 else out[0]
        elif self.backbone == "lstm":
            seq = feats if feats.dim() == 3 else feats[None]       # (T, wells, n_feat)
            out = self.dec(self.f(seq)[0])
            out = out if feats.dim() == 3 else out[0]
        else:
            out = self.f(feats)
        if self.est is not None:
            e = e_in[..., self.est[0]:self.est[1]]
            if self.bounded:
                c = self.gate * out
                r = e[..., :3] * torch.exp(2.0 * torch.tanh(c[..., :3]))
                out = torch.cat([r, e[..., 3:] + torch.tanh(c[..., 3:])], -1) if out.shape[-1] > 3 else r
            else:
                out = out + e
        return out


def build_flowmap(ck: dict, device) -> FlowMap:
    """FlowMap for a checkpoint: its saved ``arch`` (PhysicsNeMo FNO, split or not), or the
    legacy spectral trunk for checkpoints saved before the port (no ``arch``)."""
    a = ck.get("arch") or {"backbone": "spectral", "latent": ck.get("width", 32), "modes": [6, 12, 12], "layers": 4}
    nc = a.get("n_ctrl", 2)
    if a["backbone"] == "fno":
        net = FlowMap(ck["n_static"], nc, width=a["latent"], modes=a["modes"], layers=a["layers"],
                      backbone="fno", padding=a["padding"], decoder_layers=a["decoder_layers"],
                      decoder_size=a["decoder_size"], device=str(device), split=a.get("split", False),
                      sat_net=a.get("sat_net", "fno"), modes_s=a.get("modes_s"), ufno_layers=a.get("ufno_layers", 2),
                      k_max=a.get("k_max"), so_in=a.get("so_in", False))
    else:
        net = FlowMap(ck["n_static"], nc, width=a["latent"], modes=tuple(a["modes"]), layers=a["layers"],
                      backbone="spectral")
    net.load_state_dict(ck["net"])
    net = net.to(device)
    DT_FIRST[0] = float(ck.get("dt_first", 0.0) or 0.0)
    # the t = 0 model rides with the flow map, unregistered so net.state_dict() stays the flow map's
    net.__dict__["init_model"] = build_init(ck, device)
    return net


class CCRHead(nn.Module):
    """Clement Etienam's CCR (cluster, classify, regress; Norne moe_ccr.py) as a well model, on
    the GPU and trained inside train.py with the flow maps.  One machine per output (oil, water,
    gas, BHP), as Norne:

      cluster  -- k-means on the joint (min-max x, n_feat * 10 * min-max y) space of the training
                  rows (well, step), K clusters (Norne: 8, at least 200 rows each);
      classify -- a small MLP x -> K logits per output (Norne: XGBoost / random forest), trained
                  with cross-entropy against the k-means labels;
      regress  -- one polynomial expert (degree 2, Norne's degg) per cluster and output, fitted by
                  ridge least squares at the start and refined by back-propagation.

    Prediction routes each row to the expert of the classifier's cluster.  Simple models only (no
    Gaussian process).  Inputs (..., n_feat), outputs (..., n_out) in the labels' scaling."""

    def __init__(self, n_feat, n_out=HEAD_OUT, n_clusters=8, deg=2, width=64, on_col: int = 5, device=None,
                 drop=None, soft: bool = True):
        super().__init__()
        self.n_feat, self.n_out, self.K, self.deg = n_feat, n_out, n_clusters, deg
        self.backbone, self.est, self.bounded, self.on_col, self.pm = "ccr", None, False, on_col, None
        # drop: (start, stop) of input columns left out (the analytical Peaceman estimate)
        self.drop = tuple(drop) if drop else None
        n_feat = n_feat - (self.drop[1] - self.drop[0] if self.drop else 0)
        self.n_in = n_feat
        # soft: the prediction is the classifier's softmax-weighted sum of the experts (user,
        # 2026-12-04); hard (Norne moe_ccr.py): the expert of the argmax cluster only
        self.soft = bool(soft)
        iu = torch.triu_indices(n_feat, n_feat)
        self.register_buffer("iu", iu, persistent=False)
        # degree 3: every product x_i x_j x_k, i <= j <= k
        c3 = torch.combinations(torch.arange(n_feat), 3, with_replacement=True).T if deg >= 3 else torch.zeros(3, 0, dtype=torch.long)
        self.register_buffer("i3", c3, persistent=False)
        self.P = 1 + n_feat + (iu.shape[1] if deg >= 2 else 0) + c3.shape[1]
        self.register_buffer("x_lo", torch.zeros(n_feat))
        self.register_buffer("x_hi", torch.ones(n_feat))
        self.register_buffer("y_lo", torch.zeros(n_out))
        self.register_buffer("y_hi", torch.ones(n_out))
        self.register_buffer("cent", torch.zeros(n_out, n_clusters, n_feat + 1))
        self.cls = nn.Sequential(nn.Linear(n_feat, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, n_out * n_clusters))
        self.W = nn.Parameter(torch.zeros(n_out, n_clusters, self.P))
        if device is not None:
            self.to(device)

    # -- pieces ------------------------------------------------------------------------------
    def _sel(self, x):
        if self.drop is None:
            return x
        return torch.cat([x[..., :self.drop[0]], x[..., self.drop[1]:]], -1)

    def _xn(self, x):
        # inside the training range (Norne's MinMaxScaler): a degree-2 expert must not extrapolate
        # on rolled-out states far from the NVRS ones
        return ((x - self.x_lo) / (self.x_hi - self.x_lo).clamp(min=1e-9)).clamp(0.0, 1.0)

    def _yn(self, y):
        return (y - self.y_lo) / (self.y_hi - self.y_lo).clamp(min=1e-9)

    def _phi(self, xn):
        f = [torch.ones_like(xn[:, :1]), xn]
        if self.deg >= 2:
            f.append(xn[:, self.iu[0]] * xn[:, self.iu[1]])
        if self.deg >= 3:
            f.append(xn[:, self.i3[0]] * xn[:, self.i3[1]] * xn[:, self.i3[2]])
        return torch.cat(f, 1)

    def labels(self, xn, yn):
        """Nearest k-means centre in the joint space, per output: (N, n_out) long."""
        z = torch.cat([xn[:, None, :].expand(-1, self.n_out, -1), (self.n_in * 10.0 * yn)[..., None]], -1)
        return torch.cdist(z.transpose(0, 1), self.cent).argmin(-1).transpose(0, 1)

    # -- fit (the start of training) ------------------------------------------------------------
    @torch.no_grad()
    def fit(self, X, Y, iters=60, n_init=4, ridge=None, seed=0):
        """k-means, ridge experts and the scalers from the training rows X (N, n_feat), Y (N, n_out)."""
        X = self._sel(X)
        g = torch.Generator(device=X.device).manual_seed(seed)
        self.x_lo.copy_(X.amin(0)); self.x_hi.copy_(X.amax(0))
        self.y_lo.copy_(Y.amin(0)); self.y_hi.copy_(Y.amax(0))
        xn, yn = self._xn(X), self._yn(Y)
        K = max(2, min(self.K, X.shape[0] // 200))
        for o in range(self.n_out):
            Z = torch.cat([xn, self.n_in * 10.0 * yn[:, o:o + 1]], 1)
            best = (float("inf"), None)
            for _ in range(n_init):
                C = Z[torch.randperm(Z.shape[0], generator=g, device=Z.device)[:K]].clone()
                for _ in range(iters):
                    lab = torch.cdist(Z, C).argmin(1)
                    oh = torch.nn.functional.one_hot(lab, K).float()
                    cnt = oh.sum(0)
                    C = torch.where(cnt[:, None] > 0, (oh.T @ Z) / cnt.clamp(min=1)[:, None], C)
                inertia = float(((Z - C[lab]) ** 2).sum())
                if inertia < best[0]:
                    best = (inertia, C)
            C = best[1]
            self.cent[o, :K] = C
            self.cent[o, K:] = 1e6  # unused clusters are never nearest
        Phi = self._phi(xn)
        lab = self.labels(xn, yn)
        if ridge is None:  # more terms than rows per cluster at degree 3: a stronger ridge
            ridge = 1e-4 if self.deg <= 2 else 1e-2
        I = torch.eye(self.P, device=X.device)
        for o in range(self.n_out):
            for k in range(self.K):
                sel = lab[:, o] == k
                if int(sel.sum()) < 5:
                    continue
                A = Phi[sel]
                lam = ridge * float(A.pow(2).sum()) / self.P + 1e-8
                self.W[o, k] = torch.linalg.solve(A.T @ A + lam * I, A.T @ yn[sel, o])
        return K

    def fit_classifier(self, X, Y, steps=300, lr=3e-3):
        """Warm the classifier on the k-means labels before the joint training."""
        X = self._sel(X)
        xn, lab = self._xn(X), self.labels(self._xn(X), self._yn(Y))
        opt = torch.optim.Adam(self.cls.parameters(), lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            ce = torch.nn.functional.cross_entropy(self.cls(xn).view(-1, self.K), lab.reshape(-1))
            ce.backward()
            opt.step()
        with torch.no_grad():
            acc = float((self.cls(xn).view(-1, self.n_out, self.K).argmax(-1) == lab).float().mean())
        return acc

    # -- forward -----------------------------------------------------------------------------
    def forward(self, feats, y=None):
        """(..., n_feat) -> (..., n_out).  With y (labels, same leading shape): rows go to their
        k-means cluster (training the experts); without, to the classifier's cluster."""
        feats = feats[..., :self.n_feat]  # heads trained before the So / phi / fault columns
        sh = feats.shape[:-1]
        x = self._sel(feats.reshape(-1, self.n_feat))
        xn = self._xn(x)
        E = torch.einsum("np,okp->nok", self._phi(xn), self.W)        # (N, n_out, K) every expert
        if y is None and self.soft:
            # soft inference: experts weighted by the classifier's softmax probabilities
            w = torch.softmax(self.cls(xn).view(-1, self.n_out, self.K), -1)
            yn = (E * w).sum(-1)
        else:
            if y is None:
                route = self.cls(xn).view(-1, self.n_out, self.K).argmax(-1)
            else:
                route = self.labels(xn, self._yn(y.reshape(-1, self.n_out)))
            yn = E.gather(-1, route[..., None])[..., 0]
        if not self.training:  # predictions stay in (a margin about) the labels' range
            yn = yn.clamp(-0.1, 1.1)
        out = yn * (self.y_hi - self.y_lo) + self.y_lo
        return out.reshape(*sh, self.n_out)

    def ce(self, feats, y, mask):
        """Masked cross-entropy of the classifier against the k-means labels."""
        x = self._sel(feats.reshape(-1, self.n_feat))
        xn = self._xn(x)
        lab = self.labels(xn, self._yn(y.reshape(-1, self.n_out)))
        ce = torch.nn.functional.cross_entropy(self.cls(xn).view(-1, self.K), lab.reshape(-1),
                                               reduction="none").view(-1, self.n_out)
        m = mask.reshape(-1, 1).expand_as(ce)
        return (ce * m).sum() / m.sum().clamp(min=1.0)

    def arch(self):
        return {"n_feat": self.n_feat, "n_out": self.n_out, "backbone": "ccr", "n_clusters": self.K,
                "deg": self.deg, "on_col": self.on_col, "est": None, "bounded": False, "drop": self.drop,
                "soft": self.soft}


def build_head(ck: dict, device) -> WellHead:
    h = ck.get("head_arch", {"n_feat": 6, "n_out": 3})
    if h.get("backbone") == "ccr":
        head = CCRHead(h["n_feat"], h["n_out"], n_clusters=h.get("n_clusters", 8), deg=h.get("deg", 2),
                       on_col=h.get("on_col", 5), device=device, drop=h.get("drop"), soft=h.get("soft", False))
    else:
        head = WellHead(n_feat=h["n_feat"], n_out=h["n_out"], est=h.get("est"), on_col=h.get("on_col", 5),
                        backbone=h.get("backbone", "mlp"), device=str(device), bounded=h.get("bounded", False),
                        drop=h.get("drop"), fno_modes=h.get("fno_modes", 13))
    head.load_state_dict(ck["head"])
    head.pm = None  # plain completion features (train.well_features without pm) unless the checkpoint has Peaceman
    if ck.get("peaceman"):
        from .peaceman import PeacemanWells
        p = ck["peaceman"]
        head.pm = PeacemanWells(p["out"], p["field"], p["case"])
        head.pm.est_model = p.get("est_model", "legacy")
        head.pm.paths["est_model"] = head.pm.est_model
    return head.to(device)


# the first report step from t = 0 (pressure falls ~1400 psi in it) is taken in sub-steps of at
# most DT_FIRST days; set by train.py (--dt-first) and by build_flowmap from the checkpoint
DT_FIRST = [0.0]


def substeps(dt: float, dt_max: float, t0=None) -> list[float]:
    cap = dt_max
    if t0 is not None and abs(float(t0)) < 1e-9 and DT_FIRST[0] > 0:
        cap = min(dt_max, DT_FIRST[0])
    m = max(1, math.ceil(dt / cap - 1e-9))
    return [dt / m] * m
