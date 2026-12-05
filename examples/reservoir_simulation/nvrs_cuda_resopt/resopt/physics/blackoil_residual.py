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

"""Discrete fully implicit black-oil residual for physics-informed training.

This replaces the PINO residual in ``norne/src/forward/binaries_extract.py::Black_oil``
(see ``docs/norne_physics_review.md`` for the defects it corrects).

The residual is the same TPFA equation OPM Flow and NVRS-CUDA solve, so the
loss is zero exactly at the discrete solution the training data came from:

    R_a,i = V_i/dt [(phi b_a S_a)^{n+1} - (phi b_a S_a)^n]_i
            + sum_{j in N(i)} T_ij (b_a lambda_a)^up (Phi_a,i - Phi_a,j)
            + q_a,i                                   (a = w, o)
    R_g,i = V_i/dt [(phi (b_g S_g + R_s b_o S_o))^{n+1} - (.)^n]_i
            + sum_j T_ij [(b_g lambda_g)^up dPhi_g + (R_s b_o lambda_o)^up dPhi_o]
            + q_g,i

with b = 1/B, lambda = k_r/mu, Phi = p - rho g z, upstream weighting by the sign
of the potential difference, and q > 0 for production (surface units).

All arrays are torch tensors over *active cells* (flattened), so corner-point
geometry is handled through the connection list (i, j, T_ij) read from the
OPM/NVRS INIT file rather than through a finite-difference stencil.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

G_FIELD = 0.00694  # psi/ft per (lb/ft3)  (rho [lb/ft3] * g -> psi/ft)
G_METRIC = 0.0980665e-3  # bar/m per (kg/m3)


@dataclass
class PVTTable:
    """Piecewise-linear PVT in pressure (from PVTO/PVDG/PVTW, saturated branch)."""

    p: torch.Tensor  # (n,) increasing
    bo: torch.Tensor  # 1/B_o
    bg: torch.Tensor  # 1/B_g
    rs: torch.Tensor  # R_s
    mu_o: torch.Tensor
    mu_g: torch.Tensor
    bw_ref: float = 1.0 / 1.03  # 1/B_w at p_ref
    cw: float = 4.0e-5
    p_ref_w: float = 270.0
    mu_w: float = 0.318

    def __call__(self, p: torch.Tensor) -> dict[str, torch.Tensor]:
        def interp(y: torch.Tensor) -> torch.Tensor:
            idx = torch.clamp(torch.searchsorted(self.p, p) - 1, 0, self.p.numel() - 2)
            x0, x1 = self.p[idx], self.p[idx + 1]
            w = ((p - x0) / (x1 - x0)).clamp(0.0, 1.0)
            return y[idx] + w * (y[idx + 1] - y[idx])

        x = self.cw * (p - self.p_ref_w)
        return {
            "bo": interp(self.bo),
            "bg": interp(self.bg),
            "rs": interp(self.rs),
            "mu_o": interp(self.mu_o),
            "mu_g": interp(self.mu_g),
            # ECLIPSE PVTW: B_w = B_w,ref / (1 + x + x^2/2)
            "bw": self.bw_ref * (1.0 + x + 0.5 * x * x),
            "mu_w": torch.full_like(p, self.mu_w),
        }


@dataclass
class RelPerm:
    """Tabulated two-phase curves combined by Stone I or Stone II (documented, not Corey)."""

    sw: torch.Tensor
    krw: torch.Tensor
    krow: torch.Tensor
    sg: torch.Tensor
    krg: torch.Tensor
    krog: torch.Tensor
    swc: float
    sorw: float
    model: str = "stone2"

    @staticmethod
    def _interp(x, xp, fp):
        idx = torch.clamp(torch.searchsorted(xp, x) - 1, 0, xp.numel() - 2)
        w = ((x - xp[idx]) / (xp[idx + 1] - xp[idx])).clamp(0.0, 1.0)
        return fp[idx] + w * (fp[idx + 1] - fp[idx])

    def __call__(self, sw: torch.Tensor, sg: torch.Tensor):
        sw = sw.clamp(0.0, 1.0)
        sg = sg.clamp(0.0, 1.0)
        krw = self._interp(sw, self.sw, self.krw)
        krow = self._interp(sw, self.sw, self.krow)
        krg = self._interp(sg, self.sg, self.krg)
        krog = self._interp(sg, self.sg, self.krog)
        krocw = self.krow[0].clamp(min=1e-12)
        if self.model == "stone2":
            # Stone II (Aziz & Settari normalisation)
            kro = krocw * ((krow / krocw + krw) * (krog / krocw + krg) - (krw + krg))
        else:
            # Stone I
            so = (1.0 - sw - sg).clamp(min=0.0)
            den = 1.0 - self.swc - self.sorw
            so_s = ((so - self.sorw) / den).clamp(0.0, 1.0)
            sw_s = ((sw - self.swc) / den).clamp(0.0, 1.0 - 1e-6)
            sg_s = (sg / den).clamp(0.0, 1.0 - 1e-6)
            kro = so_s * krow * krog / (krocw * (1.0 - sw_s) * (1.0 - sg_s))
        return krw, kro.clamp(min=0.0), krg


@dataclass
class Grid:
    """Active-cell connectivity (from INIT: PORV, TRANX/Y/Z, NNC; DEPTH)."""

    pore_volume: torch.Tensor  # (nc,) reference pore volume
    depth: torch.Tensor  # (nc,)
    conn_i: torch.Tensor  # (nf,) long
    conn_j: torch.Tensor  # (nf,) long
    trans: torch.Tensor  # (nf,) includes MULTFLT fault multipliers
    rock_c: float = 0.0  # rock compressibility
    p_ref_rock: float = 0.0
    gravity: float = G_METRIC


def _phase_flux(T, b_lam_i, b_lam_j, dphi):
    up = torch.where(dphi >= 0, b_lam_i, b_lam_j)
    return T * up * dphi


def blackoil_residual(
    p1: torch.Tensor,
    sw1: torch.Tensor,
    sg1: torch.Tensor,
    p0: torch.Tensor,
    sw0: torch.Tensor,
    sg0: torch.Tensor,
    dt: torch.Tensor | float,
    grid: Grid,
    pvt: PVTTable,
    kr: RelPerm,
    q: dict[str, torch.Tensor] | None = None,
    rho_sc: tuple[float, float, float] = (859.5, 1033.0, 0.854),
) -> dict[str, torch.Tensor]:
    """Return per-cell residuals ``{'w','o','g'}`` in surface volume per time.

    ``q`` holds signed surface well rates per cell (production > 0).
    ``rho_sc`` = (oil, water, gas) surface densities, kg/m3 (Norne defaults).
    """

    def acc(p, sw, sg):
        pr = pvt(p)
        phi_pv = grid.pore_volume * (1.0 + grid.rock_c * (p - grid.p_ref_rock))
        so = 1.0 - sw - sg
        return (
            phi_pv * pr["bw"] * sw,
            phi_pv * pr["bo"] * so,
            phi_pv * (pr["bg"] * sg + pr["rs"] * pr["bo"] * so),
        )

    aw1, ao1, ag1 = acc(p1, sw1, sg1)
    aw0, ao0, ag0 = acc(p0, sw0, sg0)

    pr = pvt(p1)
    krw, kro, krg = kr(sw1, sg1)
    lw = pr["bw"] * krw / pr["mu_w"]
    lo = pr["bo"] * kro / pr["mu_o"]
    lg = pr["bg"] * krg / pr["mu_g"]
    lrs = pr["rs"] * lo

    rho_o = pr["bo"] * (rho_sc[0] + pr["rs"] * rho_sc[2])
    rho_w = pr["bw"] * rho_sc[1]
    rho_g = pr["bg"] * rho_sc[2]

    i, j = grid.conn_i, grid.conn_j
    dz = grid.depth[i] - grid.depth[j]
    g = grid.gravity

    def dphi(rho):
        rho_f = 0.5 * (rho[i] + rho[j])
        return (p1[i] - p1[j]) - rho_f * g * dz

    dpw, dpo, dpg = dphi(rho_w), dphi(rho_o), dphi(rho_g)
    T = grid.trans
    Fw = _phase_flux(T, lw[i], lw[j], dpw)
    Fo = _phase_flux(T, lo[i], lo[j], dpo)
    Fg = _phase_flux(T, lg[i], lg[j], dpg) + _phase_flux(T, lrs[i], lrs[j], dpo)

    def div(F):
        out = torch.zeros_like(p1)
        out.index_add_(0, i, F)
        out.index_add_(0, j, -F)
        return out

    r = {
        "w": (aw1 - aw0) / dt + div(Fw),
        "o": (ao1 - ao0) / dt + div(Fo),
        "g": (ag1 - ag0) / dt + div(Fg),
    }
    if q is not None:
        for k in r:
            if k in q:
                r[k] = r[k] + q[k]
    return r


def residual_loss(res: dict[str, torch.Tensor], grid: Grid, dt, pvt_ref_b=(1.0, 1.0, 1.0e-2)):
    """Mean squared residual, scaled by a *fixed* physical constant per phase.

    Scale = PV_i * b_ref / dt, i.e. the residual is a fraction of the cell's
    pore volume per step. No per-batch min-max: the loss is zero iff R = 0.
    """
    loss = 0.0
    for k, b in zip(("w", "o", "g"), pvt_ref_b):
        s = grid.pore_volume * b / dt
        loss = loss + torch.mean((res[k] / s) ** 2)
    return loss
