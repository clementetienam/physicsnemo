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

"""Physics loss for the generic autoregressive surrogate.

The residual is the corrected black-oil ``Black_oil_seq`` of the Norne workflow
(norne/src/forward/tpfa_residual.py, mirrored in resopt/physics/grid_residual.py):
conservative TPFA face fluxes with upstream mobilities, deck PVT per cell, Stone II
relative permeability from the deck's SWOF/SGOF, gravity, rock compressibility, and
the accumulation differenced over the step.  This module only adapts it to the
generic surrogate's tensors:

  * state u = (p_hat, Sw, Sg) with p_hat = (p - p_ref)/p_scale, NVRS output in FIELD
    units (psia) -> bar; static = (log10 kx, log10 kz, phi, depth, active)
  * controls q = signed log1p(rate/q_scale * 10) per cell (producer liquid, injector
    water, stb/day) -> sm3/day; with the 4-channel target controls, channel 1 is the
    injector's rate TARGET (= what it delivers below its BHP limit) and channel 2 marks
    producers on BHP control; producer completions are masked (their BHP-limited
    split is the well head's job), injector completions carry the water source
  * cell sizes and PVT/relperm come from the case decks (FIELD.DATA METRIC tables, the
    run deck's SWOF/SGOF), so the residual is the equation NVRS-CUDA solves

``residual(...)`` returns the three scaled residuals (reservoir-volume balance, water,
free gas) as fractions of each cell's pore volume per step, so 0 means exact
conservation, independent of batch statistics.  The equation is backward Euler at the
end of the step: it is exact for a simulator substep and only approximate across a
long report step, so the training loss applies it to short steps (``dt_phys``) that
the dt-conditioned map takes from any state, labelled or not.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch

from resopt.physics import grid_residual as gr

PSI_TO_BAR = 1.0 / 14.5038
STB_TO_SM3 = 0.158987
FT_TO_M = 0.3048
MSCF_TO_SM3 = 28.3168  # 1 Mscf = 28.3168 sm3


def _table(text, key):
    m = re.search(rf"^\s*{key}\s*\n(.*?)^\s*/", text, flags=re.M | re.S)
    if not m:
        raise ValueError(f"{key} not found")
    rows = [[float(v) for v in ln.split("--")[0].split()] for ln in m.group(1).splitlines()]
    return torch.tensor([r for r in rows if len(r) >= 3], dtype=torch.float32)


def _dims_from_deck(text):
    def vec(key):
        m = re.search(rf"^\s*{key}\s*\n\s*(\d+)\*([\d.eE+-]+)", text, flags=re.M)
        return float(m.group(2)) if m else None
    return vec("DXV"), vec("DYV"), vec("DZV")


class Physics:
    """Black-oil residual for one case (grid, PVT, relperm), on the surrogate's tensors."""

    def __init__(self, field_deck: Path, run_deck: Path, scales, rs_max: float | None = None, kv_kh: float = 0.1):
        field_deck, run_deck = Path(field_deck), Path(run_deck)
        from .eclio import _expand
        ftxt = "\n".join(_expand(field_deck))  # with its INCLUDE files (Norne keeps PVT, SCAL there)
        self.metric = bool(re.search(r"^\s*METRIC\b", ftxt, flags=re.M))
        # PVT: the field deck's own tables (an INCLUDE file holding PVTO on corner-point decks)
        pvt_src = field_deck
        if not re.search(r"^\s*PVTO\b", field_deck.read_text(errors="replace"), flags=re.M):
            pvt_src = next((p for p in sorted(field_deck.parent.glob("*.INC"))
                            if re.search(r"^\s*PVTO\b", p.read_text(errors="replace"), flags=re.M)), field_deck)
        self.pvt = gr.read_deck_pvt(pvt_src)  # METRIC field deck tables
        if rs_max is None:
            m = re.search(r"^\s*RSVD\s*\n\s*[\d.eE+-]+\s+([\d.eE+-]+)", ftxt, flags=re.M)
            rs_max = float(m.group(1)) if m else None
        self.pvt.rs_max = rs_max
        # relative permeability: the run deck's SWOF / SGOF (what NVRS-CUDA solves with), else the field's
        rtxt = run_deck.read_text(errors="replace") if run_deck.exists() else ""
        src = rtxt if re.search(r"^\s*SWOF\b", rtxt, flags=re.M) else ftxt
        self.swof, self.sgof = _table(src, "SWOF"), _table(src, "SGOF")
        dx, dy, dz = _dims_from_deck(ftxt)
        egrid = next(iter(sorted(field_deck.parent.glob(f"{field_deck.stem}*.EGRID"))), None)
        if dx is None and egrid is not None:
            # corner-point grid (Norne): per-cell DX / DY / DZ from the EGRID, NTG and MULTZ from the
            # deck (grid_residual.deck_geometry).  The vertical permeability comes from the run's PERMZ
            # (the INIT holds the deck's PERMZ multipliers), so kv_kh stays per cell from the static
            self.geom = gr.deck_geometry(egrid, field_deck)
            self.geom.kv_kh = 1.0
            self.geom.gravity = True
        else:
            self.geom = gr.GridGeometry(dx=dx, dy=dy, dz=dz, kv_kh=1.0, gravity=True)
        self.s = scales

    def kr(self, sw, sg):
        return gr.stone2_tables(sw, sg, self.swof, self.sgof)

    def _rate(self, q):
        """Surrogate control channel -> sm3/day per cell (inverse of dataset.scaled)."""
        r = torch.sign(q) * torch.expm1(q.abs()) * self.s.q_scale / 10.0
        return r * STB_TO_SM3

    def _pressure(self, u, act):
        return (u[:, 0] * self.s.p_scale + self.s.p_ref) * PSI_TO_BAR * act + (1 - act) * 1.0

    def residual(self, static, u0, u1, q, dt):
        """static (B,S,Z,X,Y); u0, u1 (B,3,Z,X,Y) scaled states; q (B,2,Z,X,Y) controls;
        dt (B,) days.  Returns dict of (B,Z,X,Y) scaled residuals and the equation mask."""
        act = static[:, -1]
        kx = torch.pow(10.0, static[:, 0]) * act
        kz = torch.pow(10.0, static[:, 1]) * act
        phi = static[:, 2] * act
        p0, p1 = self._pressure(u0, act), self._pressure(u1, act)
        qw = self._rate(q[:, 1]).clamp(min=0)
        # gas injection (control channel 4, Mscf/day -> sm3/day): its own source in the gas balance
        qg = (self._rate(q[:, 4]) / STB_TO_SM3 * MSCF_TO_SM3).clamp(min=0) if q.shape[1] > 4 else None
        # the member's fault multipliers (static channel 4 when the runs carry them), on the faces
        fault = static[:, 4] * act + (1 - act) if static.shape[1] >= 6 else torch.ones_like(kx)
        # producers: a rate target or (on BHP control) only a BHP channel
        prod = ((q[:, 0].abs() > 0) | ((q[:, 2] > 0) if q.shape[1] > 2 else False)).float()
        geom = gr.GridGeometry(dx=self.geom.dx, dy=self.geom.dy, dz=self.geom.dz,
                               kv_kh=(kz / kx.clamp(min=1e-6))[:, None], ntg=self.geom.ntg,
                               multz=self.geom.multz, gravity=True)
        add = lambda x: x[:, None]  # noqa: E731  (B,1,Z,X,Y): T = 1 step per sample
        dtt = dt.reshape(-1, 1, 1, 1, 1)
        res, pv, _, pr = gr.blackoil_residual_grid(
            add(p1), add(u1[:, 1]), add(u1[:, 2]), add(p0), add(u0[:, 1]), add(u0[:, 2]), dtt,
            add(kx), add(phi), add(fault), add(act), self.pvt, self.kr, geom,
            qw_inj=add(qw), qg_inj=add(qg) if qg is not None else None, well_mask=None)
        act5 = add(act)
        sc = gr.scaled_residuals(res, pv, act5, pr, dtt, self.pvt)
        sc = {k: v[:, 0] for k, v in sc.items()}
        # Injectors: the simulator splits the rate over the completions by kh and mobility,
        # the control map spreads it evenly, so only the column total is a constraint:
        # sum_z R / sum_z PV/dt on every completion of the column (vertical wells).
        inj = ((qw > 0) | (qg > 0)).float() if qg is not None else (qw > 0).float()
        if bool(inj.any()):
            scale = (pv[:, 0] / dtt[:, 0]).clamp(min=1e-6)
            cols = inj.amax(1, keepdim=True)  # (B,1,X,Y)
            den = (scale * inj).sum(1, keepdim=True).clamp(min=1e-6)
            for k in sc:
                tot = (sc[k] * scale * inj).sum(1, keepdim=True) / den
                sc[k] = torch.where(inj > 0, tot.expand_as(sc[k]) * cols, sc[k])
        # Producers: the BHP-limited split between phases is the well head's job
        mask = act * (1.0 - prod)
        return {k: v * mask for k, v in sc.items()}, mask

    def loss(self, static, u0, u1, q, dt, w=(1.0, 1.0, 1.0), delta=0.05):
        """Huber of the scaled residuals: quadratic up to ``delta`` (5 % of a cell's pore
        volume per step), linear beyond, so a wild early rollout cannot swamp the data."""
        sc, m = self.residual(static, u0, u1, q, dt)
        n = m.sum().clamp(min=1.0)

        def hub(r):
            a = r.abs()
            return torch.where(a < delta, r * r, 2 * delta * a - delta * delta)
        terms = [(hub(sc[k]) * m).sum() / n for k in ("pressured", "saturationd", "gasd")]
        return sum(wi * t for wi, t in zip(w, terms)), [float(t.detach()) for t in terms]
