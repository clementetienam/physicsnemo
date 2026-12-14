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
"""Analytical well model for ANY deck (2026-12-14).  A separate implementation: utils/well_analytic.py
(the Norne model the workflow uses) is not modified and stays the default.

GenericAnalyticWells has the same equations, inputs and outputs as AnalyticWells (NVRS-CUDA's
rate-controlled producer: Peaceman WI, SWOF / SGOF with three-point end-point scaling and Carlson
hysteresis, saturated PVTO / PVTG / PVTW, WCONHIST RESV or ORAT control, BHP solved by bisection,
wellbore head).  What changes is where the numbers come from: every Norne constant of AnalyticWells
is read from the deck by utils/deck_reader.py.

    Norne model (AnalyticWells)                     here
    FULLNORNE.DATA, NORPT_NOKH.SCH, SCAL_NORNE.INC,  the deck passed in, INCLUDEs followed
    PVT-WET-GAS.INC, relperm.dat by name
    FULLNORNE2.EGRID                                 <deck>.EGRID, the one *.EGRID beside it, NVRS_EGRID,
                                                     or the deck's COORD / ZCORN or DX / DY / DZ / TOPS
    SWL per layer (rate_split_check.SWL_LAYER)       SWL per cell from the deck
    SWCR = SWL + 0.08, SGCR 0.03, SOWCR 0.13,        every end point per cell from the deck
    SOGCR 0.07, SWU 1, SGL 0, SGU = 1 - SWL,         (EQUALS / COPY / ADD / MULTIPLY / data), table
    ISGCR 0.22                                       ends where unset, I* = drainage where unset
    KRW 0.5 / KRG 0.95 x relperm.dat (box 1 46 1 112) KRW / KRG per cell from the deck, any box
    PERMZ multiplier per layer (box 1 46 1 112)      PERMZ / PERMX per cell from the deck, any box
    densities 859.5 / 1033 / 0.854                   DENSITY, region 1
    corrector time feature step / 246                step / (report steps - 1)

Shapes are those of AnalyticWells:
    predict(perm (N, nx, ny, nz) mD, P bar, SW, SG (N, A, nx, ny, nz), days (A,)) -> (N, A', 3 N_pr) sm3/day
    blocks oil | water | gas, N_pr = number of producers passed in.

Not covered yet (DeckReader.unsupported; strict=True refuses such a deck): FIELD / LAB units,
PVDO / PVDG / PVCDO, SWFN / SGFN / SOF3, more than one SATNUM / PVTNUM region, multi-segment wells,
WPIMULT.  Producer controls other than RESV / ORAT (BHP, LRAT, THP) are treated as shut, as in
AnalyticWells.

Acceptance (run on the GPU, not on the CPU): on a new deck, these rates on NVRS-CUDA's own states must
reach R2 >= 0.99 per quantity against NVRS-CUDA's rates before the model enters the well-model
comparison or placement; on Norne they must equal AnalyticWells' (check_generic_analytic.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from utils.deck_reader import DeckReader  # noqa: E402
from utils.well_analytic import G_BAR, AnalyticWells  # noqa: E402


def default_deck():
    """custom.DECK of conf/DECK_CONFIG.yaml, resolved from src/."""
    import re
    txt = (SRC / "conf" / "DECK_CONFIG.yaml").read_text(errors="ignore")
    m = re.search(r"^\s*DECK:\s*['\"]?([^'\"#\s]+)", txt, re.M)
    if not m:
        raise ValueError("custom.DECK not found in conf/DECK_CONFIG.yaml")
    return (SRC / m.group(1)).resolve()


class GenericAnalyticWells(AnalyticWells):
    def __init__(self, wells, device, deck=None, egrid=None, workdir=None, strict=True, reader=None):
        """wells: producer names in the order of the rate columns; deck: the run's .DATA (default
        DECK_CONFIG custom.DECK; a forecast passes its own deck); egrid: optional grid file."""
        from peaceman_check import compdat_by_step, read_pvt, read_table
        from rate_split_check import control_modes, table_ends
        from utils.well_perwell import schedule_controls
        self.dev = torch.device(device)
        self.wells = list(wells)
        self.reader = rd = reader or DeckReader(deck or default_deck(), workdir=workdir)
        if rd.unsupported:
            msg = "deck features the analytical model does not cover: " + "; ".join(rd.unsupported)
            if strict:
                raise NotImplementedError(msg)
            import warnings
            warnings.warn(msg)
        f64 = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64, device=self.dev)  # noqa: E731
        swof, sgof = read_table(rd.props_file, "SWOF"), read_table(rd.props_file, "SGOF")
        self.T = {k: f64(v) for k, v in (("sw", swof[:, 0]), ("krw", swof[:, 1]), ("krow", swof[:, 2]),
                                         ("sg", sgof[:, 0]), ("krg", sgof[:, 1]), ("krog", sgof[:, 2]))}
        self.E = {k: float(v) for k, v in table_ends(swof, sgof).items()}
        pvto, pvtg, pvtw = read_pvt(rd.props_file)
        self.pvto, self.pvtg, self.pvtw = f64(pvto), f64(pvtg), [float(v) for v in pvtw[:4]]
        self.rho_o, self.rho_w, self.rho_g = rd.density
        dx, dy, dz, act, zc = rd.geometry(egrid)
        nx, ny, nz = act.shape
        if (nx, ny, nz) != tuple(rd.dims):
            raise ValueError(f"grid {act.shape} does not match the deck DIMENS {rd.dims}")
        self.shape = (nx, ny, nz)
        sch = rd.schedule_file
        ctrl = schedule_controls(str(sch), self.wells)
        nS = len(ctrl)
        comps = compdat_by_step(sch, nS)
        modes = control_modes(sch, self.wells, nS)
        U, key = [], {}
        for s in range(nS):
            for w_i, w in enumerate(self.wells):
                for c in comps[s].get(w, []):
                    k = (w_i,) + tuple(c)
                    if k not in key:
                        key[k] = len(U)
                        U.append(k)
        if not U:
            raise ValueError("no completion of the given producers in the deck SCHEDULE")
        self.nU = len(U)
        opn = np.zeros((nS, self.nU), bool)
        for s in range(nS):
            for w_i, w in enumerate(self.wells):
                for c in comps[s].get(w, []):
                    opn[s, key[(w_i,) + tuple(c)]] = True
        self.U = U
        I, J, K = (np.asarray([u[q] for u in U]) for q in (1, 2, 3))
        self.I, self.J, self.K = I, J, K
        self.wid = torch.as_tensor(np.asarray([u[0] for u in U]), device=self.dev)
        self.dirc = torch.as_tensor([{"X": 0, "Y": 1}.get(u[4], 2) for u in U], device=self.dev)
        self.rw = f64([0.5 * u[5] for u in U])
        self.cdx, self.cdy, self.cdz = f64(dx[I, J, K]), f64(dy[I, J, K]), f64(dz[I, J, K])
        self.cz = f64(zc[I, J, K])
        # per-cell end points, kr maxima and kz / kx (Norne: per-layer constants in AnalyticWells)
        dr, im = rd.end_points(self.E)
        krw = rd.kr_max("KRW", float(swof[-1, 1]))
        krg = rd.kr_max("KRG", float(sgof[-1, 1]))
        self.cells = {"dx": dx, "dy": dy, "dz": dz, "zc": zc, "kz": rd.kz_ratio, "krw": krw, "krg": krg,
                      "ep": dr, "iep": im}
        self._set_cells(I, J, K)
        self.grid = {"dx": dx, "dy": dy, "dz": dz, "zc": zc, "kz": rd.kz_ratio, "krw": krw, "krg": krg}
        self.bhp_min = None
        self.open = torch.as_tensor(opn, device=self.dev)
        self.ctrl = f64(ctrl)                                          # (S, W, 4) orat wrat grat open
        self.mode = torch.as_tensor([[{"RESV": 1, "ORAT": 2}.get(modes[s].get(w, ""), 0) for w in self.wells]
                                     for s in range(nS)], device=self.dev)
        self.nS = nS
        self.act = act
        self.deck = rd.deck

    def _set_cells(self, I, J, K):
        f64 = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64, device=self.dev)  # noqa: E731
        c = self.cells
        self.ep = {k.lower(): f64(v[I, J, K]) for k, v in c["ep"].items()}
        self.iep = {k.lower(): f64(v[I, J, K]) for k, v in c["iep"].items()}
        self.swl = self.ep["swl"]
        self.kzm = f64(c["kz"][I, J, K])
        self.krw_e, self.krg_e = f64(c["krw"][I, J, K]), f64(c["krg"][I, J, K])

    # ── relative permeability: AnalyticWells.relperm with per-cell deck end points ─────────────
    def relperm(self, Sw, Sg, sg_hy, sw_ow_hy):
        from rate_split_check import map_sat3
        T, E = self.T, self.E
        swl = self.ep["swl"].expand_as(Sw)
        d_ = {k: v.expand_as(Sw) for k, v in self.ep.items()}
        i_ = {k: v.expand_as(Sw) for k, v in self.iep.items()}
        c = lambda v: torch.full_like(Sw, v)  # noqa: E731
        tsw_lo, tsw_cr, tsw_up = c(E["sw_lo"]), c(E["sw_cr"]), c(E["sw_up"])
        tsg_lo, tsg_cr, tsg_up = c(E["sg_lo"]), c(E["sg_cr"]), c(E["sg_up"])
        tsowcr, tsogcr = c(E["so_wcr"]), c(E["so_gcr"])

        def inv1(y, xlo, xhi, tlo, thi):
            d = thi - tlo
            return torch.where(d > 1e-12, xlo + (y - tlo) * (xhi - xlo) / torch.clamp(d, min=1e-12), xlo)

        def inv3(y, x1, x2, x3, t1, t2, t3):
            ok = (x2 > x1 + 1e-12) & (x3 > x2 + 1e-12) & (t2 >= t1) & (t3 >= t2)
            first = (y < t2) | ((t2 > t1) & (y <= t2))
            return torch.where(ok, torch.where(first, inv1(y, x1, x2, t1, t2), inv1(y, x2, x3, t2, t3)),
                               inv1(y, x1, x3, t1, t3))
        sw = torch.maximum(Sw, swl)
        Sw_ow = sw + Sg
        hg, ho = Sg < sg_hy, Sw_ow > sw_ow_hy
        tab = map_sat3(sg_hy, d_["sgcr"], 1 - d_["sogcr"] - swl, d_["sgu"], tsg_cr, 1 - tsogcr - tsw_lo, tsg_up)
        imb = inv3(tab, i_["sgcr"], 1 - i_["sogcr"] - swl, i_["sgu"], tsg_cr, 1 - tsogcr - tsw_lo, tsg_up)
        Sg_c = torch.where((sg_hy > d_["sgcr"]) & hg, Sg + (imb - sg_hy), Sg)
        tab = map_sat3(sw_ow_hy, swl, d_["swcr"], 1 - d_["sowcr"], tsw_lo + tsg_lo, tsw_cr + tsg_lo, 1 - tsowcr)
        imb = inv3(tab, swl, i_["swcr"], 1 - i_["sowcr"], tsw_lo + tsg_lo, tsw_cr + tsg_lo, 1 - tsowcr)
        Sw_ow_c = torch.where((sw_ow_hy < 2) & ho, Sw_ow + (imb - sw_ow_hy), Sw_ow)
        ge = {k: torch.where(hg, i_[k], d_[k]) for k in d_}
        oe = {k: torch.where(ho, i_[k], d_[k]) for k in d_}
        e = d_
        Sw_w = map_sat3(Sw, e["swcr"], 1 - e["sowcr"] - e["sgl"], e["swu"], tsw_cr, 1 - tsowcr - tsg_lo, tsw_up)
        Sg_g = map_sat3(Sg_c, ge["sgcr"], 1 - ge["sogcr"] - ge["swl"], ge["sgu"], tsg_cr, 1 - tsogcr - tsw_lo, tsg_up)
        Sw_o = map_sat3(Sw_ow_c, oe["swl"] + oe["sgl"], oe["swcr"] + oe["sgl"], 1 - oe["sowcr"],
                        tsw_lo + tsg_lo, tsw_cr + tsg_lo, 1 - tsowcr)
        Sg_o = map_sat3(Sg + sw - swl, e["sgl"], e["sgcr"], 1 - swl - e["sogcr"], tsg_lo, tsg_cr,
                        1 - tsw_lo - tsogcr)
        i = self._interp
        krow, krw = i(Sw_o, T["sw"], T["krow"]), i(Sw_w, T["sw"], T["krw"])
        krog, krg = i(Sg_o, T["sg"], T["krog"]), i(Sg_g, T["sg"], T["krg"])
        krw = krw * self.krw_e / float(T["krw"][-1])
        krg = torch.where(hg, krg, krg * self.krg_e / float(T["krg"][-1]))
        w = sw - swl
        d = w + Sg
        K2 = 0.5 * (krow + krog)
        K1 = (Sg * krog + w * krow) / torch.clamp(d, min=1e-30)
        eps = 1e-5
        a = (eps - d) / (eps * 0.5)
        return krw, torch.where(d <= eps * 0.5, K2, torch.where(d < eps, a * K2 + (1 - a) * K1, K1)), krg

    # ── rates: AnalyticWells.rates_at with the deck densities and step count ──────────────────
    def rates_at(self, kx, p, sw, sg, preg, steps, features=False):
        """At the completion cells: kx (N, U) mD; p, sw, sg (N, T, U); preg (N, T) bar; steps (T,)."""
        RHO_O, RHO_W, RHO_G = self.rho_o, self.rho_w, self.rho_g
        dev, W = self.dev, len(self.wells)
        N, T, U = p.shape
        st = torch.as_tensor(np.minimum(np.asarray(steps, int), self.nS - 1), device=dev)
        wi = self.wi(kx)[:, None, :].expand(N, T, U)
        ctrl, mode = self.ctrl[st], self.mode[st]
        live = self.open[st][None] & (p > 0) & (wi > 0) & ((ctrl[..., 3] > 0.5) & (mode > 0))[:, self.wid][None]
        live = live.expand(N, T, U)
        sg_hy = torch.cummax(sg, 1).values
        sw_ow_hy = torch.cummin(sw + sg, 1).values
        bo_, muo, rs, bg_, mug, rv, bw_, muw = self.pvt(p)
        bo, bg, bw = 1 / bo_, 1 / bg_, 1 / bw_
        krw, kro, krg = self.relperm(sw, sg, sg_hy, sw_ow_hy)
        Mo, Mw, Mg = kro / muo, krw / muw, krg / mug
        lv = live.double()
        lt = wi * (Mo + Mw + Mg) * lv
        idx = self.wid.view(1, 1, U).expand(N, T, U)

        def rsum(v):
            return torch.zeros(N, T, W, device=dev, dtype=torch.float64).scatter_add_(2, idx, v)
        rho = rsum(wi * lv * (Mo * (RHO_O + rs * RHO_G) * bo + Mw * RHO_W * bw + Mg * (RHO_G + rv * RHO_O) * bg))
        rho = rho / torch.clamp(rsum(lt), min=1e-30)
        zmin = torch.full((N, T, W), 1e9, device=dev, dtype=torch.float64).scatter_reduce(
            2, idx, torch.where(live, self.cz.expand(N, T, U), torch.full_like(p, 1e9)), "amin")
        head = torch.gather(rho, 2, idx) * G_BAR * (self.cz - torch.gather(zmin, 2, idx))
        Bo, _, rsr, Bg, _, rvr, Bw, _ = self.pvt(preg)
        orat, wrat, grat = (ctrl[None, ..., q].expand(N, T, W) for q in range(3))
        rse = torch.where(orat > 0, torch.minimum(rsr[..., None], torch.clamp(grat / torch.clamp(orat, min=1e-30), min=0)), 0 * orat)
        rve = torch.where(grat > 0, torch.minimum(rvr[..., None], torch.clamp(orat / torch.clamp(grat, min=1e-30), min=0)), 0 * orat)
        det = torch.clamp(1 - rse * rve, min=1e-12)
        resv = torch.clamp((Bo[..., None] - rse * Bg[..., None]) / det * orat + Bw[..., None] * wrat
                           + (Bg[..., None] - rve * Bo[..., None]) / det * grat, min=0)
        md = mode[None].expand(N, T, W)
        tgt = torch.where(md == 2, orat, torch.where(md == 1, resv, 0 * orat))
        per = torch.where(torch.gather(md, 2, idx) == 2, wi * (bo * Mo + rv * bg * Mg) * lv, lt)
        x = p - head
        big = 1e4
        lo = torch.full((N, T, W), big, device=dev, dtype=torch.float64).scatter_reduce(
            2, idx, torch.where(live, x, torch.full_like(x, big)), "amin") - big
        hi = torch.full((N, T, W), -big, device=dev, dtype=torch.float64).scatter_reduce(
            2, idx, torch.where(live, x, torch.full_like(x, -big)), "amax")
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            f = rsum(per * torch.clamp(x - torch.gather(mid, 2, idx), min=0))
            up = f > tgt
            lo, hi = torch.where(up, mid, lo), torch.where(up, hi, mid)
        pwf = 0.5 * (lo + hi)
        if self.bhp_min is not None:
            pwf = torch.clamp(pwf, min=self.bhp_min)
        dp = torch.clamp(x - torch.gather(pwf, 2, idx), min=0) * lv
        qo = rsum(wi * (bo * Mo + rv * bg * Mg) * dp)
        qw = rsum(wi * bw * Mw * dp)
        qg = rsum(wi * (bg * Mg + rs * bo * Mo) * dp)
        ok = (tgt > 0) & (rsum(per) > 0)
        q = torch.where(ok[..., None], torch.stack([qo, qw, qg], -1), torch.zeros(N, T, W, 3, device=dev, dtype=torch.float64))
        out = q.permute(0, 1, 3, 2).reshape(N, T, 3 * W).cpu().numpy()
        if not features:
            return out
        lw = torch.clamp(rsum(wi * lv), min=1e-30)
        F = torch.stack([torch.log1p(q[..., 0]), torch.log1p(q[..., 1]), torch.log1p(q[..., 2] / 100.0),
                         rsum(wi * lv * sw) / lw, rsum(wi * lv * sg) / lw, rsum(wi * lv * p) / lw / 600.0,
                         torch.log1p(rsum(wi * lv)), (md == 1).double(), (md == 2).double(),
                         torch.log1p(orat), torch.log1p(wrat), torch.log1p(grat / 100.0),
                         st[None, :, None].expand(N, T, W).double() / float(max(self.nS - 1, 1))], -1)
        return out, F.cpu().numpy(), ok.cpu().numpy()

    # ── new wells (placement): per-cell end points instead of SWL_LAYER ──────────────────────
    def for_new_wells(self, wells, orat, bhp_min=150.0, diam=0.2159):
        import copy
        c = copy.copy(self)
        rows = []
        for w_i, (i, j, k1, k2) in enumerate(wells):
            for k in range(int(k1) - 1, int(k2)):
                if self.act[int(i) - 1, int(j) - 1, k]:
                    rows.append((w_i, int(i) - 1, int(j) - 1, k))
        if not rows:
            raise ValueError("no active cell in any of the new wells")
        f64 = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64, device=self.dev)  # noqa: E731
        wid, I, J, K = (np.asarray([r[q] for r in rows]) for q in range(4))
        g = self.cells
        c.wells = [f"NEW{n + 1}" for n in range(len(wells))]
        c.I, c.J, c.K, c.nU = I, J, K, len(rows)
        c.wid = torch.as_tensor(wid, device=self.dev)
        c.dirc = torch.full((len(rows),), 2, device=self.dev)
        c.rw = f64(np.full(len(rows), 0.5 * diam))
        c.cdx, c.cdy, c.cdz, c.cz = (f64(g[k][I, J, K]) for k in ("dx", "dy", "dz", "zc"))
        c._set_cells(I, J, K)
        c.nS = 1
        c.open = torch.ones((1, len(rows)), dtype=torch.bool, device=self.dev)
        c.ctrl = f64(np.tile([float(orat), 0.0, 0.0, 1.0], (1, len(wells), 1)))
        c.mode = torch.full((1, len(wells)), 2, device=self.dev)
        c.bhp_min = float(bhp_min)
        return c
