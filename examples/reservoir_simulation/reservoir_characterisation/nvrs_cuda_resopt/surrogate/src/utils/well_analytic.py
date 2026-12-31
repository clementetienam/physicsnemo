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
"""Analytical well model: NVRS-CUDA's own producer equations, vectorised on the GPU (2026-12-13).

Exact port of NVRS-CUDA's rate-controlled producer (src/well_report.cu, schedule.cpp, fluid.hpp), checked
against NVRS-CUDA at R2 > 99.9 % on its own states (rate_split_check.py):
  WI    Peaceman, corner-point cell extents, COMPDAT direction and diameter
  kr    SWOF / SGOF, three-point end-point scaling (SCALECRS YES, per-layer SWL), KRW / KRG end points
        (deck EQUALS x relperm.dat), ECLIPSE default kro, Carlson hysteresis (historical max Sg, min Sw+Sg)
  PVT   saturated PVTO / PVTG, PVTW
  ctrl  WCONHIST RESV (observed rates at the region-average PVT) or ORAT, no BHP limit; the BHP is
        solved so the completions meet the target, each completion at BHP + wellbore head
  rates qo = WI (bo Mo + rv bg Mg) dp, qw = WI bw Mw dp, qg = WI (bg Mg + rs bo Mo) dp
All members, steps and wells at once (one batched bisection for the BHP), so it is cheap inside the HM.

AnalyticWells(wells, device).rates(perm, P, SW, SG, steps)  -> (N, T, 3 N_pr) sm3/day, blocks oil|water|gas
  perm (N, nx, ny, nz) mD; P bar, SW, SG (N, T, nx, ny, nz); steps: report-step index (0-based) of each T.
AnalyticCorrector: the analytical rates on the SURROGATE's states, corrected by a small network trained on
the training members' surrogate rollout against NVRS-CUDA (train_well_analytic.py); shared by all wells
(no well identity), so it applies to a new well too."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1]
SUR = SRC.parent
SIM = SUR / "simulator_data"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

C_METRIC = 0.0085267014
G_BAR = 9.80665e-5
RHO_O, RHO_W, RHO_G = 859.5, 1033.0, 0.854
CORR_PATH = SUR / "MODELS" / "ANALYTIC" / "analytic_corrector.pt"


def _layer_values(base, kw, nz, files):
    """Per-layer KRW / KRG: deck EQUALS value times relperm.dat MULTIPLY ranges."""
    v = np.full(nz, base)
    for f in files:
        if Path(f).exists():
            for m in re.finditer(rf"{kw}\s+([0-9.eE+-]+)\s+1\s+46\s+1\s+112\s+(\d+)\s+(\d+)", Path(f).read_text()):
                v[int(m[2]) - 1:int(m[3])] *= float(m[1])
    return v


class AnalyticWells:
    def __init__(self, wells, device, sch=None, relperm=None, sim=None):
        """sim: the run's deck folder (cfg.custom.file_location): simulator_data for history,
        simulator_data_oot for a forecast (its schedule runs past the history)."""
        from peaceman_check import cell_sizes, compdat_by_step, read_pvt, read_table
        from rate_split_check import SWL_LAYER, control_modes, table_ends
        from utils.well_perwell import schedule_controls
        self.dev = torch.device(device)
        self.wells = list(wells)
        SIMD = Path(sim) if sim else SIM
        sch = Path(sch or SIMD / "NORPT_NOKH.SCH")
        f64 = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64, device=self.dev)  # noqa: E731
        swof, sgof = read_table(SIMD / "SCAL_NORNE.INC", "SWOF"), read_table(SIMD / "SCAL_NORNE.INC", "SGOF")
        self.T = {k: f64(v) for k, v in (("sw", swof[:, 0]), ("krw", swof[:, 1]), ("krow", swof[:, 2]),
                                         ("sg", sgof[:, 0]), ("krg", sgof[:, 1]), ("krog", sgof[:, 2]))}
        self.E = {k: float(v) for k, v in table_ends(swof, sgof).items()}
        pvto, pvtg, pvtw = read_pvt(SIMD / "PVT-WET-GAS.INC")
        self.pvto, self.pvtg, self.pvtw = f64(pvto), f64(pvtg), [float(v) for v in pvtw[:4]]
        dx, dy, dz, act, zc = cell_sizes(SIMD / "FULLNORNE2.EGRID")
        nx, ny, nz = act.shape
        self.shape = (nx, ny, nz)
        ctrl = schedule_controls(str(sch), self.wells)
        nS = len(ctrl)
        comps = compdat_by_step(sch, nS)
        modes = control_modes(sch, self.wells, nS)
        # union of every producer completion over the schedule; open flag per step
        U, key = [], {}
        for s in range(nS):
            for w_i, w in enumerate(self.wells):
                for c in comps[s].get(w, []):
                    k = (w_i,) + tuple(c)
                    if k not in key:
                        key[k] = len(U)
                        U.append(k)
        self.nU = len(U)
        opn = np.zeros((nS, self.nU), bool)
        for s in range(nS):
            for w_i, w in enumerate(self.wells):
                for c in comps[s].get(w, []):
                    opn[s, key[(w_i,) + tuple(c)]] = True
        self.U = U
        wid = np.asarray([u[0] for u in U])
        I, J, K = (np.asarray([u[q] for u in U]) for q in (1, 2, 3))
        self.I, self.J, self.K = I, J, K
        self.wid = torch.as_tensor(wid, device=self.dev)
        self.dirc = torch.as_tensor([{"X": 0, "Y": 1}.get(u[4], 2) for u in U], device=self.dev)
        self.rw = f64([0.5 * u[5] for u in U])
        self.cdx, self.cdy, self.cdz = f64(dx[I, J, K]), f64(dy[I, J, K]), f64(dz[I, J, K])
        self.cz = f64(zc[I, J, K])
        self.swl = f64(np.asarray(SWL_LAYER)[K])
        txt = (SIMD / "FULLNORNE.DATA").read_text(errors="ignore")
        mz = np.ones(nz)
        for m in re.finditer(r"'PERMZ'\s+([0-9.eE+-]+)\s+1\s+46\s+1\s+112\s+(\d+)\s+(\d+)", txt):
            mz[int(m[2]) - 1:int(m[3])] = float(m[1])
        self.kzm = f64(mz[K])
        self.grid = {"dx": dx, "dy": dy, "dz": dz, "zc": zc, "kz": mz}       # for new wells (placement)
        rp = [relperm] if relperm else [SIMD / "relperm.dat"]
        self.grid["krw"], self.grid["krg"] = _layer_values(0.5, "KRW", nz, rp), _layer_values(0.95, "KRG", nz, rp)
        self.krw_e = f64(self.grid["krw"][K])
        self.krg_e = f64(self.grid["krg"][K])
        self.bhp_min = None
        self.open = torch.as_tensor(opn, device=self.dev)
        self.ctrl = f64(ctrl)                                          # (S, W, 4) orat wrat grat open
        self.mode = torch.as_tensor([[{"RESV": 1, "ORAT": 2}.get(modes[s].get(w, ""), 0) for w in self.wells]
                                     for s in range(nS)], device=self.dev)
        self.nS = nS
        self.act = act
        self.deck = SIMD / "FULLNORNE.DATA"

    # ── full fields -> rates (compare, HM, inference) ─────────────────────────────────────────
    def steps_of(self, days):
        """0-based report step of each time (days), nearest end day of the deck's SCHEDULE."""
        from utils.well_open_mask import steps_from_days
        return steps_from_days(self.deck, np.asarray(days, float)) - 1

    def predict(self, perm, P, SW, SG, days, days_out=None, corrector=None, chunk=40):
        """perm (N, nx, ny, nz) mD; P bar, SW, SG (N, A, nx, ny, nz) at the report times `days` (A,).
        days_out (all report times): the completion-cell states and the region pressure are linear in
        time between the given times (held after the last), as the HM forward does for the other well
        inputs.  corrector: AnalyticCorrector or None.  Returns (N, len(days_out or days), 3 N_pr) sm3/day."""
        days = np.asarray(days, float).ravel()
        Wt = None
        if days_out is not None and len(days_out) != len(days):
            days_out = np.asarray(days_out, float).ravel()
            Wt = np.stack([np.interp(days_out, days, np.eye(len(days))[j]) for j in range(len(days))], 1)
            Wt = torch.as_tensor(Wt, dtype=torch.float64, device=self.dev)
        steps = self.steps_of(days if Wt is None else days_out)
        act = torch.as_tensor(np.asarray(self.act, bool), device=self.dev)
        out = []
        for a in range(0, P.shape[0], chunk):
            sl = slice(a, a + chunk)
            Pf = torch.as_tensor(np.asarray(P[sl], np.float32), device=self.dev)
            Wf = torch.as_tensor(np.asarray(SW[sl], np.float32), device=self.dev)
            Gf = torch.as_tensor(np.asarray(SG[sl], np.float32), device=self.dev)
            w = act.float() * torch.clamp(1 - Wf, 0, 1)
            preg = ((w * Pf).sum((-3, -2, -1)) / torch.clamp(w.sum((-3, -2, -1)), min=1e-12)).double()
            I, J, K = (torch.as_tensor(v, device=self.dev) for v in (self.I, self.J, self.K))
            p, sw, sg = (f[..., I, J, K].double() for f in (Pf, Wf, Gf))
            del Pf, Wf, Gf, w
            if Wt is not None:
                p, sw, sg = (torch.einsum("sa,nau->nsu", Wt, v) for v in (p, sw, sg))
                preg = torch.einsum("sa,na->ns", Wt, preg)
            kx = torch.as_tensor(np.asarray(perm[sl], np.float64)[:, self.I, self.J, self.K], device=self.dev)
            if corrector is None:
                out.append(self.rates_at(kx, p, sw, sg, preg, steps))
            else:
                _, F, ok = self.rates_at(kx, p, sw, sg, preg, steps, features=True)
                out.append(corrector.predict(F, ok))
        return np.concatenate(out, 0)

    def for_new_wells(self, wells, orat, bhp_min=150.0, diam=0.2159):
        """The same model for a set of NEW vertical producers (placement): wells [(i, j, k1, k2)] 1-based,
        completed in every active layer k1..k2, each on an oil-rate target `orat` sm3/day with `bhp_min`
        bar as the lower BHP limit, as the NVRS-CUDA check of a plan runs them (resopt/optim/wells.py)."""
        import copy
        from rate_split_check import SWL_LAYER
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
        g = self.grid
        c.wells = [f"NEW{n + 1}" for n in range(len(wells))]
        c.I, c.J, c.K, c.nU = I, J, K, len(rows)
        c.wid = torch.as_tensor(wid, device=self.dev)
        c.dirc = torch.full((len(rows),), 2, device=self.dev)
        c.rw = f64(np.full(len(rows), 0.5 * diam))
        c.cdx, c.cdy, c.cdz, c.cz = (f64(g[k][I, J, K]) for k in ("dx", "dy", "dz", "zc"))
        c.swl, c.kzm = f64(np.asarray(SWL_LAYER)[K]), f64(g["kz"][K])
        c.krw_e, c.krg_e = f64(g["krw"][K]), f64(g["krg"][K])
        c.nS = 1
        c.open = torch.ones((1, len(rows)), dtype=torch.bool, device=self.dev)
        c.ctrl = f64(np.tile([float(orat), 0.0, 0.0, 1.0], (1, len(wells), 1)))
        c.mode = torch.full((1, len(wells)), 2, device=self.dev)
        c.bhp_min = float(bhp_min)
        return c

    # ── helpers ──────────────────────────────────────────────────────────────────────────────
    @staticmethod
    def _interp(x, xp, fp):
        x = torch.clamp(x, xp[0], xp[-1]).contiguous()
        j = torch.clamp(torch.searchsorted(xp.contiguous(), x) - 1, 0, len(xp) - 2)
        return fp[j] + (x - xp[j]) / (xp[j + 1] - xp[j]) * (fp[j + 1] - fp[j])

    def pvt(self, p):
        o, g = self.pvto, self.pvtg
        i = self._interp
        bo, muo, rs = i(p, o[:, 0], o[:, 2]), i(p, o[:, 0], o[:, 3]), i(p, o[:, 0], o[:, 1])
        bg, mug, rv = i(p, g[:, 0], g[:, 2]), i(p, g[:, 0], g[:, 3]), i(p, g[:, 0], g[:, 1])
        pref, bw0, cw, muw = self.pvtw
        X = cw * (p - pref)
        return bo, muo, rs, bg, mug, rv, bw0 / (1 + X + X * X / 2), muw

    def wi(self, kx):
        """Peaceman WI (N, U) from kx (N, U) mD; ky = kx, kz = kx x layer multiplier."""
        ky, kz = kx, kx * self.kzm
        d = self.dirc
        k1 = torch.where(d == 0, ky, kx)
        k2 = torch.where(d == 2, ky, kz)
        d1 = torch.where(d == 0, self.cdy, self.cdx)
        d2 = torch.where(d == 2, self.cdy, self.cdz)
        L = torch.where(d == 0, self.cdx, torch.where(d == 1, self.cdy, self.cdz))
        ok = (k1 > 0) & (k2 > 0) & (L > 0)
        k1, k2 = torch.clamp(k1, min=1e-12), torch.clamp(k2, min=1e-12)
        r0 = 0.28 * torch.sqrt(torch.sqrt(k2 / k1) * d1 ** 2 + torch.sqrt(k1 / k2) * d2 ** 2) / \
            (torch.sqrt(torch.sqrt(k2 / k1)) + torch.sqrt(torch.sqrt(k1 / k2)))
        den = torch.log(torch.clamp(r0 / self.rw, min=1e-12))
        w = 2 * np.pi * C_METRIC * torch.sqrt(k1 * k2) * L / torch.clamp(den, min=1e-12)
        return torch.where(ok & (r0 > self.rw) & (den > 0), w, torch.zeros_like(w))

    def relperm(self, Sw, Sg, sg_hy, sw_ow_hy):
        from rate_split_check import map_sat3
        T, E = self.T, self.E
        swl = self.swl.expand_as(Sw)
        z = 0 * swl
        c = lambda v: torch.full_like(Sw, v)  # noqa: E731
        d_ = {"swl": swl, "swcr": swl + 0.08, "swu": z + 1.0, "sgl": z, "sgcr": z + 0.03, "sgu": 1.0 - swl,
              "sowcr": z + 0.13, "sogcr": z + 0.07}
        i_ = dict(d_, sgcr=z + 0.22)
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

    # ── the model ────────────────────────────────────────────────────────────────────────────
    def gather(self, A):
        """(N, T, nx, ny, nz) field -> (N, T, U) at the completion cells."""
        A = torch.as_tensor(np.asarray(A), dtype=torch.float64, device=self.dev) if not torch.is_tensor(A) \
            else A.to(self.dev, torch.float64)
        return A[..., self.I, self.J, self.K]

    @staticmethod
    def region_p(P, SW):
        """(1 - Sw)-weighted mean pressure over active cells (P > 0), (N, T, nx, ny, nz) -> (N, T)."""
        P = torch.as_tensor(np.asarray(P), dtype=torch.float64) if not torch.is_tensor(P) else P.double()
        SW = torch.as_tensor(np.asarray(SW), dtype=torch.float64) if not torch.is_tensor(SW) else SW.double()
        w = (P > 0).double() * torch.clamp(1 - SW, 0, 1)
        return (w * P).sum((-3, -2, -1)) / torch.clamp(w.sum((-3, -2, -1)), min=1e-12)

    def rates(self, perm, P, SW, SG, steps, features=False):
        """Full fields -> rates (N, T, 3 N_pr) sm3/day (and the corrector's features)."""
        kx = self.gather(np.asarray(perm)[:, None])[:, 0]
        return self.rates_at(kx, self.gather(P), self.gather(SW), self.gather(SG),
                             self.region_p(P, SW).to(self.dev), steps, features)

    def rates_at(self, kx, p, sw, sg, preg, steps, features=False):
        """At the completion cells: kx (N, U) mD; p, sw, sg (N, T, U); preg (N, T) bar; steps (T,)."""
        dev, W = self.dev, len(self.wells)
        N, T, U = p.shape
        st = torch.as_tensor(np.minimum(np.asarray(steps, int), self.nS - 1), device=dev)
        wi = self.wi(kx)[:, None, :].expand(N, T, U)                        # (N, T, U)
        ctrl, mode = self.ctrl[st], self.mode[st]                            # (T, W, 4), (T, W)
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
        # target: RESV (observed rates at the region-average PVT) or ORAT
        Bo, _, rsr, Bg, _, rvr, Bw, _ = self.pvt(preg)                     # (N, T)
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
        for _ in range(70):                                                  # sum per (x - pwf)^+ = target
            mid = 0.5 * (lo + hi)
            f = rsum(per * torch.clamp(x - torch.gather(mid, 2, idx), min=0))
            up = f > tgt
            lo, hi = torch.where(up, mid, lo), torch.where(up, hi, mid)
        pwf = 0.5 * (lo + hi)
        if self.bhp_min is not None:  # lower BHP limit: the well makes what it can above it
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
                         st[None, :, None].expand(N, T, W).double() / 246.0], -1)
        return out, F.cpu().numpy(), ok.cpu().numpy()


class AnalyticCorrector(torch.nn.Module):
    """log-space residual on the analytical rates: log1p(q) = log1p(q_analytic) + net(features); one net for
    all wells (rows = member x step x well)."""
    def __init__(self, n_in, hidden=64):
        super().__init__()
        self.mu = torch.nn.Parameter(torch.zeros(n_in), requires_grad=False)
        self.sd = torch.nn.Parameter(torch.ones(n_in), requires_grad=False)
        self.net = torch.nn.Sequential(torch.nn.Linear(n_in, hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, hidden),
                                       torch.nn.SiLU(), torch.nn.Linear(hidden, 3))
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, F):
        return F[..., :3] + self.net((F - self.mu) / self.sd)               # log1p(q), gas / 100

    @staticmethod
    def to_rates(L):
        q = torch.expm1(L).clamp(min=0)
        return torch.cat([q[..., :2], q[..., 2:] * 100.0], -1)

    def predict(self, F, ok):
        """F (N, T, W, n_in), ok (N, T, W) -> (N, T, 3 W) sm3/day."""
        dev = self.mu.device
        with torch.no_grad():
            q = self.to_rates(self(torch.as_tensor(F, dtype=torch.float32, device=dev)))
        q = q * torch.as_tensor(ok, device=dev)[..., None]
        N, T, W, _ = q.shape
        return q.permute(0, 1, 3, 2).reshape(N, T, 3 * W).cpu().numpy().astype(np.float64)


def load_corrector(device):
    if not CORR_PATH.exists():
        return None
    ck = torch.load(CORR_PATH, map_location=device)
    m = AnalyticCorrector(ck["n_in"], ck.get("hidden", 64)).to(device)
    m.load_state_dict(ck["state"])
    m.eval()
    return m
