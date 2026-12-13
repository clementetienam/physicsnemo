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
"""NVRS-CUDA's own producer well model, rate controlled, on given states (2026-12-13).

What NVRS-CUDA does for a history (WCONHIST) producer at a report step (simulator src/well_report.cu):
  1. Target. RESV: the observed ORAT/WRAT/GRAT turned into reservoir voidage at the region-average
     pressure, V = co*orat + Bw*wrat + cg*grat, co = (Bo - rs*Bg)/(1 - rs*rv), cg = (Bg - rv*Bo)/(1 - rs*rv),
     rs = min(region Rs, grat/orat), rv = min(region Rv, orat/grat). ORAT: the oil target itself.
     WCONHIST producers carry no BHP limit.
  2. Flowing pressure. pwf is solved so the completions meet the target, each completion at
     pwf_k = pwf + conn_dp_k (wellbore head from the datum, the shallowest completion).
  3. Rates. Per completion, mobilities M = kr/mu from the three-point end-point scaled SWOF/SGOF
     (SCALECRS YES, per-layer SWL, SWCR = SWL + 0.08, SGU = 1 - SWL, SGCR 0.03, SOWCR 0.13, SOGCR 0.07),
     ECLIPSE default kro blend, b = 1/B:
        qo = WI (bo Mo + rv bg Mg) dp,  qw = WI bw Mw dp,  qg = WI (bg Mg + rs bo Mo) dp.
With the target fixed, the absolute pressure level cancels: only pressure differences between completions
and the saturations decide the phase split. Left out (not in the surrogate states): Carlson hysteresis
(drainage curves used), undersaturated Rs (saturated Rs at cell pressure), crossflow-composition model.

Test 1: NVRS-CUDA states -> must reproduce NVRS-CUDA's WOPR/WWPR/WGPR (checks the port).
Test 2: surrogate states (HM forward, autoregressive) -> against NVRS-CUDA, beside the HM HYBRID,
        at the 10 trained steps and the 11 steps past day 3312.
Usage: python rate_split_check.py [OOT run tag, default restart_hold]. GPU only."""
import json
import re
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
SUR = HERE.parent
SIM = SUR / "simulator_data"
sys.path.insert(0, str(HERE))
from peaceman_check import (C_METRIC, cell_sizes, compdat_by_step, peaceman_wi,  # noqa: E402
                            r2, read_pvt, read_table)

G_BAR = 9.80665e-5          # bar per (kg/m3 * m)
RHO_O, RHO_W, RHO_G = 859.5, 1033.0, 0.854
SWL_LAYER = [0.04, 0.05, 0.15, 0.15] + [0.05] * 6 + [0.16] * 2 + [0.07] * 3 + [0.06] + [0.12] * 6


def table_ends(swof, sgof, tol=1e-12):
    """NVRS-CUDA fluid.hpp table endpoints."""
    sw, krw, krow = swof[:, 0], swof[:, 1], swof[:, 2]
    sg, krg, krog = sgof[:, 0], sgof[:, 1], sgof[:, 2]
    e = {"sw_lo": sw[0], "sw_up": sw[-1], "sw_cr": sw[0], "so_wcr": 0.0,
         "sg_lo": sg[0], "sg_up": sg[-1], "sg_cr": sg[0], "so_gcr": 0.0}
    for i in range(len(sw)):
        if krw[i] > tol:
            break
        e["sw_cr"] = sw[i]
    for i in range(len(sw)):
        if krow[i] <= tol:
            e["so_wcr"] = 1 - sw[i]
            break
    for i in range(len(sg)):
        if krg[i] > tol:
            break
        e["sg_cr"] = sg[i]
    for i in range(len(sg)):
        if krog[i] <= tol:
            e["so_gcr"] = 1 - sg[i]
            break
    if not e["sw_up"] > e["sw_cr"]:
        e["sw_cr"] = e["sw_lo"]
    if not e["sg_up"] > e["sg_cr"]:
        e["sg_cr"] = e["sg_lo"]
    return e


def map_sat(S, lo, hi, tlo, thi):
    d = hi - lo
    return torch.where(d > 1e-12, tlo + (S - lo) * (thi - tlo) / torch.clamp(d, min=1e-12), tlo + 0 * S)


def map_sat3(S, x1, x2, x3, t1, t2, t3):
    ok = (x2 > x1 + 1e-12) & (x3 > x2 + 1e-12) & (t2 >= t1) & (t3 >= t2)
    lin = map_sat(S, x1, x3, t1, t3)
    a = t1 + (S - x1) * (t2 - t1) / torch.clamp(x2 - x1, min=1e-12)
    b = t2 + (S - x2) * (t3 - t2) / torch.clamp(x3 - x2, min=1e-12)
    return torch.where(ok, torch.where(S <= x2, a, b), lin)


class NVRSWell:
    def __init__(self, tf, dev):
        self.dev = dev
        f64 = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64, device=dev)  # noqa: E731
        swof = read_table(SIM / "SCAL_NORNE.INC", "SWOF")
        sgof = read_table(SIM / "SCAL_NORNE.INC", "SGOF")
        self.T = {k: f64(v) for k, v in (("sw", swof[:, 0]), ("krw", swof[:, 1]), ("krow", swof[:, 2]),
                                         ("sg", sgof[:, 0]), ("krg", sgof[:, 1]), ("krog", sgof[:, 2]))}
        self.E = {k: float(v) for k, v in table_ends(swof, sgof).items()}
        pvto, pvtg, pvtw = read_pvt(SIM / "PVT-WET-GAS.INC")
        self.pvto, self.pvtg = f64(pvto), f64(pvtg)
        self.pvtw = [float(v) for v in pvtw[:4]]
        dx, dy, dz, act, zc = cell_sizes(SIM / "FULLNORNE2.EGRID")
        self.dx, self.dy, self.dz, self.act, self.zc = dx, dy, dz, act, zc
        nx, ny, nz = act.shape
        rd = lambda f: np.asarray([float(x) for x in Path(f).read_text().split()[1:] if x != "/"][:nx * ny * nz]
                                  ).reshape(nz, ny, nx).transpose(2, 1, 0)  # noqa: E731
        self.kx = rd(tf / "permx.dat")
        self.poro = rd(tf / "porosity.dat")
        import re
        mz = np.ones(nz)
        txt = (SIM / "FULLNORNE.DATA").read_text(errors="ignore")
        for m in re.finditer(r"'PERMZ'\s+([0-9.eE+-]+)\s+1\s+46\s+1\s+112\s+(\d+)\s+(\d+)", txt):
            mz[int(m[2]) - 1:int(m[3])] = float(m[1])
        self.kz = self.kx * mz[None, None, :]
        self.pv = self.poro * dx * dy * dz * (act > 0)
        self.krw_l, self.krg_l = np.full(nz, 0.5), np.full(nz, 0.95)          # FULLNORNE.DATA EQUALS
        rp = Path(tf) / "relperm.dat"
        if rp.exists():
            for mm in re.finditer(r"(KRW|KRG)\s+([0-9.eE+-]+)\s+1\s+46\s+1\s+112\s+(\d+)\s+(\d+)", rp.read_text()):
                arr = self.krw_l if mm[1] == "KRW" else self.krg_l
                arr[int(mm[3]) - 1:int(mm[4])] *= float(mm[2])

    def interp(self, x, xp, fp):
        x = torch.clamp(x, xp[0], xp[-1])
        j = torch.clamp(torch.searchsorted(xp, x.contiguous()) - 1, 0, len(xp) - 2)
        return fp[j] + (x - xp[j]) / (xp[j + 1] - xp[j]) * (fp[j + 1] - fp[j])

    def pvt(self, p):
        o, g = self.pvto, self.pvtg
        bo, muo, rs = self.interp(p, o[:, 0], o[:, 2]), self.interp(p, o[:, 0], o[:, 3]), self.interp(p, o[:, 0], o[:, 1])
        bg, mug, rv = self.interp(p, g[:, 0], g[:, 2]), self.interp(p, g[:, 0], g[:, 3]), self.interp(p, g[:, 0], g[:, 1])
        pref, bw0, cw, muw = self.pvtw
        X = cw * (p - pref)
        bw = bw0 / (1 + X + X * X / 2)
        return bo, muo, rs, bg, mug, rv, bw, torch.full_like(p, muw)

    def relperm(self, Sw, Sg, swl, sg_hy=None, sw_ow_hy=None, krw_e=None, krg_e=None):
        """NVRS-CUDA relperm3 (fluid.hpp), end-point scaled three-point branch (SCALECRS YES) with the deck's
        KRW / KRG end points and Carlson hysteresis (EHYSTR HYSTMOD 0): gas/oil on the historical maximum Sg,
        oil/water on the historical minimum Sw + Sg; imbibition end points ISGCR 0.22, the rest copied."""
        T, E = self.T, self.E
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
        sw = torch.maximum(Sw, d_["swl"])
        Sw_ow = sw + Sg
        hg = torch.zeros_like(Sg, dtype=torch.bool) if sg_hy is None else (Sg < sg_hy)
        ho = torch.zeros_like(Sg, dtype=torch.bool) if sw_ow_hy is None else (Sw_ow > sw_ow_hy)
        Sg_curve, Sw_ow_curve = Sg, Sw_ow
        if sg_hy is not None:                                         # carlson_sg
            tab = map_sat3(sg_hy, d_["sgcr"], 1 - d_["sogcr"] - d_["swl"], d_["sgu"], tsg_cr,
                           1 - tsogcr - tsw_lo, tsg_up)
            imb = inv3(tab, i_["sgcr"], 1 - i_["sogcr"] - i_["swl"], i_["sgu"], tsg_cr, 1 - tsogcr - tsw_lo, tsg_up)
            Sg_curve = torch.where((sg_hy > d_["sgcr"]) & hg, Sg + (imb - sg_hy), Sg)
        if sw_ow_hy is not None:                                      # carlson_sw_ow
            tab = map_sat3(sw_ow_hy, d_["swl"] + d_["sgl"], d_["swcr"] + d_["sgl"], 1 - d_["sowcr"],
                           tsw_lo + tsg_lo, tsw_cr + tsg_lo, 1 - tsowcr)
            imb = inv3(tab, i_["swl"] + i_["sgl"], i_["swcr"] + i_["sgl"], 1 - i_["sowcr"],
                       tsw_lo + tsg_lo, tsw_cr + tsg_lo, 1 - tsowcr)
            Sw_ow_curve = torch.where((sw_ow_hy < 2) & ho, Sw_ow + (imb - sw_ow_hy), Sw_ow)
        ge = {k: torch.where(hg, i_[k], d_[k]) for k in d_}
        oe = {k: torch.where(ho, i_[k], d_[k]) for k in d_}
        e = d_
        Sg_go = Sg + sw - e["swl"]
        Sw_w = map_sat3(Sw, e["swcr"], 1 - e["sowcr"] - e["sgl"], e["swu"], tsw_cr, 1 - tsowcr - tsg_lo, tsw_up)
        Sg_g = map_sat3(Sg_curve, ge["sgcr"], 1 - ge["sogcr"] - ge["swl"], ge["sgu"], tsg_cr, 1 - tsogcr - tsw_lo,
                        tsg_up)
        Sw_o = map_sat3(Sw_ow_curve, oe["swl"] + oe["sgl"], oe["swcr"] + oe["sgl"], 1 - oe["sowcr"],
                        tsw_lo + tsg_lo, tsw_cr + tsg_lo, 1 - tsowcr)
        Sg_o = map_sat3(Sg_go, e["sgl"], e["sgcr"], 1 - e["swl"] - e["sogcr"], tsg_lo, tsg_cr, 1 - tsw_lo - tsogcr)
        krow = self.interp(Sw_o, T["sw"], T["krow"])
        krw = self.interp(Sw_w, T["sw"], T["krw"])
        krog = self.interp(Sg_o, T["sg"], T["krog"])
        krg = self.interp(Sg_g, T["sg"], T["krg"])
        if krw_e is not None:                                         # e.krw (drainage end point, always)
            krw = krw * krw_e / float(T["krw"][-1])
        if krg_e is not None:                                         # ge.krg: imbibition has no IKRG -> none
            krg = torch.where(hg, krg, krg * krg_e / float(T["krg"][-1]))
        w = sw - e["swl"]
        d = w + Sg
        K2 = 0.5 * (krow + krog)
        K1 = (Sg * krog + w * krow) / torch.clamp(d, min=1e-30)
        eps = 1e-5
        alpha = (eps - d) / (eps * 0.5)
        kro = torch.where(d <= eps * 0.5, K2, torch.where(d < eps, alpha * K2 + (1 - alpha) * K1, K1))
        return krw, kro, krg

    def region_state(self, P, SW, SG):
        """Hydrocarbon-pore-volume average pressure, Rs, Rv over the field (OPM defineState)."""
        a = self.act > 0
        hc = self.pv[a] * np.clip(1 - SW[a].astype(float), 0, 1)
        if hc.sum() <= 0:
            hc = self.pv[a]
        p = float((hc * P[a]).sum() / hc.sum())
        pt = torch.as_tensor([p], dtype=torch.float64, device=self.dev)
        _, _, rs, _, _, rv, _, _ = self.pvt(pt)
        return p, float(rs[0]), float(rv[0])

    def wells_at_step(self, comps):
        out = {}
        for w, cl in comps.items():
            rows = []
            for (i, j, k, d, diam) in cl:
                if self.act[i, j, k] <= 0:
                    continue
                wi = peaceman_wi(d, self.kx[i, j, k], self.kx[i, j, k], self.kz[i, j, k],
                                 self.dx[i, j, k], self.dy[i, j, k], self.dz[i, j, k], 0.5 * diam)
                if wi > 0:
                    rows.append((i, j, k, wi))
            if rows:
                out[w] = rows
        return out

    def smooth(self, A, r):
        """Mean over the (2r+1) x (2r+1) active neighbours in the same layer, on the GPU."""
        if r <= 0:
            return A
        m = torch.as_tensor((self.act > 0).astype(float), dtype=torch.float64, device=self.dev)
        a = torch.as_tensor(np.asarray(A, float), dtype=torch.float64, device=self.dev) * m
        k = 2 * r + 1
        pool = lambda v: torch.nn.functional.avg_pool3d(v.permute(2, 0, 1)[None, None], (1, k, k), 1,  # noqa: E731
                                                         (0, r, r), count_include_pad=False)[0, 0].permute(1, 2, 0)
        out = pool(a) / torch.clamp(pool(m), min=1e-12)
        return torch.where(m > 0, out, a).cpu().numpy()

    def rates(self, rows, P, SW, SG, mode, target, reg, HY=None, uniform_dp=False):
        """Surface (qo, qw, qg) sm3/day for one rate-controlled producer."""
        dev = self.dev
        ii = tuple(np.asarray([r[q] for r in rows]) for q in range(3))
        t = lambda A: torch.as_tensor(np.asarray(A[ii], float), dtype=torch.float64, device=dev)  # noqa: E731
        p, sw, sg = t(P), t(SW), t(SG)
        wi = torch.as_tensor([r[3] for r in rows], dtype=torch.float64, device=dev)
        z = torch.as_tensor(self.zc[ii], dtype=torch.float64, device=dev)
        swl = torch.as_tensor(np.asarray(SWL_LAYER)[ii[2]], dtype=torch.float64, device=dev)
        bo_, muo, rs, bg_, mug, rv, bw_, muw = self.pvt(p)
        bo, bg, bw = 1 / bo_, 1 / bg_, 1 / bw_                       # NVRS b = 1/B
        f = lambda v: torch.as_tensor(np.asarray(v)[ii[2]], dtype=torch.float64, device=dev)  # noqa: E731
        hy = (None, None) if HY is None else (t(HY[0]), t(HY[1]))
        krw, kro, krg = self.relperm(sw, sg, swl, hy[0], hy[1], f(self.krw_l), f(self.krg_l))
        Mo, Mw, Mg = kro / muo, krw / muw, krg / mug
        # wellbore head from the datum (shallowest completion), mixture density of the inflow
        rho_o = (RHO_O + rs * RHO_G) * bo
        rho_w = RHO_W * bw
        rho_g = (RHO_G + rv * RHO_O) * bg
        lt = wi * (Mo + Mw + Mg)
        rho = (wi * (Mo * rho_o + Mw * rho_w + Mg * rho_g)).sum() / torch.clamp(lt.sum(), min=1e-30)
        head = rho * G_BAR * (z - z.min())
        if mode == "ORAT":
            per = wi * (bo * Mo + rv * bg * Mg)                       # surface oil per bar
        else:                                                         # RESV: reservoir voidage per bar
            per = lt
        if float(target) <= 0 or float(per.sum()) <= 0:
            return np.zeros(3)
        x = p - head                                                  # dp_k = x_k - pwf
        if uniform_dp:                                                # one drawdown for every completion: the
            x = torch.full_like(p, float(p.max()))                    # split is WI x mobility, no pressure field
        lo, hi = float((x - 1e4).min()), float(x.max())
        for _ in range(80):                                           # sum per*(x - pwf)^+ = target
            mid = 0.5 * (lo + hi)
            f = float((per * torch.clamp(x - mid, min=0)).sum())
            if f > target:
                lo = mid
            else:
                hi = mid
        dp = torch.clamp(x - 0.5 * (lo + hi), min=0)
        qo = (wi * (bo * Mo + rv * bg * Mg) * dp).sum()
        qw = (wi * bw * Mw * dp).sum()
        qg = (wi * (bg * Mg + rs * bo * Mo) * dp).sum()
        return torch.stack([qo, qw, qg]).cpu().numpy()

    def resv_target(self, orat, wrat, grat, reg, rows_cell_p):
        p_reg, rs_reg, rv_reg = reg
        rs = min(rs_reg, max(0.0, grat / orat)) if orat > 0 else 0.0
        rv = min(rv_reg, max(0.0, orat / grat)) if grat > 0 else 0.0
        pt = torch.as_tensor([p_reg], dtype=torch.float64, device=self.dev)
        Bo, _, _, Bg, _, _, Bw, _ = (float(v[0]) for v in self.pvt(pt))
        det = max(1e-12, 1 - rs * rv)
        return max(0.0, (Bo - rs * Bg) / det * orat + Bw * wrat + (Bg - rv * Bo) / det * grat)


def control_modes(sch, wells, n_steps):
    """Control mode (ORAT / RESV / ...) of each producer per report step, as schedule_controls."""
    import re
    lines = Path(sch).read_text(errors="ignore").splitlines()
    cur = {w: "RESV" for w in wells}
    out, i = [], 0
    while i < len(lines):
        s = lines[i].split("--")[0].strip()
        i += 1
        kw = s.split()[0].upper() if s else ""
        if kw in ("WCONHIST", "WCONPROD"):
            while i < len(lines):
                t = lines[i].split("--")[0].strip()
                i += 1
                if not t:
                    continue
                if t.startswith("/"):
                    break
                tok = t.replace("'", "").split()
                if len(tok) > 2 and tok[0] in cur and not re.match(r"^\d+\*$", tok[2]):
                    cur[tok[0]] = tok[2].upper()
        elif kw == "DATES":
            while i < len(lines):
                t = lines[i].split("--")[0].strip()
                i += 1
                if t == "/":
                    break
                if t:
                    out.append(dict(cur))
    while len(out) < n_steps:
        out.append(dict(out[-1]))
    return out


def main():
    if not torch.cuda.is_available():
        raise SystemExit("GPU only: no CUDA device")
    dev = torch.device("cuda")
    import scipy.io as sio
    from utils.well_perwell import schedule_controls
    tag = sys.argv[1] if len(sys.argv) > 1 else "restart_hold"
    run = SUR / "RESULTS" / "FORWARD_RESULTS" / "RESULTS" / "COMPARE_RESULTS" / "PINO" / f"ALL_STEPS_258_OOT_{tag}"
    hyb = run / "RESULTS" / "COMPARE_RESULTS" / "PINO" / "PEACEMANN_HYBRID"
    tf = run / "RESULTS" / "True_Flow"
    head = pd.read_excel(hyb / "NVRS-CUDA.xlsx", header=None).iloc[1, 1:].tolist()
    T_ = pd.read_excel(hyb / "NVRS-CUDA.xlsx").iloc[1:, 1:].to_numpy(float)
    H_ = pd.read_excel(hyb / "PhysicsNeMo.xlsx").iloc[1:, 1:].to_numpy(float)
    n = T_.shape[1] // 3
    wells = [str(w) for w in head[:n]]
    nS = T_.shape[0]
    si = np.ravel(sio.loadmat(SUR / "data" / "conversions.mat")["steppi_indices"]).astype(int)
    steps = sorted(set((si - 1).tolist()) | set(range(247, nS)))
    steps = [s for s in steps if (hyb / f"fields_step{s}.npz").exists()]
    comps = compdat_by_step(tf / "NORPT_NOKH.SCH", nS)
    ctrl = schedule_controls(str(tf / "NORPT_NOKH.SCH"), wells)
    ctrl = np.concatenate([ctrl, np.repeat(ctrl[-1:], max(0, nS - len(ctrl)), 0)], 0)
    modes = control_modes(tf / "NORPT_NOKH.SCH", wells, nS)
    m = NVRSWell(tf, dev)
    # NVRS-CUDA states: the UNRST on NVRS-CUDA's own ACTNUM (44,569 cells after MINPV). The compare fields
    # (fields_step*.npz) were laid on the static FULLNORNE2.EGRID ACTNUM (44,585) by an image resize
    # (misc_gather_utils.get_all_properties), which shifts values between cells; the surrogate was trained
    # in that layout, so its fields are mapped back through the inverse of the same resize.
    from compare.sequential.misc_gather_utils import _parse_ech_bin, parse_unrst
    from skimage.transform import resize as rzz
    st = parse_unrst(str(tf / "FULLNORNE.UNRST"))
    a_run = np.ravel(_parse_ech_bin(str(tf / "FULLNORNE.EGRID"), ("ACTNUM",))["ACTNUM"][0])
    a_sta = np.ravel(_parse_ech_bin(str(SIM / "FULLNORNE2.EGRID"), ("ACTNUM",))["ACTNUM"][0])
    i_run, i_sta = np.where(a_run == 1)[0], np.where(a_sta == 1)[0]
    shp = m.act.shape
    m.act = a_run.reshape(shp, order="F").astype(int)

    def on_grid(v):
        g = np.zeros(a_run.size)
        g[i_run] = np.ravel(v)[: len(i_run)]
        return g.reshape(shp, order="F")

    def unscramble(F3):
        v = np.ravel(np.asarray(F3, float), order="F")[i_sta].reshape(-1, 1)
        return on_grid(rzz(v, (len(i_run), 1), order=1, preserve_range=True))
    # error sweep (RATE_SPLIT_NOISE, e.g. "0.25,0.5,1,2"): NVRS-CUDA states + scale x the surrogate's own
    # error field (surrogate - reference in their shared layout, mapped back): its real size and smoothness,
    # without the cell shift. Says what state accuracy the well equation needs.
    scales = [float(v) for v in os.environ.get("RATE_SPLIT_NOISE", "").split(",") if v.strip()]
    srcs = [("nvrs", "ref"), ("sur", "cmp")] + [(f"x{sc:g}", sc) for sc in scales]
    # well-equation variants on both state sets (RATE_SPLIT_VARIANTS, e.g. "u,s1,s1u"): u = one drawdown for all
    # completions, sN = states averaged over the (2N+1)^2 active neighbours in the layer
    variants = [v for v in os.environ.get("RATE_SPLIT_VARIANTS", "").split(",") if v.strip()]
    srcs += [(f"{b}_{v}", v) for b in ("nvrs", "sur") for v in variants]
    out = {k: np.zeros((len(steps), n, 3)) for k, _ in srcs}
    errs = {k: [] for k, _ in srcs if k.startswith("x")}
    SG0, SWG0 = on_grid(st["SGAS"][0]), on_grid(st["SWAT"][0]) + on_grid(st["SGAS"][0])
    hy = {k: [SG0.copy(), SWG0.copy()] for k, _ in srcs}
    done_rep = 0
    for a, s in enumerate(steps):
        while done_rep < s + 1:                                       # NVRS-CUDA: every report up to s + 1
            done_rep += 1
            g, w_ = on_grid(st["SGAS"][done_rep]), on_grid(st["SWAT"][done_rep])
            hy["nvrs"][0] = np.maximum(hy["nvrs"][0], g)
            hy["nvrs"][1] = np.minimum(hy["nvrs"][1], w_ + g)
        F = np.load(hyb / f"fields_step{s}.npz")
        wl = m.wells_at_step(comps[s])
        P0, SW0, SG0_ = (on_grid(st[k][s + 1]) for k in ("PRESSURE", "SWAT", "SGAS"))
        if scales:
            dE = [unscramble(F[f"{q}_cmp"].astype(float) - F[f"{q}_ref"].astype(float))
                  for q in ("pressure", "water", "gas")]
        for src, key in srcs:
            uni = False
            if "_" in src:                                         # a variant of the NVRS / surrogate states
                base, v = src.split("_", 1)
                if base == "nvrs":
                    P, SW, SG = P0, SW0, SG0_
                else:
                    P, SW, SG = (unscramble(F[f"{q}_cmp"]) for q in ("pressure", "water", "gas"))
                uni = "u" in v
                rr = int(v.replace("s", "").replace("u", "") or 0) if "s" in v else 0
                P, SW, SG = (m.smooth(A, rr) for A in (P, SW, SG))
                hy[src][0] = np.maximum(hy[src][0], SG)
                hy[src][1] = np.minimum(hy[src][1], SW + SG)
                if base == "nvrs":
                    hy[src] = [np.maximum(hy["nvrs"][0], SG), np.minimum(hy["nvrs"][1], SW + SG)]
            elif src == "nvrs":                                    # UNRST report s + 1 (report 0 = initial)
                P, SW, SG = P0, SW0, SG0_
            elif src.startswith("x"):
                P = P0 + key * dE[0]
                SW = np.clip(SW0 + key * dE[1], 0, 1)
                SG = np.clip(SG0_ + key * dE[2], 0, 1)
                SG = np.minimum(SG, 1 - SW)
                hy[src][0] = np.maximum(hy["nvrs"][0], SG)
                hy[src][1] = np.minimum(hy["nvrs"][1], SW + SG)
                am = m.act > 0
                errs[src].append([np.abs(P - P0)[am].mean(), np.abs(SW - SW0)[am].mean(), np.abs(SG - SG0_)[am].mean()])
            else:
                P, SW, SG = (unscramble(F[f"{q}_{key}"]) for q in ("pressure", "water", "gas"))
                hy["sur"][0] = np.maximum(hy["sur"][0], SG)                # surrogate: its own saved steps
                hy["sur"][1] = np.minimum(hy["sur"][1], SW + SG)
            reg = m.region_state(P, SW, SG)
            for w_i, w in enumerate(wells):
                orat, wrat, grat, op = ctrl[s, w_i]
                if op < 0.5 or w not in wl:
                    continue
                md = modes[s].get(w, "RESV")
                if md == "ORAT":
                    tgt = orat
                elif md == "RESV":
                    tgt = m.resv_target(orat, wrat, grat, reg, None)
                else:
                    continue
                out[src][a, w_i] = m.rates(wl[w], P, SW, SG, "ORAT" if md == "ORAT" else "RESV", tgt, reg, hy[src],
                                             uniform_dp=uni)
    tru = np.stack([T_[steps, q * n:(q + 1) * n] for q in range(3)], -1)
    hy = np.stack([H_[steps, q * n:(q + 1) * n] for q in range(3)], -1)
    ins = np.asarray([s < 247 for s in steps])
    rows = []
    for lab, F_ in ([("1  NVRS-CUDA well model, NVRS states", out["nvrs"]),
                     ("2  NVRS-CUDA well model, surrogate", out["sur"])] +
                    [(f"3  NVRS states + {k[1:]} x surrogate error", out[k]) for k in errs] +
                    [(f"4  {k.split('_')[0]} states, variant {k.split('_')[1]}", out[k]) for k in out if "_" in k] +
                    [("   HM HYBRID well model", hy)]):
        rows.append([lab] + [r2(tru[mm][..., q], F_[mm][..., q]) for mm in (ins, ~ins) for q in range(3)])
    bar = "-" * 116
    print(bar)
    print(f"| {'model':<40} | {'WOPR in':>8} | {'WWPR in':>8} | {'WGPR in':>8} | {'WOPR out':>8} | "
          f"{'WWPR out':>8} | {'WGPR out':>8} |")
    print(bar)
    for r in rows:
        print(f"| {r[0]:<40} | " + " | ".join(f"{v:8.2f}" for v in r[1:]) + " |")
    print(bar)
    print(f"  R2 % vs NVRS-CUDA; in = the {int(ins.sum())} trained steps, out = the {int((~ins).sum())} steps past "
          f"day 3312; {n} producers; run {tag}")
    for k, v in errs.items():
        v = np.asarray(v)
        print(f"  {k[1:]} x surrogate error: mean |dp| {v[:, 0].mean():.2f} bar, |dSw| {v[:, 1].mean():.4f}, "
              f"|dSg| {v[:, 2].mean():.4f} (active cells, all tested steps)")
    for q, qn in enumerate(("WOPR", "WWPR", "WGPR")):
        print(f"  {qn}: sum NVRS-CUDA / sum port on NVRS states = "
              f"{tru[..., q].sum() / max(out['nvrs'][..., q].sum(), 1e-9):.3f}")
    rep = SUR / "RESULTS" / "PEACEMAN_CHECK"
    rep.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(rep / f"rate_split_{tag}.npz", steps=np.asarray(steps), truth=tru, hybrid=hy,
                        split_nvrs=out["nvrs"], split_sur=out["sur"], wells=np.asarray(wells),
                        **{f"split_{k}": out[k] for k in errs})
    (rep / f"rate_split_{tag}.json").write_text(json.dumps({"rows": rows}, indent=1))


if __name__ == "__main__":
    main()
