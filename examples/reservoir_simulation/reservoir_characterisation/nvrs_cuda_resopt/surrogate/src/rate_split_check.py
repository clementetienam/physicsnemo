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

    def relperm(self, Sw, Sg, swl):
        """NVRS-CUDA relperm3, end-point scaled three-point branch (SCALECRS YES), drainage curves."""
        T, E = self.T, self.E
        swcr, swu, sgl, sgcr, sgu, sowcr, sogcr = swl + 0.08, 1.0 + 0 * swl, 0 * swl, 0.03 + 0 * swl, \
            1.0 - swl, 0.13 + 0 * swl, 0.07 + 0 * swl
        sw = torch.maximum(Sw, swl)
        Sw_ow = sw + Sg
        Sg_go = Sg + sw - swl
        c = lambda v: torch.full_like(Sw, v)  # noqa: E731
        Sw_w = map_sat3(Sw, swcr, 1 - sowcr - sgl, swu, c(E["sw_cr"]), c(1 - E["so_wcr"] - E["sg_lo"]), c(E["sw_up"]))
        Sg_g = map_sat3(Sg, sgcr, 1 - sogcr - swl, sgu, c(E["sg_cr"]), c(1 - E["so_gcr"] - E["sw_lo"]), c(E["sg_up"]))
        Sw_o = map_sat3(Sw_ow, swl + sgl, swcr + sgl, 1 - sowcr, c(E["sw_lo"] + E["sg_lo"]),
                        c(E["sw_cr"] + E["sg_lo"]), c(1 - E["so_wcr"]))
        Sg_o = map_sat3(Sg_go, sgl, sgcr, 1 - swl - sogcr, c(E["sg_lo"]), c(E["sg_cr"]),
                        c(1 - E["sw_lo"] - E["so_gcr"]))
        krow = self.interp(Sw_o, T["sw"], T["krow"])
        krw = self.interp(Sw_w, T["sw"], T["krw"])
        krog = self.interp(Sg_o, T["sg"], T["krog"])
        krg = self.interp(Sg_g, T["sg"], T["krg"])
        w = sw - swl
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

    def rates(self, rows, P, SW, SG, mode, target, reg):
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
        krw, kro, krg = self.relperm(sw, sg, swl)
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
    out = {"nvrs": np.zeros((len(steps), n, 3)), "sur": np.zeros((len(steps), n, 3))}
    for a, s in enumerate(steps):
        F = np.load(hyb / f"fields_step{s}.npz")
        wl = m.wells_at_step(comps[s])
        for src, key in (("nvrs", "ref"), ("sur", "cmp")):
            P = F[f"pressure_{key}"].astype(float)
            SW, SG = F[f"water_{key}"].astype(float), F[f"gas_{key}"].astype(float)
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
                out[src][a, w_i] = m.rates(wl[w], P, SW, SG, "ORAT" if md == "ORAT" else "RESV", tgt, reg)
    tru = np.stack([T_[steps, q * n:(q + 1) * n] for q in range(3)], -1)
    hy = np.stack([H_[steps, q * n:(q + 1) * n] for q in range(3)], -1)
    ins = np.asarray([s < 247 for s in steps])
    rows = []
    for lab, F_ in (("1  NVRS-CUDA well model, NVRS states", out["nvrs"]),
                    ("2  NVRS-CUDA well model, surrogate", out["sur"]), ("   HM HYBRID well model", hy)):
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
    for q, qn in enumerate(("WOPR", "WWPR", "WGPR")):
        print(f"  {qn}: sum NVRS-CUDA / sum port on NVRS states = "
              f"{tru[..., q].sum() / max(out['nvrs'][..., q].sum(), 1e-9):.3f}")
    rep = SUR / "RESULTS" / "PEACEMAN_CHECK"
    rep.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(rep / f"rate_split_{tag}.npz", steps=np.asarray(steps), truth=tru, hybrid=hy,
                        split_nvrs=out["nvrs"], split_sur=out["sur"], wells=np.asarray(wells))
    (rep / f"rate_split_{tag}.json").write_text(json.dumps({"rows": rows}, indent=1))


if __name__ == "__main__":
    main()
