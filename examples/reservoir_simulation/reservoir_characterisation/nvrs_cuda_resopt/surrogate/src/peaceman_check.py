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
"""Analytical Peaceman well rates, NVRS-CUDA's own well model (2026-12-13).

NVRS-CUDA reports each producer completion's surface rates as (simulator/.../src/well_report.cu,
field_well_rates; well index src/schedule.cpp, peaceman_wi; cell sizes src/cpgrid.cpp):
    qo = (WI kro/(mu_o B_o) + Rv WI krg/(mu_g B_g)) dp
    qw =  WI krw/(mu_w B_w) dp
    qg = (WI krg/(mu_g B_g) + Rs WI kro/(mu_o B_o)) dp,      dp = p - p_wf
    WI = 2 pi C k12 L / ln(r0 / rw),  r0 = 0.28 sqrt(sqrt(k2/k1) d1^2 + sqrt(k1/k2) d2^2) /
                                           (sqrt(sqrt(k2/k1)) + sqrt(sqrt(k1/k2)))
Here the same with the deck's SWOF/SGOF and PVTO/PVTG/PVTW tables; what the surrogate states do not carry
is left out (saturated Rs and Rv, no endpoint scaling, no hysteresis, no capillary pressure).

Test A: NVRS-CUDA's own states and BHPs -> how close the reduced equation is to NVRS-CUDA's rates.
Test B: the surrogate's states (the HM forward, autoregressive) with the same BHPs -> against NVRS-CUDA,
        next to the HM HYBRID well model; at the 10 trained steps and the 11 steps past day 3312.
The BHP is NVRS-CUDA's (the history wells run on rate control: the HM forward has no BHP of its own).
Usage: python peaceman_check.py [OOT run tag, default restart_hold]. GPU only."""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
SUR = HERE.parent
SIM = SUR / "simulator_data"
sys.path.insert(0, str(HERE))
QN = ("WOPR", "WWPR", "WGPR")
C_METRIC = 0.0085267014        # NVRS-CUDA peaceman_wi, METRIC


def _num_rows(lines):
    out = []
    for ln in lines:
        s = ln.split("--")[0].strip()
        if s:
            out.append(s)
    return out


def read_table(path, kw):
    """SWOF / SGOF: (n, 4) array of the first table after keyword kw."""
    L = Path(path).read_text(errors="ignore").splitlines()
    i = next(n for n, ln in enumerate(L) if ln.strip().upper().startswith(kw))
    rows = []
    for ln in L[i + 1:]:
        s = ln.split("--")[0].strip()
        if not s:
            continue
        if s.startswith("/"):
            break
        end = "/" in s
        v = [float(x) for x in s.replace("/", " ").split()]
        if v:
            rows.append(v[:4])
        if end:
            break
    return np.asarray(rows, float)


def read_pvt(path):
    """Saturated PVTO (p, Rs, Bo, muo), saturated PVTG (p, Rv, Bg, mug), PVTW (pref, Bw, cw, muw)."""
    L = Path(path).read_text(errors="ignore").splitlines()

    def block(kw):
        i = next(n for n, ln in enumerate(L) if ln.strip().upper().startswith(kw))
        recs, cur = [], []
        for ln in L[i + 1:]:
            s = ln.split("--")[0].strip()
            if not s:
                continue
            if re.match(r"^[A-Z]{4,}", s):
                break
            end = "/" in s
            v = [float(x) for x in s.replace("/", " ").split()]
            if v:
                cur.append(v)
            if end:
                if cur:
                    recs.append(cur)
                cur = []
                if s.strip() == "/":
                    break
        return recs
    pvto = block("PVTO")    # record: first row (Rs, p, Bo, mu) then undersaturated (p, Bo, mu)
    so = np.asarray([[r[0][1], r[0][0], r[0][2], r[0][3]] for r in pvto if len(r[0]) == 4], float)
    pvtg = block("PVTG")    # record: first row (p, Rv, Bg, mu)
    sg = np.asarray([[r[0][0], r[0][1], r[0][2], r[0][3]] for r in pvtg if len(r[0]) == 4], float)
    pw = block("PVTW")[0][0]
    return so[np.argsort(so[:, 0])], sg[np.argsort(sg[:, 0])], pw


def cell_sizes(egrid):
    """NVRS-CUDA's corner-point extents (cpgrid.cpp): dx, dy = mean of the 4 I / J edges, dz = drop between
    the mean top and mean bottom face depth. Returns (dx, dy, dz, actnum) as (nx, ny, nz) arrays."""
    from compare.sequential.misc_gather_utils import _parse_ech_bin
    e = _parse_ech_bin(str(egrid), ("GRIDHEAD", "COORD", "ZCORN", "ACTNUM"))
    nx, ny, nz = (int(v) for v in e["GRIDHEAD"][0][1:4])
    coord = np.asarray(e["COORD"][0], float).reshape(ny + 1, nx + 1, 6)
    zc = np.asarray(e["ZCORN"][0], float).reshape(2 * nz, 2 * ny, 2 * nx)
    act = np.asarray(e["ACTNUM"][0]).reshape(nz, ny, nx).transpose(2, 1, 0)
    I, J, K = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    V = np.zeros((8, nx, ny, nz, 3))
    for c in range(8):
        a, b, cc = c & 1, (c >> 1) & 1, (c >> 2) & 1
        z = zc[2 * K + cc, 2 * J + b, 2 * I + a]
        pil = coord[J + b, I + a]
        x1, y1, z1, x2, y2, z2 = (pil[..., q] for q in range(6))
        dz_ = np.where(np.abs(z2 - z1) > 1e-9, z2 - z1, 1.0)
        f = np.where(np.abs(z2 - z1) > 1e-9, (z - z1) / dz_, 0.0)
        V[c] = np.stack([x1 + f * (x2 - x1), y1 + f * (y2 - y1), z], -1)
    ln = lambda d: np.sqrt((d ** 2).sum(-1))  # noqa: E731
    ex = sum(ln(V[c | 1] - V[c]) for c in range(8) if not c & 1) / 4
    ey = sum(ln(V[c | 2] - V[c]) for c in range(8) if not c & 2) / 4
    zt = sum(V[c][..., 2] for c in range(8) if not c & 4) / 4
    zb = sum(V[c][..., 2] for c in range(8) if c & 4) / 4
    return ex, ey, np.abs(zb - zt), act, 0.5 * (zt + zb)


def peaceman_wi(d, kx, ky, kz, dx, dy, dz, rw, skin=0.0):
    if d == "X":
        k1, k2, d1, d2, L = ky, kz, dy, dz, dx
    elif d == "Y":
        k1, k2, d1, d2, L = kx, kz, dx, dz, dy
    else:
        k1, k2, d1, d2, L = kx, ky, dx, dy, dz
    if k1 <= 0 or k2 <= 0 or L <= 0 or rw <= 0:
        return 0.0
    r12, r21 = np.sqrt(k1 / k2), np.sqrt(k2 / k1)
    r0 = 0.28 * np.sqrt(r21 * d1 * d1 + r12 * d2 * d2) / (np.sqrt(np.sqrt(k2 / k1)) + np.sqrt(np.sqrt(k1 / k2)))
    if r0 <= rw:
        return 0.0
    den = np.log(r0 / rw) + skin
    return 0.0 if den <= 0 else 2.0 * np.pi * C_METRIC * np.sqrt(k1 * k2) * L / den


def _expand(tok):
    out = []
    for t in tok:
        m = re.match(r"^(\d+)\*$", t)
        out += ["1*"] * int(m[1]) if m else [t]
    return out


def compdat_by_step(sch, n_steps):
    """Completions in force at each report step (state before the k-th DATES, as schedule_controls):
    list over steps of {well: [(i, j, k, dir, diam)]} with only OPEN completions (0-based i, j, k)."""
    lines = Path(sch).read_text(errors="ignore").splitlines()
    cur, out, i = {}, [], 0
    while i < len(lines) and len(out) < n_steps:
        s = lines[i].split("--")[0].strip()
        kw = s.split()[0].upper() if s else ""
        if kw == "DATES":
            j = i + 1
            while j < len(lines):
                t = lines[j].split("--")[0].strip()
                if t == "/":
                    break
                if t:
                    out.append({w: [c for c, o in v.items() if o] for w, v in
                                ((w, {c: o for c, o in d.items()}) for w, d in cur.items())})
                j += 1
            i = j + 1
            continue
        if kw == "WELOPEN":  # with connection items (0 = any) it opens/shuts connections, as NVRS-CUDA / ECLIPSE
            j = i + 1
            while j < len(lines):
                t = lines[j].split("--")[0].strip()
                j += 1
                if not t:
                    continue
                if t.startswith("/"):
                    break
                tok = _expand(t.replace("/", " ").replace("'", "").split())
                if len(tok) < 5 or tok[0] not in cur or "1*" in tok[2:5]:
                    continue
                st = tok[1].upper() in ("OPEN", "AUTO")
                ii, jj, kk = (int(v) for v in tok[2:5])
                for c in cur[tok[0]]:
                    if (ii in (0, c[0] + 1)) and (jj in (0, c[1] + 1)) and (kk in (0, c[2] + 1)):
                        cur[tok[0]][c] = st
            i = j
            continue
        if kw == "COMPDAT":
            j = i + 1
            while j < len(lines):
                t = lines[j].split("--")[0].strip()
                j += 1
                if not t:
                    continue
                if t.startswith("/"):
                    break
                tok = _expand(t.replace("/", " ").replace("'", "").split())
                w, ii, jj, k1, k2 = tok[0], int(tok[1]), int(tok[2]), int(tok[3]), int(tok[4])
                st = tok[5].upper() if len(tok) > 5 else "OPEN"
                diam = float(tok[8]) if len(tok) > 8 and tok[8] != "1*" else 0.2
                d = tok[12].upper() if len(tok) > 12 and tok[12] != "1*" else "Z"
                for kk in range(k1, k2 + 1):
                    cur.setdefault(w, {})[(ii - 1, jj - 1, kk - 1, d, diam)] = st in ("OPEN", "AUTO")
            i = j
            continue
        i += 1
    while len(out) < n_steps:  # past the schedule's last DATES (out-of-time steps): the last state held
        out.append(out[-1] if out else {})
    return out


class Peaceman:
    def __init__(self, perm_file, dev):
        self.dev = dev
        self.swof = read_table(SIM / "SCAL_NORNE.INC", "SWOF")
        self.sgof = read_table(SIM / "SCAL_NORNE.INC", "SGOF")
        self.pvto, self.pvtg, self.pvtw = read_pvt(SIM / "PVT-WET-GAS.INC")
        self.dx, self.dy, self.dz, self.act, self.zc = cell_sizes(SIM / "FULLNORNE2.EGRID")
        nx, ny, nz = self.act.shape
        v = [float(x) for x in Path(perm_file).read_text().split()[1:] if x != "/"]
        self.kx = np.asarray(v[:nx * ny * nz]).reshape(nz, ny, nx).transpose(2, 1, 0)
        mz = np.ones(nz)
        txt = (SIM / "FULLNORNE.DATA").read_text(errors="ignore")
        for m in re.finditer(r"'PERMZ'\s+([0-9.eE+-]+)\s+1\s+46\s+1\s+112\s+(\d+)\s+(\d+)", txt):
            mz[int(m[2]) - 1:int(m[3])] = float(m[1])
        self.kz = self.kx * mz[None, None, :]
        self.swco = float(self.swof[0, 0])

    def wi_cells(self, comps):
        """[(i, j, k, WI)] for a well's open completions in active cells."""
        out = []
        for (i, j, k, d, diam) in comps:
            if self.act[i, j, k] <= 0:
                continue
            w = peaceman_wi(d, self.kx[i, j, k], self.kx[i, j, k], self.kz[i, j, k],
                            self.dx[i, j, k], self.dy[i, j, k], self.dz[i, j, k], 0.5 * diam)
            if w > 0:
                out.append((i, j, k, w, self.zc[i, j, k]))
        return out

    def _interp(self, x, xp, fp):
        xp_t = torch.as_tensor(xp, dtype=torch.float64, device=self.dev)
        fp_t = torch.as_tensor(fp, dtype=torch.float64, device=self.dev)
        x = torch.clamp(x, xp_t[0], xp_t[-1])
        j = torch.clamp(torch.searchsorted(xp_t, x) - 1, 0, len(xp) - 2)
        w = (x - xp_t[j]) / (xp_t[j + 1] - xp_t[j])
        return fp_t[j] + w * (fp_t[j + 1] - fp_t[j])

    def rates(self, p, sw, sg, pwf, wi, z=None):
        """Surface rates (sm3/day) summed over a well's completions. p, sw, sg, wi, z: (n_c,) GPU tensors.
        With z, each completion's flowing pressure is the BHP (datum = shallowest completion, the WELSPECS
        default) plus the wellbore head, as NVRS-CUDA's k.pwf = pwf + conn_dp; mixture density from the
        completions' mobility-weighted reservoir densities."""
        S, G = self.swof, self.sgof
        swc = self.swco
        sw_ = torch.clamp(sw, min=swc)
        krw = self._interp(sw_, S[:, 0], S[:, 1])
        krg = self._interp(sg, G[:, 0], G[:, 1])
        krow = self._interp(sw_ + sg, S[:, 0], S[:, 2])            # NVRS relperm3: Sw_ow = sw + Sg
        krog = self._interp(sg + sw_ - swc, G[:, 0], G[:, 2])     # Sg_go = Sg + sw - swco
        den = sg + sw_ - swc
        kro = torch.where(den > 1e-9, (sg * krog + (sw_ - swc) * krow) / torch.clamp(den, min=1e-9), krow)
        so_, sgt = self.pvto, self.pvtg
        bo = self._interp(p, so_[:, 0], so_[:, 2]); muo = self._interp(p, so_[:, 0], so_[:, 3])
        rs = self._interp(p, so_[:, 0], so_[:, 1])
        bg = self._interp(p, sgt[:, 0], sgt[:, 2]); mug = self._interp(p, sgt[:, 0], sgt[:, 3])
        rv = self._interp(p, sgt[:, 0], sgt[:, 1])
        pref, bw0, cw, muw = self.pvtw[:4]
        X = cw * (p - pref)
        bw = bw0 / (1 + X + X * X / 2)
        lo, lw, lg = wi * kro / (muo * bo), wi * krw / (muw * bw), wi * krg / (mug * bg)
        pw = torch.full_like(p, float(pwf))
        if z is not None:
            ro, rw_, rg = 859.5, 1033.0, 0.854
            rho_o = (ro + rs * rg) / bo; rho_w = rw_ / bw; rho_g = (rg + rv * ro) / bg
            mo, mw, mg = lo * bo, lw * bw, lg * bg                  # reservoir-volume mobilities
            rho = ((mo * rho_o + mw * rho_w + mg * rho_g).sum() / torch.clamp((mo + mw + mg).sum(), min=1e-12))
            pw = pw + rho * 9.80665e-5 * (z - z.min())             # bar
        dp = torch.clamp(p - pw, min=0.0)                          # producers: no backflow counted
        qo = ((lo + rv * lg) * dp).sum()
        qw = (lw * dp).sum()
        qg = ((lg + rs * lo) * dp).sum()
        return torch.stack([qo, qw, qg])


def r2(y, f):
    y, f = np.ravel(y), np.ravel(f)
    return 100.0 * (1 - ((y - f) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12))


def main():
    if not torch.cuda.is_available():
        raise SystemExit("GPU only: no CUDA device")
    dev = torch.device("cuda")
    import scipy.io as sio
    from utils.ecl_binary import EclBinaryParser
    from utils.array_utils import find_first_numeric_row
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
    here = os.getcwd(); os.chdir(tf)
    try:
        vec = EclBinaryParser("FULLNORNE").read_vectors()
    finally:
        os.chdir(here)
    b = vec["WBHP"]
    b = b.iloc[find_first_numeric_row(b):]
    bhp = {w: b[w].to_numpy(float).ravel() for w in wells if w in b.columns}
    nS = T_.shape[0]
    si = np.ravel(sio.loadmat(SUR / "data" / "conversions.mat")["steppi_indices"]).astype(int)
    steps = sorted(set((si - 1).tolist()) | set(range(247, nS)))
    steps = [s for s in steps if (hyb / f"fields_step{s}.npz").exists()]
    comps = compdat_by_step(tf / "NORPT_NOKH.SCH", nS)
    ctrl = schedule_controls(str(tf / "NORPT_NOKH.SCH"), wells)          # (steps, n, 4), open flag [..., 3]
    pm = Peaceman(tf / "permx.dat", dev)
    out = {"nvrs": np.zeros((len(steps), n, 3)), "sur": np.zeros((len(steps), n, 3))}
    for a, s in enumerate(steps):
        F = np.load(hyb / f"fields_step{s}.npz")
        for src, key in (("nvrs", "ref"), ("sur", "cmp")):
            P, SW, SG = F[f"pressure_{key}"], F[f"water_{key}"], F[f"gas_{key}"]
            for w_i, w in enumerate(wells):
                if s < len(ctrl) and ctrl[min(s, len(ctrl) - 1), w_i, 3] < 0.5:
                    continue
                cw = pm.wi_cells(comps[s].get(w, []))
                if not cw or w not in bhp or bhp[w][s] <= 0:
                    continue
                ii = tuple(np.asarray([c[q] for c in cw]) for q in range(3))
                zz = torch.as_tensor([c[4] for c in cw], dtype=torch.float64, device=dev)
                t = lambda A: torch.as_tensor(A[ii], dtype=torch.float64, device=dev)  # noqa: E731
                q = pm.rates(t(P), t(SW), t(SG), float(bhp[w][s]),
                             torch.as_tensor([c[3] for c in cw], dtype=torch.float64, device=dev), zz)
                out[src][a, w_i] = q.cpu().numpy()
    tru = np.stack([T_[steps, q * n:(q + 1) * n] for q in range(3)], -1)
    hy = np.stack([H_[steps, q * n:(q + 1) * n] for q in range(3)], -1)
    ins = np.asarray([s < 247 for s in steps])
    rows = []
    for lab, F_ in (("A  Peaceman on NVRS-CUDA states", out["nvrs"]), ("B  Peaceman on surrogate states", out["sur"]),
                    ("   HM HYBRID well model", hy)):
        r = [lab] + [r2(tru[m][..., q], F_[m][..., q]) for m in (ins, ~ins) for q in range(3)]
        rows.append(r)
    print("-" * 110)
    print(f"| {'model':<34} | {'WOPR in':>8} | {'WWPR in':>8} | {'WGPR in':>8} | {'WOPR out':>8} | "
          f"{'WWPR out':>8} | {'WGPR out':>8} |")
    print("-" * 110)
    for r in rows:
        print(f"| {r[0]:<34} | " + " | ".join(f"{v:8.2f}" for v in r[1:]) + " |")
    print("-" * 110)
    print(f"  R2 % vs NVRS-CUDA; in = the {int(ins.sum())} trained steps, out = the {int((~ins).sum())} steps past "
          f"day 3312; {n} producers; BHP from NVRS-CUDA; run {tag}")
    # scale check: a single factor per rate between Peaceman on NVRS states and NVRS
    for q, qn in enumerate(QN):
        y, f = tru[..., q].ravel(), out["nvrs"][..., q].ravel()
        print(f"  {qn}: sum(NVRS) / sum(Peaceman on NVRS states) = {y.sum() / max(f.sum(), 1e-9):.3f}")
    rep = SUR / "RESULTS" / "PEACEMAN_CHECK"
    rep.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(rep / f"peaceman_{tag}.npz", steps=np.asarray(steps), truth=tru, hybrid=hy,
                        peaceman_nvrs=out["nvrs"], peaceman_sur=out["sur"], wells=np.asarray(wells))
    (rep / f"peaceman_{tag}.json").write_text(json.dumps({"rows": rows}, indent=1))


if __name__ == "__main__":
    main()
