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

"""Peaceman well inputs for the surrogate's well model.

For completion c of a well and phase a (surface volumes):

    q_a,c = WI_c * lambda_a,c * (p_c - p_bhp - rho_c g (z_c - z_ref))

    WI_c      = theta * c_D * k_c h_c NTG_c / (ln(r_o / r_w) + s)        (connection factor)
    r_o       = 0.28 sqrt(sqrt(ky/kx) dx^2 + sqrt(kx/ky) dy^2) / ((ky/kx)^1/4 + (kx/ky)^1/4)
    lambda_o  = kro / (mu_o B_o)      lambda_w = krw / (mu_w B_w)
    lambda_g  = krg / (mu_g B_g)      + R_s lambda_o   (gas dissolved in the produced oil)
    injector  : lambda_inj = (krw/mu_w + kro/mu_o + krg/mu_g) / B_w  (total mobility)

kr comes from the deck's SWOF/SGOF (Stone II), mu, B, R_s from its PVTO/PVTG/PVTW --
the same tables the black-oil residual uses (resopt.physics.grid_residual), so nothing
here is re-derived.  The well's control is then applied as the simulator does it: a
rate target gives p_bhp = p_bar - q/PI, held at the BHP limit if that would cross it
(the rate then falls short); on BHP control q = PI (p_bar - p_bhp).  That Peaceman
estimate of (q_o, q_w, q_g, p_bhp) is part of the well model's input and the base its
output corrects.

Units: the NVRS outputs (UNRST, INIT, EGRID) are in FIELD units (psia, ft), the PVT
tables in METRIC (bar, sm3); WI is formed in METRIC (c_D = 0.008527) and the estimates
are returned in the summary's FIELD units (stb/day, Mscf/day, psia).
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import torch

from resopt.physics import grid_residual as gr

from .eclio import _expand, find_outputs, read_egrid, read_init


def _no_grad_unless_kept(fn):
    """torch.no_grad for training (the well model's inputs are data), but the graph is kept when
    the owner's ``keep_graph`` is set: history matching differentiates the data through them."""
    import functools

    @functools.wraps(fn)
    def w(self, *a, **k):
        if getattr(self, "keep_graph", False):
            return fn(self, *a, **k)
        with torch.no_grad():
            return fn(self, *a, **k)
    return w

C_DARCY = 0.008527      # METRIC: sm3/day/bar from mD * m / cP
PSI_PER_BAR = 14.5038
STB_PER_SM3 = 6.28981
MSCF_PER_SM3 = 0.0353147
FT = 0.3048
G = 9.80665

# well-model input columns (per well), in order
COLUMNS = (
    "log10_sum_WI",                         # k, h, NTG, dx, dy, r_w, skin
    "log10_PI_o", "log10_PI_w", "log10_PI_g",  # WI * kr / (mu B) per phase (+ R_s for gas)
    "p_bar",                                # mobility-weighted cell pressure at the datum (scaled)
    "head",                                 # mobility-weighted hydrostatic head to the datum (scaled)
    "Sw", "Sg",                             # WI-weighted completion saturations
    "kro", "krw", "krg",                    # WI-weighted relative permeabilities
    "Bo", "Bw", "log10_Bg",                 # formation volume factors at the cell pressure
    "log10_mu_o", "log10_mu_w", "log10_mu_g",  # viscosities
    "Rs",                                   # solution GOR (/100)
    "rate_target", "bhp_limit", "is_inj", "on_bhp",  # the control
    "est_qo", "est_qw", "est_qg", "est_bhp",  # the Peaceman estimate (scaled like the labels)
    "T",                                    # step end / T_REF
    "So",                                   # WI-weighted completion oil saturation (1 - Sw - Sg)
    "phi", "fault",                         # WI-weighted porosity and fault multiplier: with k, the
                                            # uncertain rock the history matching moves
)
EST = slice(COLUMNS.index("est_qo"), COLUMNS.index("est_bhp") + 1)
# est_model "nvrs": the est_* columns are NVRS-CUDA's own well report on the state
# (PeacemanWells.nvrs_rates) and three physical columns follow
COLUMNS_NVRS = COLUMNS + (
    "rho_col",                              # WI-weighted wellbore column density (g/cc)
    "drawdown",                             # WI-weighted p_cell - pwf_c (scaled by p_scale)
    "f_reverse",                            # share of WI in reverse-flowing completions
)


def _table(text, key):
    m = re.search(rf"^\s*{key}\s*\n(.*?)^\s*/", text, flags=re.M | re.S)
    if not m:
        raise ValueError(f"{key} not found")
    rows = [[float(v) for v in ln.split("--")[0].split()] for ln in m.group(1).splitlines()]
    return torch.tensor([r for r in rows if len(r) >= 3], dtype=torch.float32)


def _compdat_wellbore(deck: Path):
    """Median well-bore diameter (m) and skin over the deck's COMPDAT records."""
    diam, skin = [], []
    lines, k = _expand(Path(deck)), 0
    while k < len(lines):
        if lines[k].split("--", 1)[0].strip().upper() == "COMPDAT":
            k += 1
            while k < len(lines):
                s = lines[k].split("--", 1)[0].strip()
                k += 1
                if not s:
                    continue
                if s == "/":
                    break
                tok = []
                for x in re.findall(r"'[^']*'|\S+", s.rstrip("/")):
                    m = re.fullmatch(r"(\d*)\*", x)
                    tok += [None] * (int(m.group(1)) if m and m.group(1) else 1) if m else [x]
                try:
                    if len(tok) > 8 and tok[8] is not None:
                        diam.append(float(tok[8]))
                    if len(tok) > 10 and tok[10] is not None:
                        skin.append(float(tok[10]))
                except ValueError:
                    pass
            continue
        k += 1
    return (float(np.median(diam)) if diam else 0.1524), (float(np.median(skin)) if skin else 0.0)


def eclipse_default_kr(sw, sg, swof, sgof):
    """NVRS relperm3 (fluid.hpp) without end-point scaling: krw(Sw), krg(Sg) and the
    ECLIPSE / OPM default three-phase oil

        kro = [Sg krog(Sg + Sw' - Swco) + (Sw' - Swco) krow(Sw' + Sg)] / (Sg + Sw' - Swco),
        Sw' = max(Sw, Swco),  Swco = first SWOF saturation,

    blended to (krow + krog)/2 as the denominator vanishes (OPM's 1e-5 regularisation)."""

    def interp(x, xp, fp):
        idx = torch.clamp(torch.searchsorted(xp.contiguous(), x.contiguous()) - 1, 0, xp.numel() - 2)
        w = ((x - xp[idx]) / (xp[idx + 1] - xp[idx]).clamp(min=1e-12)).clamp(0.0, 1.0)
        return fp[idx] + w * (fp[idx + 1] - fp[idx])

    swof = swof.to(sw.device, torch.float32)
    sgof = sgof.to(sw.device, torch.float32)
    swco = swof[0, 0]
    swp = torch.maximum(sw, swco)
    krow = interp(swp + sg, swof[:, 0], swof[:, 1])
    krw = interp(sw, swof[:, 0], swof[:, 2])
    krog = interp(sg + swp - swco, sgof[:, 0], sgof[:, 1])
    krg = interp(sg, sgof[:, 0], sgof[:, 2])
    w = swp - swco
    d = w + sg
    eps = 1e-5
    k2 = 0.5 * (krow + krog)
    k1 = (sg * krog + w * krow) / d.clamp(min=1e-30)
    alpha = ((eps - d) / (eps * 0.5)).clamp(0.0, 1.0)
    kro = torch.where(d <= 0.5 * eps, k2, torch.where(d < eps, alpha * k2 + (1 - alpha) * k1, k1))
    return krw.clamp(min=0.0), kro.clamp(min=0.0), krg.clamp(min=0.0)


class PeacemanWells:
    """Per-well Peaceman inputs for one case (grid, PVT, relperm, well bore).

    est_model: "legacy" (the aggregated Peaceman estimate of older checkpoints) or "nvrs" (the
    estimate is NVRS-CUDA's own well report, ``nvrs_rates``, and COLUMNS_NVRS adds the column
    density, drawdown and reverse-flow share)."""

    est_model = "legacy"

    @property
    def columns(self):
        return COLUMNS_NVRS if self.est_model == "nvrs" else COLUMNS

    def __init__(self, template_out, field_deck, case_deck, kv_kh: float = 0.1):
        self.paths = {"out": str(template_out), "field": str(field_deck), "case": str(case_deck)}
        f = find_outputs(Path(template_out))
        g = read_egrid(f["EGRID"])
        init = read_init(f["INIT"], keys=("DX", "DY", "DZ", "NTG", "DEPTH", "PERMX", "PERMY"))
        cell = lambda k, d: g.to_grid(init[k]) if k in init else np.full((g.nz, g.nx, g.ny), d, np.float32)  # noqa: E731
        self.dx = torch.tensor(cell("DX", 100.0) * FT)
        self.dy = torch.tensor(cell("DY", 100.0) * FT)
        self.dz = torch.tensor(cell("DZ", 10.0) * FT)
        self.ntg = torch.tensor(cell("NTG", 1.0))
        self.depth = torch.tensor(cell("DEPTH", 0.0) * FT)
        kx, ky = cell("PERMX", 1.0), cell("PERMY", 1.0) if "PERMY" in init else cell("PERMX", 1.0)
        self.ky_kx = torch.tensor(np.clip(ky / np.maximum(kx, 1e-6), 1e-3, 1e3).astype(np.float32))
        self.pvt = gr.read_deck_pvt(field_deck)
        ctxt = Path(case_deck).read_text(errors="replace")
        self.swof, self.sgof = _table(ctxt, "SWOF"), _table(ctxt, "SGOF")
        d, self.skin = _compdat_wellbore(field_deck)
        self.rw = 0.5 * d
        self._dev = {}

    def _on(self, dev):
        k = str(dev)
        if k not in self._dev:
            self._dev[k] = {n: getattr(self, n).to(dev) for n in ("dx", "dy", "dz", "ntg", "depth", "ky_kx", "swof", "sgof")}
        return self._dev[k]

    def features(self, u, static, wells, qmap_k, s, t=None):
        """(n_wells, len(COLUMNS)) from the state u (3,Z,X,Y; p scaled), the static channels
        (log10 kx first) and the step's scaled control map (N_CTRL,Z,X,Y)."""
        if self.est_model == "nvrs":
            if getattr(self, "keep_graph", False):  # history matching differentiates through the features
                return self.features_seq(u[None], static, wells, qmap_k[None], s, [float(t or 0.0)])[0]
            with torch.no_grad():
                return self.features_seq(u.detach()[None], static, wells, qmap_k[None], s, [float(t or 0.0)])[0]
        dv = u.device
        c = self._on(dv)
        rs_ = torch.as_tensor(np.asarray(s.r_scale, np.float32), device=dv)
        rows = []
        for name, cells in wells:
            z, x, y = (torch.tensor([cc[i] for cc in cells], device=dv) for i in range(3))
            p_psi = u[0, z, x, y] * s.p_scale + s.p_ref
            p_bar = p_psi / PSI_PER_BAR
            sw, sg = u[1, z, x, y].clamp(0, 1), u[2, z, x, y].clamp(0, 1)
            kx = torch.pow(10.0, static[0, z, x, y])
            r = c["ky_kx"][z, x, y]
            dx, dy, h = c["dx"][z, x, y], c["dy"][z, x, y], c["dz"][z, x, y]
            ro = 0.28 * torch.sqrt(torch.sqrt(r) * dx ** 2 + torch.sqrt(1 / r) * dy ** 2) / (r ** 0.25 + r ** -0.25)
            k_eff = kx * torch.sqrt(r)  # sqrt(kx ky)
            WI = 2 * math.pi * C_DARCY * k_eff * h * c["ntg"][z, x, y] / (torch.log(ro / self.rw) + self.skin)
            WI = WI.clamp(min=1e-9)
            pv = self.pvt(p_bar)
            krw, kro, krg = gr.stone2_tables(sw, sg, c["swof"], c["sgof"])
            lo = kro / pv["mu_o"] * pv["bo"]          # pvt "bo" is 1/B_o
            lw = krw / pv["mu_w"] * pv["bw"]
            lg = krg / pv["mu_g"] * pv["bg"]
            lt = kro / pv["mu_o"] + krw / pv["mu_w"] + krg / pv["mu_g"]
            # hydrostatic head from each completion to the datum (top completion), bar
            rho_o, rho_w, rho_g = self.pvt.rho_sc
            rho = (1 - sw - sg) * rho_o * pv["bo"] + sw * rho_w * pv["bw"] + sg * rho_g * pv["bg"]
            hd = rho * G * (c["depth"][z, x, y] - c["depth"][z, x, y].min()) / 1e5
            # per-well productivity indices: METRIC sm3/day/bar -> FIELD stb/day/psi (gas Mscf/day/psi)
            to_o = STB_PER_SM3 / PSI_PER_BAR
            to_g = MSCF_PER_SM3 / PSI_PER_BAR
            PIo, PIw = (WI * lo).sum() * to_o, (WI * lw).sum() * to_o
            PIg = (WI * (lg + pv["rs"] * lo)).sum() * to_g
            PIinj = (WI * lt * pv["bw"]).sum() * to_o
            wt = WI * lt
            wsum = wt.sum().clamp(min=1e-12)
            pbar = ((wt * (p_bar - hd)).sum() / wsum) * PSI_PER_BAR   # psia at the datum
            head = ((wt * hd).sum() / wsum) * PSI_PER_BAR
            av = lambda v: (WI * v).sum() / WI.sum()  # noqa: E731
            # the control (scaled channels -> physical)
            pr, ir = qmap_k[0, z, x, y].sum(), qmap_k[1, z, x, y].sum()
            pb, ib = qmap_k[2, z, x, y].amax(), qmap_k[3, z, x, y].amax()
            inj = bool((ib > 0) | (ir > 0))
            rate_s = ir if inj else pr
            lim_s = ib if inj else pb
            lim = lim_s * s.p_ref                                            # psia
            ncell = len(cells)
            per = torch.expm1(rate_s / ncell) * s.q_scale / 10.0             # per-cell rate back to stb/day
            q_tgt = per * ncell
            on_bhp = bool(rate_s <= 0) and bool(lim_s > 0)
            zero = torch.zeros((), device=dv)
            if lim_s <= 0:  # no control this step
                est = torch.stack([zero, zero, zero, zero])
            elif inj:
                bhp = torch.minimum(pbar + q_tgt / PIinj.clamp(min=1e-9), lim) if not on_bhp else lim
                qi = (PIinj * (bhp - pbar)).clamp(min=0)
                est = torch.stack([zero, qi, zero, bhp])
            else:
                PIl = (PIo + PIw).clamp(min=1e-9)
                bhp = torch.maximum(pbar - q_tgt / PIl, lim) if not on_bhp else lim
                dp = (pbar - bhp).clamp(min=0)
                est = torch.stack([PIo * dp, PIw * dp, PIg * dp, bhp])
            est_s = torch.cat([est[:3] / rs_, ((est[3] - s.p_ref) / s.p_scale)[None]]) if lim_s > 0 else est
            # keep the estimate in a physical range: from a poor rolled-out state (early in
            # training) Peaceman can give rates far beyond anything the field produces, which
            # the correction cannot cancel.  Labels are O(1) (r_scale = 95th percentile).
            est_s = torch.cat([est_s[:3].clamp(0.0, 5.0), est_s[3:].clamp(-10.0, 10.0)])
            lg10 = lambda v: torch.log10(v.clamp(min=1e-12))  # noqa: E731
            rows.append(torch.stack([
                lg10(WI.sum()), lg10(PIo), lg10(PIw), lg10(PIg),
                (pbar - s.p_ref) / s.p_scale, head / s.p_scale,
                av(sw), av(sg), av(kro), av(krw), av(krg),
                av(1 / pv["bo"]), av(1 / pv["bw"]), lg10(av(1 / pv["bg"])),
                lg10(av(pv["mu_o"])), lg10(av(pv["mu_w"])), lg10(av(pv["mu_g"])),
                av(pv["rs"]) / 100.0,
                rate_s, lim_s, torch.tensor(float(inj), device=dv), torch.tensor(float(on_bhp), device=dv),
                *est_s,
                torch.tensor(float(t or 0.0) / 3650.0, device=dv),
                av(1 - sw - sg), av(static[2, z, x, y]),
                av(static[4, z, x, y]) if static.shape[0] >= 6 else torch.ones((), device=dv),
            ]))
        if not rows:
            return torch.zeros(0, len(COLUMNS), device=dv)
        F = torch.stack(rows)
        return torch.nan_to_num(F, nan=0.0, posinf=10.0, neginf=-10.0).clamp(-20.0, 20.0)

    @_no_grad_unless_kept
    def features_seq(self, U, static, wells, Q, s, t_end):
        """Per-step, per-well features (T, n_wells, len(self.columns)); see _features_seq."""
        F = self._features_seq(U, static, wells, Q, s, t_end)
        if self.est_model != "nvrs" or F.shape[1] == 0:
            return F
        R = self.nvrs_rates(U, static, wells, Q, s)                       # (T, W, 4) physical
        rs_ = torch.as_tensor(np.asarray(s.r_scale, np.float32), device=U.device)
        est = torch.cat([(R[..., :3] / rs_).clamp(0.0, 5.0),
                         ((R[..., 3:] - s.p_ref) / s.p_scale).clamp(-10.0, 10.0)], -1)
        live = (F[..., COLUMNS.index("bhp_limit")] > 0)[..., None]
        F = F.clone()
        F[..., EST] = torch.where(live, est, torch.zeros_like(est))
        D = torch.nan_to_num(self._diag, nan=0.0, posinf=10.0, neginf=-10.0).clamp(-20.0, 20.0)
        return torch.cat([F, torch.where(live, D, torch.zeros_like(D))], -1)

    @_no_grad_unless_kept
    def _features_seq(self, U, static, wells, Q, s, t_end):
        """``features`` for every step and well at once: (T, n_wells, len(COLUMNS)) from the
        states U (T,3,Z,X,Y), the controls Q (T,N_CTRL,Z,X,Y) and the step end times t_end (T,).
        The same formulas, evaluated on all completions of all wells in one pass (per-well
        sums and maxima by segment); the per-well branches become torch.where.  No gradient
        (the well model's inputs are data)."""
        dv = U.device
        T = U.shape[0]
        W = len(wells)
        if W == 0:
            return torch.zeros(T, 0, len(COLUMNS), device=dv)
        c = self._on(dv)
        rs_ = torch.as_tensor(np.asarray(s.r_scale, np.float32), device=dv)
        seg = torch.tensor([j for j, (_, cells) in enumerate(wells) for _ in cells], device=dv)
        z, x, y = (torch.tensor([cc[i] for _, cells in wells for cc in cells], device=dv) for i in range(3))
        ncell = torch.bincount(seg, minlength=W).float()

        def ssum(v):   # (T, Nc) or (Nc,) -> per-well sum (T, W) / (W,)
            if v.dim() == 1:
                return torch.zeros(W, device=dv, dtype=v.dtype).index_add_(0, seg, v)
            return torch.zeros(v.shape[0], W, device=dv, dtype=v.dtype).index_add_(1, seg, v)

        def smax(v):   # (T, Nc) -> per-well max (T, W)
            out = torch.full((v.shape[0], W), -float("inf"), device=dv, dtype=v.dtype)
            return out.scatter_reduce(1, seg[None].expand(v.shape[0], -1), v, "amax", include_self=True)

        # static, per completion
        kx = torch.pow(10.0, static[0, z, x, y])
        r = c["ky_kx"][z, x, y]
        dx, dy, h = c["dx"][z, x, y], c["dy"][z, x, y], c["dz"][z, x, y]
        ro = 0.28 * torch.sqrt(torch.sqrt(r) * dx ** 2 + torch.sqrt(1 / r) * dy ** 2) / (r ** 0.25 + r ** -0.25)
        WI = (2 * math.pi * C_DARCY * kx * torch.sqrt(r) * h * c["ntg"][z, x, y]
              / (torch.log(ro / self.rw) + self.skin)).clamp(min=1e-9)
        dep = c["depth"][z, x, y]
        dmin = torch.full((W,), float("inf"), device=dv).scatter_reduce(0, seg, dep, "amin", include_self=True)
        ddep = dep - dmin[seg]
        # state, per step and completion
        p_bar = (U[:, 0, z, x, y] * s.p_scale + s.p_ref) / PSI_PER_BAR
        sw, sg = U[:, 1, z, x, y].clamp(0, 1), U[:, 2, z, x, y].clamp(0, 1)
        pv = self.pvt(p_bar)
        krw, kro, krg = gr.stone2_tables(sw, sg, c["swof"], c["sgof"])
        lo = kro / pv["mu_o"] * pv["bo"]
        lw = krw / pv["mu_w"] * pv["bw"]
        lg = krg / pv["mu_g"] * pv["bg"]
        lt = kro / pv["mu_o"] + krw / pv["mu_w"] + krg / pv["mu_g"]
        rho_o, rho_w, rho_g = self.pvt.rho_sc
        rho = (1 - sw - sg) * rho_o * pv["bo"] + sw * rho_w * pv["bw"] + sg * rho_g * pv["bg"]
        hd = rho * G * ddep / 1e5
        to_o, to_g = STB_PER_SM3 / PSI_PER_BAR, MSCF_PER_SM3 / PSI_PER_BAR
        PIo, PIw = ssum(WI * lo) * to_o, ssum(WI * lw) * to_o
        PIg = ssum(WI * (lg + pv["rs"] * lo)) * to_g
        PIinj = ssum(WI * lt * pv["bw"]) * to_o
        wt = WI * lt
        wsum = ssum(wt).clamp(min=1e-12)
        pbar = ssum(wt * (p_bar - hd)) / wsum * PSI_PER_BAR
        head = ssum(wt * hd) / wsum * PSI_PER_BAR
        wis = ssum(WI)
        av = lambda v: ssum(WI * v) / wis  # noqa: E731
        # the control
        qz = Q[:, :, z, x, y]                                   # (T, N_CTRL, Nc)
        pr, ir = ssum(qz[:, 0]), ssum(qz[:, 1])
        pb, ib = smax(qz[:, 2]), smax(qz[:, 3])
        inj = (ib > 0) | (ir > 0)
        rate_s = torch.where(inj, ir, pr)
        lim_s = torch.where(inj, ib, pb)
        lim = lim_s * s.p_ref
        q_tgt = torch.expm1(rate_s / ncell) * s.q_scale / 10.0 * ncell
        on_bhp = (rate_s <= 0) & (lim_s > 0)
        bhp_i = torch.where(on_bhp, lim, torch.minimum(pbar + q_tgt / PIinj.clamp(min=1e-9), lim))
        qi = (PIinj * (bhp_i - pbar)).clamp(min=0)
        bhp_p = torch.where(on_bhp, lim, torch.maximum(pbar - q_tgt / (PIo + PIw).clamp(min=1e-9), lim))
        dp = (pbar - bhp_p).clamp(min=0)
        zero = torch.zeros_like(pbar)
        est = torch.where(inj[..., None], torch.stack([zero, qi, zero, bhp_i], -1),
                          torch.stack([PIo * dp, PIw * dp, PIg * dp, bhp_p], -1))
        est_s = torch.cat([est[..., :3] / rs_, ((est[..., 3:] - s.p_ref) / s.p_scale)], -1)
        est_s = torch.where((lim_s > 0)[..., None], est_s, torch.zeros_like(est_s))
        est_s = torch.cat([est_s[..., :3].clamp(0.0, 5.0), est_s[..., 3:].clamp(-10.0, 10.0)], -1)
        lg10 = lambda v: torch.log10(v.clamp(min=1e-12))  # noqa: E731
        tt = torch.as_tensor(np.asarray(t_end, np.float32), device=dv)[:, None].expand(T, W) / 3650.0
        F = torch.cat([torch.stack([
            lg10(wis).expand(T, W), lg10(PIo), lg10(PIw), lg10(PIg),
            (pbar - s.p_ref) / s.p_scale, head / s.p_scale,
            av(sw), av(sg), av(kro), av(krw), av(krg),
            av(1 / pv["bo"]), av(1 / pv["bw"]), lg10(av(1 / pv["bg"])),
            lg10(av(pv["mu_o"])), lg10(av(pv["mu_w"])), lg10(av(pv["mu_g"])),
            av(pv["rs"]) / 100.0,
            rate_s, lim_s, inj.float(), on_bhp.float()], -1), est_s, tt[..., None],
            av(1 - sw - sg)[..., None],
            (ssum(WI * static[2, z, x, y]) / wis).expand(T, W)[..., None],
            ((ssum(WI * static[4, z, x, y]) / wis) if static.shape[0] >= 6
             else torch.ones(W, device=dv)).expand(T, W)[..., None]], -1)
        return torch.nan_to_num(F, nan=0.0, posinf=10.0, neginf=-10.0).clamp(-20.0, 20.0)

    def _deck_dxdy(self):
        """DXV / DYV from the run deck (metres, METRIC decks), or (None, None)."""
        if not hasattr(self, "_dxdy"):
            self._dxdy = (None, None)
            try:
                txt = Path(self.paths["field"]).read_text(errors="replace")
                vals = []
                for key in ("DXV", "DYV"):
                    m = re.search(rf"^\s*{key}\s*\n(.*?)/", txt, flags=re.M | re.S)
                    v = []
                    for tok in m.group(1).split("--")[0].split():
                        n_, _, x_ = tok.rpartition("*")
                        v += [float(x_)] * (int(n_) if n_ else 1)
                    vals.append(torch.tensor(v))
                if "METRIC" in txt:
                    self._dxdy = tuple(vals)
            except (AttributeError, ValueError, OSError):
                pass
        return self._dxdy

    @_no_grad_unless_kept
    def nvrs_rates(self, U, static, wells, Q, s, n_iter: int = 8, lag: bool = False):
        """NVRS-CUDA's own well report applied to states U (T,3,Z,X,Y; scaled like ``s``).

        Term for term what ``field_well_rates`` (well_report.cu) evaluates on a converged
        state, so the surrogate's pressure / saturation fields give the rates NVRS would
        report for them:

            WI_c   = 2 pi C sqrt(kx ky) dz / (ln(r0/rw) + skin)        (schedule.cpp peaceman_wi,
                     r0 = 0.28 sqrt(sqrt(ky/kx) dx^2 + sqrt(kx/ky) dy^2) / ((ky/kx)^1/4 + (kx/ky)^1/4))
            pwf_c  = BHP + dp_c,  dp_c = sum_{above} g rho_seg (z - z_above) from the WELSPECS
                     datum (default: the top completion); rho_seg is the reservoir-volume mixture
                     flowing up through the segment (this and all deeper perforations, OPM style)
            draw_c = p_o,c - pwf_c                      (SIGNED: a reverse completion re-injects)
            q_o    = sum_c WI_c b_o kro/mu_o draw_c                      (no VAPOIL here: r_v = 0)
            q_w    = sum_c WI_c b_w krw/mu_w draw_c
            q_g    = sum_c WI_c (b_g krg/mu_g + R_s b_o kro/mu_o) draw_c

        A rate-controlled producer takes pwf = (sum A theta - q) / sum A held at the BHP limit
        (apply_producer_rate_targets); an injector delivers its rate up to the completion's BHP
        ceiling.  Returns (T, n_wells, 4): q_o stb/day, q_w stb/day, q_g Mscf/day, BHP psia."""
        dv = U.device
        T, W = U.shape[0], len(wells)
        if W == 0:
            return torch.zeros(T, 0, 4, device=dv)
        c = self._on(dv)
        seg = torch.tensor([j for j, (_, cells) in enumerate(wells) for _ in cells], device=dv)
        z, x, y = (torch.tensor([cc[i] for _, cells in wells for cc in cells], device=dv) for i in range(3))
        ncell = torch.bincount(seg, minlength=W).float()

        def ssum(v):
            return torch.zeros(v.shape[0], W, device=dv, dtype=v.dtype).index_add_(1, seg, v)

        def smax(v):
            out = torch.full((v.shape[0], W), -float("inf"), device=dv, dtype=v.dtype)
            return out.scatter_reduce(1, seg[None].expand(v.shape[0], -1), v, "amax", include_self=True)

        # WI, no NTG (peaceman_wi uses the grid permeability and the full cell height)
        kx = torch.pow(10.0, static[0, z, x, y])
        r = c["ky_kx"][z, x, y]
        dx, dy, h = c["dx"][z, x, y], c["dy"][z, x, y], c["dz"][z, x, y]
        dxv, dyv = self._deck_dxdy()
        if dxv is not None:
            dx, dy = dxv.to(dv, torch.float32)[x], dyv.to(dv, torch.float32)[y]
        ro = 0.28 * torch.sqrt(torch.sqrt(r) * dx ** 2 + torch.sqrt(1 / r) * dy ** 2) / (r ** 0.25 + r ** -0.25)
        den = torch.log(ro / self.rw) + self.skin
        WI = torch.where((ro > self.rw) & (den > 0), 2 * math.pi * C_DARCY * kx * torch.sqrt(r) * h / den,
                         torch.zeros_like(kx))
        dep = c["depth"][z, x, y]
        # completions sorted by (well, depth): the track from the well head, all wells at once
        perm = torch.argsort(seg.double() * 1e7 + dep.double())
        seg_s, dep_s = seg[perm], dep[perm]
        first = torch.ones_like(seg_s, dtype=torch.bool)
        first[1:] = seg_s[1:] != seg_s[:-1]
        start = torch.nonzero(first).flatten()                     # sorted index of each well's top
        dz_s = torch.where(first, torch.zeros_like(dep_s), dep_s - torch.roll(dep_s, 1))

        def seg_cumsum(xs):
            """inclusive cumsum down each well's track, (T, Nc) in sorted order"""
            cs = xs.cumsum(1)
            base = torch.where(start > 0, cs[:, (start - 1).clamp(min=0)], torch.zeros_like(cs[:, start]))
            idx = torch.cumsum(first.long(), 0) - 1                 # well number of each sorted entry
            return cs - base[:, idx]

        def unsort(xs):
            out = torch.empty_like(xs)
            out[:, perm] = xs
            return out
        # state
        p = (U[:, 0, z, x, y] * s.p_scale + s.p_ref) / PSI_PER_BAR           # bar (oil pressure)
        sw, sg = U[:, 1, z, x, y].clamp(0, 1), U[:, 2, z, x, y].clamp(0, 1)
        pv = self.pvt(p)
        krw, kro, krg = eclipse_default_kr(sw, sg, c["swof"], c["sgof"])
        Mo, Mw, Mg = kro / pv["mu_o"], krw / pv["mu_w"], krg / pv["mu_g"]
        bo, bw, bg, rs = pv["bo"], pv["bw"], pv["bg"], pv["rs"]
        rho_osc, rho_wsc, rho_gsc = self.pvt.rho_sc
        rho_o = (rho_osc + rs * rho_gsc) * bo
        rho_w = rho_wsc * bw
        rho_g = rho_gsc * bg
        Ao = WI * bo * Mo                       # surface productivities per completion
        Aw = WI * bw * Mw
        Ag = WI * (bg * Mg + rs * bo * Mo)
        At = WI * (Mo + Mw + Mg)
        # control
        qz = Q[:, :, z, x, y]
        pr, ir = ssum(qz[:, 0]), ssum(qz[:, 1])
        pb, ib = smax(qz[:, 2]), smax(qz[:, 3])
        inj = (ib > 0) | (ir > 0)
        rate_s = torch.where(inj, ir, pr)
        lim_s = torch.where(inj, ib, pb)
        lim = lim_s * s.p_ref / PSI_PER_BAR                                     # bar
        q_tgt = torch.expm1(rate_s / ncell) * s.q_scale / 10.0 * ncell / STB_PER_SM3   # sm3/day
        on_bhp = (rate_s <= 0) & (lim_s > 0)
        g = G / 1e5                                                              # bar per (kg/m3 m)

        def column(rho_c):
            """dp (T, Nc): sum over the segments above each connection of g rho_seg dz, from the
            datum (each well's top completion) down the track."""
            return unsort(seg_cumsum(g * rho_c[:, perm] * dz_s))

        def seg_density(so, sw_, sg_):
            """OPM StandardWellConnections: the reservoir-volume mixture flowing up through each
            segment = this and every deeper perforation (surface rates in, as NVRS does)."""
            def below(x):                                            # this and every deeper one
                xs = x[:, perm]
                inc = seg_cumsum(xs)
                tot = torch.zeros(xs.shape[0], len(start), device=dv, dtype=xs.dtype).index_add_(
                    1, torch.cumsum(first.long(), 0) - 1, xs)
                return unsort(tot[:, torch.cumsum(first.long(), 0) - 1] - inc + xs)
            os_, ws_, gs_ = below(so).abs(), below(sw_).abs(), below(sg_).abs()
            qo_r = os_ / bo.clamp(min=1e-30)
            qg_r = (gs_ - rs * os_).clamp(min=0) / bg.clamp(min=1e-30)
            qw_r = ws_ / bw.clamp(min=1e-30)
            qt = qo_r + qw_r + qg_r
            mix = (qo_r * rho_o + qw_r * rho_w + qg_r * rho_g) / qt.clamp(min=1e-30)
            lt_ = (Mo + Mw + Mg).clamp(min=1e-30)
            loc = (Mo * rho_o + Mw * rho_w + Mg * rho_g) / lt_
            return torch.where(qt > 0, mix, loc)

        # WELLXFLOW 2 (the run decks' setting): a completion whose cell sits below the flowing
        # pressure takes the WELLBORE stream back at its total mobility.  The stream is the
        # surface composition of the gross forward inflow, completed by a damped fixed point on
        # the reverse completions (well_report.cu evaluate_well_stream).
        lam = WI * (Mo + Mw + Mg)

        def stream(draw):
            prod = draw > 0
            gross = torch.stack([ssum(Ao * draw * prod), ssum(Aw * draw * prod), ssum(Ag * draw * prod)], -1)
            gt = gross.sum(-1, keepdim=True)
            mix = torch.where(gt > 0, gross / gt.clamp(min=1e-30), torch.tensor([1.0, 0.0, 0.0], device=dv))
            qres = lam * draw.clamp(max=0)
            for _ in range(20):
                mo, mw, mg = (mix[..., i][:, seg] for i in range(3))
                vr = mw / bw + mo / bo + (mg - rs * mo).clamp(min=0) / bg
                qs = torch.where(prod, torch.zeros_like(qres), qres / vr.clamp(min=1e-20))
                net = gross + torch.stack([ssum(mo * qs), ssum(mw * qs), ssum(mg * qs)], -1)
                net = net.clamp(min=0)
                nt = net.sum(-1, keepdim=True)
                new = torch.where(nt > 0, net / nt.clamp(min=1e-30), mix)
                mix = 0.5 * mix + 0.5 * new
            mo, mw, mg = (mix[..., i][:, seg] for i in range(3))
            vr = mw / bw + mo / bo + (mg - rs * mo).clamp(min=0) / bg
            qs = qres / vr.clamp(min=1e-20)
            # surface rates per completion as the assembly carries them (column density)
            so = torch.where(prod, Ao * draw, mo * qs)
            sw_ = torch.where(prod, Aw * draw, mw * qs)
            sg_ = torch.where(prod, Ag * draw, mg * qs)
            # and as the report sums them (well_report.cu field_well_rates, xflow branch)
            ro = torch.where(prod, Ao * draw, bo * mo * qres)
            rw = torch.where(prod, Aw * draw, bw * mw * qres)
            rg = torch.where(prod, Ag * draw, (bg * mg + rs * bo * mo) * qres)
            return (so, sw_, sg_), (ro, rw, rg)

        # The column is built from the completion rates (NVRS updates it from the current well
        # state); every step is solved to its own fixed point from the drawdown-independent
        # productivities.  lag=True walks the steps in order seeding each from the previous one
        # (NVRS's history: a dead well stays dead), which over 120-day report steps kills wells
        # NVRS's sub-steps keep alive, so it is off by default.
        def solve(rho_c):
            for _ in range(max(1, n_iter)):
                dp = column(rho_c)
                theta = p - dp
                sA, sAt = ssum(Ao + Aw), ssum((Ao + Aw) * theta)
                pw = torch.where(on_bhp, lim, torch.maximum((sAt - q_tgt) / sA.clamp(min=1e-12), lim))
                draw = theta - pw[:, seg]
                surf, rep = stream(draw)
                rho_c = seg_density(*surf)
            return rho_c, pw, draw, rep

        rho_seed = seg_density(Ao, Aw, Ag)
        if not lag:
            rho_c, pwf_w, draw, (qo_c, qw_c, qg_c) = solve(rho_seed)
        else:
            qo_c = torch.zeros_like(p); qw_c = torch.zeros_like(p); qg_c = torch.zeros_like(p)
            pwf_w, draw, rho_c, prev = lim.clone(), torch.zeros_like(p), rho_seed.clone(), None
            for k in range(T):
                r0 = rho_seed.clone()
                if prev is not None:
                    r0[k] = prev
                rc, pw, dr, rep = solve(r0)
                prev = rho_c[k] = rc[k]
                pwf_w[k], draw[k] = pw[k], dr[k]
                qo_c[k], qw_c[k], qg_c[k] = rep[0][k], rep[1][k], rep[2][k]
        # a producer that cannot flow at its limit (net reservoir rate <= 0) delivers nothing
        qres_net = ssum(qo_c / bo.clamp(min=1e-30) + qw_c / bw.clamp(min=1e-30)
                        + (qg_c - rs * qo_c).clamp(min=0) / bg.clamp(min=1e-30))
        dead = (qres_net <= 0)[:, seg]
        qo_c = torch.where(dead, torch.zeros_like(qo_c), qo_c)
        qw_c = torch.where(dead, torch.zeros_like(qw_c), qw_c)
        qg_c = torch.where(dead, torch.zeros_like(qg_c), qg_c)
        # per-well physical diagnostics for the learned well models (generic, dimensionless-ish):
        # WI-weighted column density (g/cc), WI-weighted drawdown (scaled by p_scale), and the
        # share of WI in reverse-flowing completions
        WIt = WI[None].expand(T, -1)
        wis = ssum(WIt).clamp(min=1e-12)
        self._diag = torch.stack([ssum(WIt * rho_c) / wis / 1000.0,
                                  ssum(WIt * draw) / wis * PSI_PER_BAR / s.p_scale,
                                  ssum(WIt * (draw < 0)) / wis], -1)
        qo, qw, qg = ssum(qo_c), ssum(qw_c), ssum(qg_c)
        # injector: the target split by WI, accepted up to the BHP ceiling (water column head)
        dpi = column(rho_w)
        wsum = ssum(WI[None].expand(T, -1)).clamp(min=1e-12)
        cap = (WI * (Mo + Mw + Mg) * bw * ((lim[:, seg] + dpi) - p).clamp(min=0))
        qwi = torch.minimum(q_tgt[:, seg] * WI / wsum[:, seg], cap)
        sAi = ssum(WI * (Mo + Mw + Mg) * bw).clamp(min=1e-12)
        bhp_i = torch.minimum((ssum(WI * (Mo + Mw + Mg) * bw * (p - dpi)) + q_tgt) / sAi, lim)
        qw = torch.where(inj, ssum(qwi), qw)
        qo = torch.where(inj, torch.zeros_like(qo), qo)
        qg = torch.where(inj, torch.zeros_like(qg), qg)
        bhp = torch.where(inj, bhp_i, pwf_w)
        live = lim_s > 0
        out = torch.stack([qo * STB_PER_SM3, qw * STB_PER_SM3, qg * MSCF_PER_SM3, bhp * PSI_PER_BAR], -1)
        return torch.where(live[..., None], out, torch.zeros_like(out))
