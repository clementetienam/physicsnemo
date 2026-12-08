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

"""Discrete black-oil residual on the structured (nz, nx, ny) grid for the PINO loss.

This is the equation OPM Flow and NVRS-CUDA solve, written on the logically
Cartesian grid the surrogate predicts on, so the loss is (close to) zero at the
simulator's own solution and nowhere else:

    R_a,i = V_i/dt [ (phi b_a S_a)^{n+1} - (phi b_a S_a)^n ]_i
            + sum_{faces f of i} F_a,f  -  q_a,i                    a = w, o
    R_g,i = V_i/dt [ (phi (b_g S_g + R_s b_o S_o))^{n+1} - (.)^n ]_i
            + sum_f ( F_g,f + (R_s F_o)_f )  -  q_g,i

    F_a,f = C_D * T_f * (b_a k_ra / mu_a)^upstream * (Phi_a,i - Phi_a,j)
    T_f   = harmonic(k_i, k_j) * A_f / L_f * MULTFLT_f,    Phi = p - rho g z

with b = 1/B from the deck's PVTO / PVTG / PVTW (METRIC: bar, m, sm3, day, cP,
mD; C_D = 0.00852702), and injection q > 0 into the cell.

What it replaces in ``Black_oil_seq`` / ``Black_oil`` (binaries_extract.py),
see docs/norne_physics_review.md in nvrs_cuda_resopt for the derivation:

* div(a grad p) was written as grad a . grad p + a * lap p with a Laplacian
  stencil of the wrong sign ([-1, 2, -1]) -> conservative face fluxes.
* the gas divergence summed all nine cross derivatives d(U_x)/dy, ... -> three.
* the gas accumulation used phi(S_g/B_g + R_s S_o/B_o)/dt, the state itself, not
  its change over the step -> differenced.
* total mobility counted the dissolved gas term R_s lambda_o -> volume balance
  sum_a R_a / b_a is the pressure equation.
* PVT came from field-unit correlations with B_g increasing and B_o falling
  with pressure, evaluated at one mean pressure -> deck tables, per cell.
* the residuals went through a per-batch min-max -> a fixed scale, the cell's
  pore volume per step, so the loss is zero iff the residual is.
* every step of an unrolled chunk used the chunk's initial state as "previous"
  -> step n uses the predicted state n-1.
* producer completions had their rates clipped to zero (the data hold only a
  -1 flag there) -> those cells are masked rather than given a wrong sink.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

C_DARCY_METRIC = 0.00852702  # m3/day per (mD * m * bar / cP)
G_METRIC = 0.0980665e-3  # bar per (kg/m3 * m)

_NORNE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PVT_INCLUDE = _NORNE_ROOT / "simulator_data" / "PVT-WET-GAS.INC"


# --------------------------------------------------------------------------- PVT
def _keyword_records(text: str, key: str) -> list[list[list[float]]]:
    """Records of one keyword: list (per table) of rows (list of floats)."""
    lines = []
    for raw in text.splitlines():
        line = raw.split("--", 1)[0].strip()
        if line:
            lines.append(line)
    out, i = [], 0
    while i < len(lines):
        if lines[i].split()[0].upper() == key:
            i += 1
            table, row = [], []
            while i < len(lines):
                tok = lines[i].split()
                if tok and tok[0][0].isalpha():
                    break
                for t in tok:
                    if t == "/":
                        if row:
                            table.append(row)
                            row = []
                        else:  # empty record terminates the table
                            out.append(table)
                            table = []
                        continue
                    if t.endswith("/"):
                        t = t[:-1]
                        if t:
                            row.append(float(t))
                        table.append(row)
                        row = []
                        continue
                    try:
                        row.append(float(t))
                    except ValueError:  # trailing comment text after '/'
                        break
                i += 1
            if table:
                out.append(table)
            break
        i += 1
    return out


@dataclass
class DeckPVT:
    """Saturated black-oil PVT on pressure, read from a METRIC include file."""

    p_o: torch.Tensor  # bubble-point pressures, increasing
    rs: torch.Tensor
    bo: torch.Tensor  # 1/B_o
    mu_o: torch.Tensor
    p_g: torch.Tensor
    bg: torch.Tensor  # 1/B_g
    mu_g: torch.Tensor
    pw_ref: float
    bw_ref: float  # 1/B_w at pw_ref
    cw: float
    mu_w: float
    rho_sc: tuple[float, float, float]  # oil, water, gas
    p_ref_rock: float
    c_rock: float
    rs_max: float | None = None  # cap for undersaturated regions (initial R_s)
    _dev: dict = field(default_factory=dict, repr=False)

    def to(self, device) -> "DeckPVT":
        key = str(device)
        if key not in self._dev:
            names = ("p_o", "rs", "bo", "mu_o", "p_g", "bg", "mu_g")
            self._dev[key] = {n: getattr(self, n).to(device) for n in names}
        return self._dev[key]

    @staticmethod
    def _interp(x, xp, fp):
        idx = torch.clamp(torch.searchsorted(xp.contiguous(), x.contiguous()) - 1, 0, xp.numel() - 2)
        x0, x1 = xp[idx], xp[idx + 1]
        w = (x - x0) / (x1 - x0).clamp(min=1e-12)  # linear extrapolation beyond the ends
        return fp[idx] + w * (fp[idx + 1] - fp[idx])

    def __call__(self, p: torch.Tensor) -> dict[str, torch.Tensor]:
        t = self.to(p.device)
        rs = self._interp(p, t["p_o"], t["rs"]).clamp(min=0.0)
        if self.rs_max is not None:
            rs = rs.clamp(max=self.rs_max)
        x = self.cw * (p - self.pw_ref)
        return {
            "rs": rs,
            "bo": self._interp(p, t["p_o"], t["bo"]).clamp(min=1e-3),
            "mu_o": self._interp(p, t["p_o"], t["mu_o"]).clamp(min=1e-3),
            "bg": self._interp(p, t["p_g"], t["bg"]).clamp(min=1e-3),
            "mu_g": self._interp(p, t["p_g"], t["mu_g"]).clamp(min=1e-4),
            "bw": self.bw_ref * (1.0 + x + 0.5 * x * x),  # ECLIPSE PVTW
            "mu_w": torch.full_like(p, self.mu_w),
        }

    def rock_mult(self, p: torch.Tensor) -> torch.Tensor:
        x = self.c_rock * (p - self.p_ref_rock)
        return 1.0 + x + 0.5 * x * x


def read_deck_pvt(path: str | os.PathLike = DEFAULT_PVT_INCLUDE, region: int = 0) -> DeckPVT:
    text = Path(path).read_text(errors="replace")
    pvto = _keyword_records(text, "PVTO")
    pvtg = _keyword_records(text, "PVTG")
    pvtw = _keyword_records(text, "PVTW")
    dens = _keyword_records(text, "DENSITY")
    rock = _keyword_records(text, "ROCK")

    # PVTO: each "/"-terminated record is "Rs Pbub Bo mu_o [P Bo mu_o]...": the first
    # four values are the saturated point.
    oil = sorted((r[1], r[0], r[2], r[3]) for r in pvto[region] if len(r) >= 4)
    # PVTG: "Pg Rv Bg mu_g [Rv Bg mu_g]...": the first four are the saturated point.
    gas = sorted((r[0], r[2], r[3]) for r in pvtg[region] if len(r) >= 4)

    po, rs, bo, muo = (torch.tensor(c, dtype=torch.float32) for c in zip(*oil))
    pg, bg, mug = (torch.tensor(c, dtype=torch.float32) for c in zip(*gas))
    w = pvtw[min(region, len(pvtw) - 1)][0]
    d = dens[min(region, len(dens) - 1)][0]
    rk = rock[min(region, len(rock) - 1)][0] if rock else [0.0, 0.0]
    return DeckPVT(
        p_o=po, rs=rs, bo=1.0 / bo, mu_o=muo,
        p_g=pg, bg=1.0 / bg, mu_g=mug,
        pw_ref=w[0], bw_ref=1.0 / w[1], cw=w[2], mu_w=w[3],
        rho_sc=(d[0], d[1], d[2]), p_ref_rock=rk[0], c_rock=rk[1],
    )


# --------------------------------------------------------------- relative perm
def stone2_tables(sw, sg, swow, swog):
    """Tabulated two-phase curves (SWOW: sw, krow, krw; SWOG: sg, krog, krg)
    combined with Stone II (Aziz-Settari normalisation)."""

    def interp(x, xp, fp):
        idx = torch.clamp(torch.searchsorted(xp.contiguous(), x.contiguous()) - 1, 0, xp.numel() - 2)
        # tables may repeat a node (Norne SWOF/SGOF do): guard the zero-width interval
        w = ((x - xp[idx]) / (xp[idx + 1] - xp[idx]).clamp(min=1e-12)).clamp(0.0, 1.0)
        return fp[idx] + w * (fp[idx + 1] - fp[idx])

    swow = swow.to(sw.device, torch.float32)
    swog = swog.to(sw.device, torch.float32)
    krow = interp(sw, swow[:, 0], swow[:, 1])
    krw = interp(sw, swow[:, 0], swow[:, 2])
    krog = interp(sg, swog[:, 0], swog[:, 1])
    krg = interp(sg, swog[:, 0], swog[:, 2])
    krocw = swow[0, 1].clamp(min=1e-12)
    kro = krocw * ((krow / krocw + krw) * (krog / krocw + krg) - (krw + krg))
    return krw.clamp(min=0.0), kro.clamp(min=0.0), krg.clamp(min=0.0)


# ------------------------------------------------------------------- geometry
@dataclass
class GridGeometry:
    """Cell geometry and deck multipliers.

    Every field is a scalar, a per-layer vector (nz,) or a cell array
    (nz, nx, ny). The scalar defaults are the medians of FULLNORNE2.EGRID;
    ``deck_geometry`` fills the full per-cell arrays from EGRID + DATA.
    """

    dx: float | torch.Tensor = 91.76
    dy: float | torch.Tensor = 95.54
    dz: float | torch.Tensor = 8.647
    kv_kh: float | torch.Tensor = 1.0  # PERMZ / PERMX (MULTIPLY 'PERMZ' per layer)
    ntg: float | torch.Tensor = 1.0
    multz: float | torch.Tensor = 1.0  # multiplier on the +z face of each cell
    gravity: bool = True


def _cell(x, ref):
    """Broadcast a geometry field to (1, 1, nz, nx, ny) on ref's device."""
    t = torch.as_tensor(x, dtype=ref.dtype, device=ref.device)
    if t.dim() == 1:
        return t.reshape(1, 1, -1, 1, 1)
    if t.dim() == 3:
        return t.reshape((1, 1) + tuple(t.shape))
    return t


def _shift_pair(x, axis):
    """Left/right neighbours along a spatial axis of a (B, T, nz, nx, ny) tensor."""
    n = x.shape[axis]
    return x.narrow(axis, 0, n - 1), x.narrow(axis, 1, n - 1)


def _scatter_div(flux, axis, shape):
    """Net outflow per cell from face fluxes F_{i->i+1} along ``axis``."""
    out = torch.zeros(shape, dtype=flux.dtype, device=flux.device)
    n = shape[axis]
    out.narrow(axis, 0, n - 1).add_(flux)
    out.narrow(axis, 1, n - 1).sub_(flux)
    return out


# --------------------------------------------------------------- deck geometry
def _read_ecl_unformatted(path):
    """Minimal big-endian ECLIPSE unformatted reader: {keyword: np.ndarray}."""
    data = Path(path).read_bytes()
    out, pos, n = {}, 0, len(data)
    types = {b"INTE": ">i4", b"REAL": ">f4", b"DOUB": ">f8", b"LOGI": ">i4", b"CHAR": "S8"}
    while pos < n:
        ln = int.from_bytes(data[pos:pos + 4], "big")
        hdr = data[pos + 4:pos + 4 + ln]
        pos += 8 + ln
        key = hdr[:8].decode(errors="replace").strip()
        cnt = int.from_bytes(hdr[8:12], "big", signed=True)
        typ = hdr[12:16]
        if typ not in types:  # MESS / C0nn: skip their data records
            got = 0
            while got < cnt and pos < n:
                rl = int.from_bytes(data[pos:pos + 4], "big")
                pos += 8 + rl
                got += rl // 8 if typ.startswith(b"C0") else max(rl, 1)
            continue
        itemsize = np.dtype(types[typ]).itemsize
        chunks, got = [], 0
        while got < cnt:
            rl = int.from_bytes(data[pos:pos + 4], "big")
            chunks.append(np.frombuffer(data[pos + 4:pos + 4 + rl], dtype=types[typ]))
            got += rl // itemsize
            pos += 8 + rl
        if key not in out:
            out[key] = np.concatenate(chunks) if chunks else np.zeros(0)
    return out


def _grdecl_array(text, key, size):
    """Full-field GRDECL array (n*value supported), natural ECLIPSE order, or None."""
    toks, on = [], False
    for line in text.splitlines():
        t = line.split("--", 1)[0].split()
        if not t:
            continue
        if not on:
            if t[0].upper() != key:
                continue
            on, t = True, t[1:]
        done = False
        for tok in t:
            if tok.endswith("/"):
                tok = tok[:-1]
                if tok:
                    toks.append(tok)
                done = True
                break
            toks.append(tok)
        if done:
            break
    vals = []
    for tok in toks:
        if "*" in tok:
            r, v = tok.split("*")
            vals.extend([float(v)] * int(r))
        else:
            vals.append(float(tok))
    return np.asarray(vals[:size], dtype=np.float32) if len(vals) >= size else None


def deck_geometry(egrid=None, datafile=None) -> GridGeometry:
    """Per-cell DX/DY/DZ from EGRID (COORD/ZCORN) and PERMZ/MULTZ/NTG from the deck.

    Arrays are returned in the surrogate's (nz, nx, ny) layout.
    """
    egrid = Path(egrid or _NORNE_ROOT / "simulator_data" / "FULLNORNE2.EGRID")
    datafile = Path(datafile or _NORNE_ROOT / "simulator_data" / "FULLNORNE2.DATA")
    kw = _read_ecl_unformatted(egrid)
    nx, ny, nz = (int(v) for v in kw["GRIDHEAD"][1:4])
    coord = kw["COORD"].reshape(ny + 1, nx + 1, 6).astype(np.float64)
    zc = kw["ZCORN"].reshape(nz, 2, ny, 2, nx, 2).astype(np.float64)
    top = coord[..., :2]
    ddx = np.linalg.norm(np.diff(top, axis=1), axis=-1)  # (ny+1, nx)
    ddy = np.linalg.norm(np.diff(top, axis=0), axis=-1)  # (ny, nx+1)
    DX = 0.5 * (ddx[:-1] + ddx[1:])  # (ny, nx)
    DY = 0.5 * (ddy[:, :-1] + ddy[:, 1:])
    DZ = (zc[:, 1] - zc[:, 0]).mean(axis=(2, 4))  # (nz, ny, nx)

    def to_zxy(a):  # (nz, ny, nx) -> (nz, nx, ny)
        return torch.from_numpy(np.ascontiguousarray(np.swapaxes(a, 1, 2))).float()

    shape = (nz, ny, nx)
    geom = GridGeometry(
        dx=to_zxy(np.broadcast_to(DX, shape)),
        dy=to_zxy(np.broadcast_to(DY, shape)),
        dz=to_zxy(np.clip(DZ, 1e-2, None)),
    )
    size = nx * ny * nz

    def include(name):
        f = datafile.parent / name
        return f.read_text(errors="replace") if f.exists() else ""

    ntg = _grdecl_array(include("ntg.dat"), "NTG", size)
    if ntg is not None:
        geom.ntg = to_zxy(ntg.reshape(shape))
    mz = _grdecl_array(include("multz.dat"), "MULTZ", size)
    mz = (np.ones(size, np.float32) if mz is None else mz).reshape(shape).copy()
    kv = np.ones(nz, np.float32)
    mode = None
    for raw in datafile.read_text(errors="replace").splitlines():
        line = raw.split("--", 1)[0].strip()
        if not line:
            continue
        head = line.split()[0].strip("'\"").upper()
        if head in ("MULTIPLY", "EQUALS"):
            mode = head
            continue
        if line.startswith("/"):
            mode = None
            continue
        t = line.replace("'", " ").replace('"', " ").split()
        if mode and len(t) >= 8:
            try:
                v = float(t[1])
                i1, i2, j1, j2, k1, k2 = (int(x) for x in t[2:8])
            except ValueError:
                continue
            if mode == "MULTIPLY" and t[0].upper() == "PERMZ":
                kv[k1 - 1:k2] *= v
            if mode == "EQUALS" and t[0].upper() == "MULTZ":
                mz[k1 - 1:k2, j1 - 1:j2, i1 - 1:i2] = v
    geom.kv_kh = torch.from_numpy(kv)
    geom.multz = to_zxy(mz)
    return geom


# ------------------------------------------------------------------- residual
def blackoil_residual_grid(
    p1, sw1, sg1, p0, sw0, sg0, dt,
    perm, poro, fault, actnum,
    pvt: DeckPVT, kr, geom: GridGeometry,
    qw_inj=None, qg_inj=None, well_mask=None, inactive=None,
):
    """Per-cell residuals in sm3/day on a (B, T, nz, nx, ny) grid.

    ``inactive`` (optional, 1 = removed) drops cells from both the equations and
    the transmissibilities, e.g. cells the simulator deactivated by MINPV.

    ``p`` in bar, ``perm`` in mD, ``dt`` in days (broadcastable), rates in
    sm3/day per cell (injection > 0). ``kr(sw, sg) -> (krw, kro, krg)``.
    Returns dict with 'w', 'o', 'g' residuals, the pore volume per cell, and the
    active mask actually used (actnum and not a masked well cell).
    """
    shape = p1.shape
    # cells flagged active but with zero pore volume or permeability carry no equation
    act = ((actnum > 0.5) & (poro > 0) & (perm > 0)).to(p1.dtype)
    if inactive is not None:
        act = act * (1.0 - (inactive > 0.5).to(p1.dtype))
    dx, dy, dz = _cell(geom.dx, p1), _cell(geom.dy, p1), _cell(geom.dz, p1)
    ntg, kvkh, multz = _cell(geom.ntg, p1), _cell(geom.kv_kh, p1), _cell(geom.multz, p1)
    vol = dx * dy * dz * act
    pv_ref = vol * ntg * poro.clamp(min=0.0)

    def acc(p, sw, sg):
        pr = pvt(p)
        pv = pv_ref * pvt.rock_mult(p)
        so = 1.0 - sw - sg
        return (
            pv * pr["bw"] * sw,
            pv * pr["bo"] * so,
            pv * (pr["bg"] * sg + pr["rs"] * pr["bo"] * so),
        )

    aw1, ao1, ag1 = acc(p1, sw1, sg1)
    aw0, ao0, ag0 = acc(p0, sw0, sg0)

    pr = pvt(p1)
    krw, kro, krg = kr(sw1.clamp(0.0, 1.0), sg1.clamp(0.0, 1.0))
    lam = {
        "w": pr["bw"] * krw / pr["mu_w"],
        "o": pr["bo"] * kro / pr["mu_o"],
        "g": pr["bg"] * krg / pr["mu_g"],
    }
    lam["rs"] = pr["rs"] * lam["o"]
    rho = {
        "w": pr["bw"] * pvt.rho_sc[1],
        "o": pr["bo"] * (pvt.rho_sc[0] + pr["rs"] * pvt.rho_sc[2]),
        "g": pr["bg"] * pvt.rho_sc[2],
    }

    div = {k: torch.zeros_like(p1) for k in ("w", "o", "g")}
    # axis 2 = z (layers, depth increasing with k), 3 = x, 4 = y.
    # Half transmissibilities t = k A / (L/2); face T = C_D t_i t_j / (t_i + t_j).
    half = {
        2: kvkh * perm * dx * dy / (0.5 * dz),
        3: ntg * perm * dy * dz / (0.5 * dx),
        4: ntg * perm * dx * dz / (0.5 * dy),
    }
    for axis, h in half.items():
        h = h.expand(perm.shape[:2] + tuple(shape[2:]))
        hl, hr = _shift_pair(h, axis)
        fl, fr = _shift_pair(fault, axis)
        al, ar = _shift_pair(act, axis)
        T = C_DARCY_METRIC * hl * hr / (hl + hr).clamp(min=1e-12) * torch.minimum(fl, fr) * al * ar
        dz_face = 0.0
        if axis == 2:
            T = T * _shift_pair(multz.expand_as(h), 2)[0]
            if geom.gravity:
                zl, zr = _shift_pair(dz.expand_as(h), 2)
                dz_face = 0.5 * (zl + zr)
        pl, prr = _shift_pair(p1, axis)
        for ph in ("w", "o", "g"):
            rl, rr = _shift_pair(rho[ph], axis)
            # Phi_i - Phi_j with z_j - z_i = dz_face for j below i
            dphi = (pl - prr) + 0.5 * (rl + rr) * G_METRIC * dz_face
            ll, lr = _shift_pair(lam[ph], axis)
            F = T * torch.where(dphi >= 0, ll, lr) * dphi
            div[ph] = div[ph] + _scatter_div(F, axis, shape)
            if ph == "o":
                sl, sr = _shift_pair(lam["rs"], axis)
                Fd = T * torch.where(dphi >= 0, sl, sr) * dphi
                div["g"] = div["g"] + _scatter_div(Fd, axis, shape)

    res = {
        "w": (aw1 - aw0) / dt + div["w"],
        "o": (ao1 - ao0) / dt + div["o"],
        "g": (ag1 - ag0) / dt + div["g"],
    }
    if qw_inj is not None:
        res["w"] = res["w"] - qw_inj
    if qg_inj is not None:
        res["g"] = res["g"] - qg_inj

    mask = act
    if well_mask is not None:
        mask = mask * (1.0 - (well_mask > 0.5).to(p1.dtype))
    for k in res:
        res[k] = res[k] * mask
    return res, pv_ref, mask, pr


def scaled_residuals(res, pv_ref, mask, pr, dt, pvt: DeckPVT):
    """Fixed physical scaling: fraction of the cell's pore volume per step.

    pressured  = sum_a R_a / b_a        (reservoir-volume balance, the pressure eq.)
    saturationd = R_w / b_w
    gasd       = (R_g - R_s R_o) / b_g  (free-gas balance)
    each divided by PV_i / dt.  No batch statistics.
    """
    scale = (pv_ref / dt).clamp(min=1e-6)
    rw = res["w"] / pr["bw"]
    ro = res["o"] / pr["bo"]
    rg = (res["g"] - pr["rs"] * res["o"]) / pr["bg"]
    return {
        "pressured": mask * (rw + ro + rg) / scale,
        "saturationd": mask * rw / scale,
        "gasd": mask * rg / scale,
    }


# --------------------------------------------------------- module configuration
_STATE: dict = {}


def configure(pvt_include=None, geometry: GridGeometry | None = None, rs_max=None):
    """Set the deck PVT include and grid geometry (call once from train.py)."""
    pvt = read_deck_pvt(pvt_include or DEFAULT_PVT_INCLUDE)
    pvt.rs_max = rs_max
    _STATE["pvt"] = pvt
    _STATE["geom"] = geometry or GridGeometry()


def configure_from_cfg(cfg) -> None:
    props = getattr(getattr(cfg, "custom", cfg), "PROPS", {})
    get = (lambda k, d: props.get(k, d)) if hasattr(props, "get") else (lambda k, d: d)
    inc = get("PVT_INCLUDE", None)
    if inc and not os.path.isabs(inc):
        inc = str(_NORNE_ROOT / inc)
    configure(
        inc,
        GridGeometry(
            dx=float(get("DX", 91.76)), dy=float(get("DY", 95.54)),
            dz=float(get("DZ", 8.647)), kv_kh=float(get("KVKH", 1.0)),
        ),
        rs_max=get("RSMAX", None),
    )


def state():
    if "pvt" not in _STATE:
        configure()
    return _STATE["pvt"], _STATE["geom"]


def previous_states(cur, first):
    """State at step n-1 for every step n of an unrolled chunk (B, T, ...)."""
    if cur.shape[1] == 1:
        return first
    return torch.cat([first[:, :1].expand_as(cur[:, :1]), cur[:, :-1]], dim=1)


def norne_pino_residual(
    input_var, actnum, maxP, maxK, maxQw, maxQg, maxT, kr, well_mask=None,
):
    """Adapter for the Norne tensors (normalised as in seq_misc_operation_1)."""
    pvt, geom = state()
    dev = input_var["pressure"].device

    def t(x):
        return torch.as_tensor(np.asarray(x, dtype=np.float32) if not torch.is_tensor(x) else x,
                               device=dev, dtype=torch.float32)

    p1 = input_var["pressure"].float() * t(maxP)
    sw1 = input_var["water_sat"].float()
    sg1 = input_var["gas_sat"].float()
    p0 = previous_states(p1, input_var["pini"].float() * t(maxP))
    sw0 = previous_states(sw1, input_var["sini"].float())
    sg0 = previous_states(sg1, input_var["sgini"].float())
    dt = (input_var["dt"].float() * t(maxT)).clamp(min=1e-6)

    def rate(key, scale):
        q = input_var[key].float().clone()
        q[(q - 0.1).abs() < 1e-7] = 0.0  # the 0.1 "no well" sentinel
        return q.clamp(min=0.0) * t(scale)

    # Cells ACTNUM keeps but the simulator removed (MINPV, pinch-outs) have p = 0
    # in the data: they carry no equation either.
    dead = (input_var["pini"].float() * t(maxP) <= 1.0).float()

    return _residual_core()(
        p1, sw1, sg1, p0, sw0, sg0, dt,
        input_var["perm"].float() * t(maxK), input_var["poro"].float(),
        input_var["fault"].float(), actnum.float(),
        pvt, kr, geom, rate("Qw", maxQw), rate("Qg", maxQg), well_mask, dead,
    )


def _grid_scaled(p1, sw1, sg1, p0, sw0, sg0, dt, perm, poro, fault, actnum, pvt, kr, geom,
                 qw, qg, well_mask, dead):
    """blackoil_residual_grid + scaled_residuals: one elementwise graph."""
    res, pv, mask, pr = blackoil_residual_grid(
        p1, sw1, sg1, p0, sw0, sg0, dt, perm, poro, fault, actnum, pvt, kr, geom,
        qw_inj=qw, qg_inj=qg, well_mask=well_mask, inactive=dead,
    )
    return scaled_residuals(res, pv, mask, pr, dt, pvt)


_CORE: dict = {}


def _residual_core():
    """The residual, fused by torch.compile (~19x faster fwd + bwd on the Ada than eager:
    1.1 vs 20.7 ms for 2 x 22 x 46 x 112); NORNE_COMPILE_PHYS=0 keeps it eager, and a
    compile failure falls back to eager once, with a log line."""
    if "f" not in _CORE:
        f = _grid_scaled
        if os.environ.get("NORNE_COMPILE_PHYS", "1") != "0" and torch.cuda.is_available():
            import torch._dynamo as _dynamo
            _dynamo.config.cache_size_limit = max(_dynamo.config.cache_size_limit, 64)
            compiled = torch.compile(_grid_scaled, dynamic=None)

            def f(*args):
                if _CORE.get("eager"):
                    return _grid_scaled(*args)
                try:
                    return compiled(*args)
                except Exception as e:  # noqa: BLE001
                    import logging
                    logging.getLogger("tpfa_residual").warning(f"torch.compile residual failed ({e}); eager")
                    _CORE["eager"] = True
                    return _grid_scaled(*args)
        _CORE["f"] = f
    return _CORE["f"]
