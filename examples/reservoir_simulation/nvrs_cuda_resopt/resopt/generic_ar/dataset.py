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

"""Turn any set of NVRS-CUDA runs into training tensors for the generic flow map.

A run is an NVRS OUTDIR (EGRID, INIT, UNRST, SMSPEC, UNSMRY) plus the deck that
produced it (for COMPDAT).  Runs may differ in rock, controls and schedule; they
must share the grid.

Scaling uses fixed constants computed once from the training runs and saved with
the model (pressure: p_ref, p_scale; rates: q_scale), never per-batch statistics,
and never a time maximum: time enters only through dt.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .eclio import (Grid, WellCtl, find_outputs, read_compdat, read_egrid, read_init, read_schedule,
                    read_summary, read_unrst)

RATE_KEYS_PROD = ("WOPR", "WWPR", "WGPR")
RATE_KEYS_INJ = ("WWIR", "WGIR")

# Control channels per completion cell: the deck's TARGETS, not what the simulator delivered
# (delivered rates and the BHP are the well head's outputs):
#   0 producer rate target (stb/day, spread over the completions; 0 on BHP control)
#   1 injector rate target
#   2 producer BHP limit (psia, at every completion; the target on BHP control)
#   3 injector BHP limit
# controls per cell: producer rate target, water-injection target, producer BHP limit,
# injector BHP limit, gas-injection target (Mscf/day; Norne injects gas as well as water)
N_CTRL = 5


@dataclass
class Run:
    grid: Grid
    static: np.ndarray  # (S, Z, X, Y): log10 k_h, log10 k_v, phi, depth (scaled)[, fault], active
    t: np.ndarray  # (n+1,) restart times, days
    state: np.ndarray  # (n+1, 3, Z, X, Y): p, Sw, Sg  (p raw; scaled later)
    controls: np.ndarray  # (n, N_CTRL, Z, X, Y): rate targets and BHP limits per interval
    wells: list  # [(name, [(z, x, y), ...])]
    rates: dict  # well -> (n, 3) delivered oil/water/gas production (or injection in col 1/2)
    inj: dict  # well -> bool
    bhp: dict = None  # well -> (n,) delivered BHP (psia), the well head's 4th output
    ctl: list = None  # per interval {well: WellCtl} -- the schedule the controls came from



def fault_grid(run_dir: Path, shape, multflt="multflt.dat", faults="FAULT_JUN_05.INC"):
    """(Z, X, Y) fault-multiplier field of one member, the Norne way (Get_falt / assign_faults):
    each fault named in the member's MULTFLT file gets its multiplier on the cells its FAULTS
    records list; every other cell is 1.  None when the run has no such files."""
    fm, ff = Path(run_dir) / multflt, Path(run_dir) / faults
    if not (fm.exists() and ff.exists()):
        return None
    import re as _re
    mult = {}
    for ln in fm.read_text(errors="replace").splitlines():
        t = _re.findall(r"'[^']*'|[^\s/]+", ln.split("--", 1)[0])
        if len(t) >= 2 and t[0].upper() != "MULTFLT":
            try:
                mult[t[0].strip("'\"")] = float(t[1])
            except ValueError:
                pass
    nz, nx, ny = shape
    out = np.ones(shape, np.float32)
    for ln in ff.read_text(errors="replace").splitlines():
        t = _re.findall(r"'[^']*'|[^\s/]+", ln.split("--", 1)[0])
        if len(t) >= 7 and t[0].strip("'\"") in mult:
            try:
                i1, i2, j1, j2, k1, k2 = (int(v) for v in t[1:7])
            except ValueError:
                continue
            out[max(k1 - 1, 0):min(k2, nz), max(i1 - 1, 0):min(i2, nx), max(j1 - 1, 0):min(j2, ny)] = mult[t[0].strip("'\"")]
    return out

def control_map(wells, ctl: dict, shape) -> np.ndarray:
    """(N_CTRL, Z, X, Y) raw control map from per-well targets.

    ``wells`` [(name, [(z, x, y), ...])]; ``ctl`` {name: WellCtl}.  Shut wells and wells
    without a control give nothing."""
    c = np.zeros((N_CTRL,) + tuple(shape), np.float32)
    for name, cells in wells:
        w = ctl.get(name)
        if w is None or not w.open or not cells:
            continue
        inj = w.kind == "INJ"
        tgt = 0.0 if w.mode == "BHP" else float(w.target)
        ch = (4 if getattr(w, "phase", "WATER") == "GAS" else 1) if inj else 0
        for (z, x, y) in cells:
            c[ch, z, x, y] += tgt / len(cells)
            c[3 if inj else 2, z, x, y] = float(w.bhp)
    return c


def ctl_from_rates(wells_kind_rate, prod_bhp: float, inj_bhp: float, prod_mode="LRAT") -> dict:
    """{name: WellCtl} from [(name, kind, rate)] -- a plan's rates as targets with BHP limits."""
    return {n: WellCtl("INJ" if k == "INJ" else "PROD", "RATE" if k == "INJ" else prod_mode, float(r),
                       inj_bhp if k == "INJ" else prod_bhp) for n, k, r in wells_kind_rate}


def bhp_limits(run) -> tuple[float, float]:
    """The template run's last producer and injector BHP limits (psia)."""
    pb, ib = 1800.0, 6000.0
    for c in (run.ctl or [])[::-1]:
        ps = [w.bhp for w in c.values() if w.kind == "PROD"]
        is_ = [w.bhp for w in c.values() if w.kind == "INJ"]
        if ps and is_:
            return float(np.median(ps)), float(np.median(is_))
    return pb, ib


def _rate_at(summ, key, well, t0, t1):
    v = summ.vectors.get((key, well))
    if v is None or len(summ.t) == 0:
        return 0.0
    m = (summ.t > t0 + 1e-9) & (summ.t <= t1 + 1e-9)
    return float(np.mean(v[m])) if m.any() else float(np.interp(t1, summ.t, v))


def load_run(out_dir: Path, deck: Path) -> Run:
    f = find_outputs(out_dir)
    missing = [k for k in ("EGRID", "INIT", "UNRST", "SMSPEC", "UNSMRY") if k not in f]
    if missing:
        raise FileNotFoundError(f"{out_dir}: missing {missing} (set ECLOUT 1 in the deck)")
    g = read_egrid(f["EGRID"])
    init = read_init(f["INIT"])
    rst = read_unrst(f["UNRST"])
    summ = read_summary(f["SMSPEC"], f["UNSMRY"])
    kx = g.to_grid(init.get("PERMX", np.ones(g.nactive)), 1.0)
    kz = g.to_grid(init.get("PERMZ", init.get("PERMX", np.ones(g.nactive))), 1.0)
    phi = g.to_grid(init.get("PORO", np.full(g.nactive, 0.2)))
    dep = g.to_grid(init.get("DEPTH", np.zeros(g.nactive)))
    act = g.to_grid(np.ones(g.nactive))
    d0, d1 = dep[act > 0].min(), dep[act > 0].max()
    chans = [np.log10(np.maximum(kx, 1e-3)), np.log10(np.maximum(kz, 1e-3)), phi,
             (dep - d0) / max(d1 - d0, 1.0) * act]
    flt = fault_grid(Path(out_dir), (g.nz, g.nx, g.ny))
    if flt is not None:  # the member's fault multipliers, a history-matched parameter (Norne)
        chans.append(flt * act)
    static = np.stack(chans + [act]).astype(np.float32)
    n1 = len(rst.t)
    state = np.zeros((n1, 3, g.nz, g.nx, g.ny), np.float32)
    for k in range(n1):
        state[k, 0] = g.to_grid(rst.fields["PRESSURE"][k])
        if "SWAT" in rst.fields:
            state[k, 1] = g.to_grid(rst.fields["SWAT"][k])
        if "SGAS" in rst.fields:
            state[k, 2] = g.to_grid(rst.fields["SGAS"][k])
    # wells and completions (0-based z, x, y), active cells only
    wells: dict[str, list] = {}
    for c in read_compdat(deck):
        for kk in range(c.k1, c.k2 + 1):
            z, x, y = kk - 1, c.i - 1, c.j - 1
            if 0 <= z < g.nz and 0 <= x < g.nx and 0 <= y < g.ny and act[z, x, y] > 0:
                if (z, x, y) not in wells.setdefault(c.well, []):  # COMPDAT repeated in later blocks
                    wells[c.well].append((z, x, y))
    names = sorted(wells)
    n = n1 - 1
    sched = read_schedule(deck)
    wl = [(w, wells[w]) for w in names]
    ctrl = np.zeros((n, N_CTRL, g.nz, g.nx, g.ny), np.float32)
    ctls = []
    for k in range(n):
        t0 = float(rst.t[k])
        c = next((cc for a0, a1, cc in sched if a0 - 1e-6 <= t0 < a1 - 1e-6), sched[-1][2] if sched else {})
        ctls.append(c)
        ctrl[k] = control_map(wl, c, (g.nz, g.nx, g.ny))
    rates, inj, bhp = {}, {}, {}
    for w in names:
        r = np.zeros((n, 3), np.float32)
        b = np.zeros(n, np.float32)
        is_inj = any(c.get(w) is not None and c[w].kind == "INJ" for c in ctls)
        for k in range(n):
            t0, t1 = rst.t[k], rst.t[k + 1]
            if is_inj:
                r[k] = (0.0, *(_rate_at(summ, key, w, t0, t1) for key in RATE_KEYS_INJ))
            else:
                r[k] = tuple(_rate_at(summ, key, w, t0, t1) for key in RATE_KEYS_PROD)
            b[k] = _rate_at(summ, "WBHP", w, t0, t1)
        rates[w], inj[w], bhp[w] = r, is_inj, b
    return Run(g, static, rst.t, state, ctrl, wl, rates, inj, bhp, ctls)


@dataclass
class Scales:
    p_ref: float
    p_scale: float
    q_scale: float
    r_scale: np.ndarray  # (3,)

    @staticmethod
    def fit(runs: list[Run]) -> "Scales":
        p = np.concatenate([r.state[:, 0][r.static[-1][None].repeat(len(r.state), 0) > 0] for r in runs])
        q = np.concatenate([r.controls[:, :2][r.controls[:, :2] > 0] for r in runs]) if any((r.controls[:, :2] > 0).any() for r in runs) else np.ones(1)
        rr = np.concatenate([np.concatenate(list(r.rates.values())) for r in runs if r.rates]) if any(r.rates for r in runs) else np.ones((1, 3))
        return Scales(float(np.median(p)), float(p.std() + 1e-6), float(np.percentile(q, 95) + 1e-6),
                      np.percentile(np.abs(rr), 95, axis=0) + 1e-6)

    def to_dict(self):
        return {"p_ref": self.p_ref, "p_scale": self.p_scale, "q_scale": self.q_scale, "r_scale": self.r_scale.tolist()}

    @staticmethod
    def from_dict(d):
        return Scales(d["p_ref"], d["p_scale"], d["q_scale"], np.array(d["r_scale"]))


def scale_controls(c: np.ndarray, s: Scales) -> np.ndarray:
    """Raw (..., N_CTRL, Z, X, Y) controls -> network inputs: rate targets as
    signed log1p(rate/q_scale * 10), BHP limits as bhp/p_ref (0 where there is no well)."""
    q = np.array(c, np.float32, copy=True)
    for ch in (0, 1, 4):  # rate targets (gas injection in Mscf/day, compressed the same way)
        if ch < q.shape[-4]:
            q[..., ch, :, :, :] = np.sign(q[..., ch, :, :, :]) * np.log1p(np.abs(q[..., ch, :, :, :]) / s.q_scale * 10.0)
    q[..., 2:4, :, :, :] = np.minimum(q[..., 2:4, :, :, :], 1.5e4) / s.p_ref
    return q


def scaled(run: Run, s: Scales):
    u = run.state.copy()
    u[:, 0] = (u[:, 0] - s.p_ref) / s.p_scale * run.static[-1]
    return u, scale_controls(run.controls, s)


def pairs(run: Run, s: Scales, J: int = 3):
    """(u_k, u_{k+j}, dt, controls) for j = 1..J where the controls stay constant over the gap."""
    u, q = scaled(run, s)
    out = []
    n = len(run.t) - 1
    for k in range(n):
        for j in range(1, J + 1):
            if k + j > n:
                break
            if j > 1 and not np.allclose(q[k + j - 1], q[k]):
                break
            out.append((k, k + j, float(run.t[k + j] - run.t[k])))
    return u, q, out
