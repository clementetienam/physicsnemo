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
"""Per-well layout for the learned well models: one row per well, one model shared by all wells.

The 11 well models of moe_ccr.py read X (N, T, 4 N_pr + 2) and give Y (N, T, 3 N_pr): a well is a
column position, so a well that is not one of the 22 producers cannot be represented.  Here every
(member, producer) pair is a sequence of its own:

    X_well (N N_pr, T, F)   features at THAT well only
    Y_well (N N_pr, T, 3)   its WOPR, WWPR, WGPR (sm3/day)

Features (F = 14), all read at the well's completion cells or from its own schedule:
    0 p        mean pressure at the completion cells (p / maxP, as the surrogate gives it)
    1 So       mean oil saturation
    2 Sg       mean gas saturation
    3 Sw       mean water saturation
    4 k        mean permeability (k / maxK, as the surrogate input)
    5 phi      mean porosity
    6 kh       sum of k over the completion cells / 10 (a productivity measure)
    7 n        number of completion cells / 20
    8 depth    mean layer index / nz
    9 t        report time / last report time
   10 qo*      scheduled oil-rate target (WCONHIST / WCONPROD) / Q_SCALE
   11 qw*      scheduled water-rate target / Q_SCALE
   12 qg*      scheduled gas-rate target / (Q_SCALE x 100)
   13 open     1 if the well is open in that interval, else 0
Geometry features (GEO_FEATURES, appended when the model was trained with them, F = 17):
   14 d_inj    horizontal distance (cells) from the well's completions to the nearest water-injector
               completion / 50 (water arrives sooner at a closer producer)
   15 h_woc    oil-water contact depth minus the completions' mean depth (m) / 100, the contact of the
               well's EQUIL region (EQLNUM): positive above the water
   16 h_goc    completions' mean depth minus the gas-oil contact depth (m) / 100: positive below the gas
No absolute (i, j) position: the model must not learn a well by where it is.  A new well (well
placement) is a new row: its completion cells, the surrogate's states there and its rate target.
"""
from __future__ import annotations

import numpy as np

FEATURES = ("p", "So", "Sg", "Sw", "k", "phi", "kh", "n", "depth", "t", "qo_target", "qw_target",
            "qg_target", "open")
GEO_FEATURES = ("d_inj", "h_woc", "h_goc")
Q_SCALE = 10000.0


def grid_context(sim_dir, water_injector_cells=None):
    """Cell-centre depth and EQLNUM region (both (nx, ny, nz), Norne order), the oil-water and gas-oil
    contact depth per EQUIL region, and the water injectors' completion (i, j) cells (0-based) from the
    deck's schedule unless given.  From FULLNORNE2.EGRID, EQLNUM_0704.prop and owc.dat (EQUIL)."""
    from pathlib import Path
    from forward.tpfa_residual import _read_ecl_unformatted, _grdecl_array
    sim = Path(sim_dir)
    kw = _read_ecl_unformatted(sim / "FULLNORNE2.EGRID")
    nx, ny, nz = (int(v) for v in kw["GRIDHEAD"][1:4])
    zc = kw["ZCORN"].reshape(nz, 2, ny, 2, nx, 2).astype(np.float64)
    depth = zc.mean(axis=(1, 3, 5)).transpose(2, 1, 0)                      # (nx, ny, nz)
    eq = _grdecl_array((sim / "EQLNUM_0704.prop").read_text(errors="replace"), "EQLNUM", nx * ny * nz)
    eqlnum = np.asarray(eq).reshape(nz, ny, nx).transpose(2, 1, 0).astype(int)
    rows, on = [], False  # EQUIL: one record per region, "datum p WOC pcow GOC ..." then "/" and a note
    for line in (sim / "owc.dat").read_text(errors="replace").splitlines():  # the deck INCLUDEs it
        t = line.split("--", 1)[0].strip()
        if not on:
            on = t.upper() == "EQUIL"
            continue
        if not t:
            continue
        if t.startswith("/") or t[0].isalpha():
            if rows:
                break
            on = t.upper() == "EQUIL"  # an EQUIL word elsewhere (a report list): keep looking
            continue
        try:
            rows.append([float(v) for v in t.split("/", 1)[0].split()])
        except ValueError:
            rows, on = [], False
    contacts = {r + 1: (float(row[2]), float(row[4])) for r, row in enumerate(rows)}  # region: (WOC, GOC)
    if water_injector_cells is None:
        from utils.opm_utils import read_compdats2
        from train_rate_proxy import completions
        _, _, wat = read_compdats2(str(sim / "NORPT_NOKH.SCH"), str(sim / "summaryShort.inc"))
        comp = completions(str(sim / "NORPT_NOKH.SCH"), [e[-1] for e in wat])
        water_injector_cells = sorted({(i, j) for rows_ in comp.values() for i, j, _, _ in rows_})
    return {"depth": depth.astype(np.float32), "eqlnum": eqlnum, "contacts": contacts,
            "inj_ij": np.asarray(water_injector_cells, float).reshape(-1, 2)}


def geo_features(cells, ctx, inj_ij=None):
    """(d_inj, h_woc, h_goc) of one well (see GEO_FEATURES) from its completion cells (ii, jj, kk)."""
    ii, jj, kk = cells
    inj = ctx["inj_ij"] if inj_ij is None else np.asarray(inj_ij, float).reshape(-1, 2)
    if len(inj):
        d = np.sqrt((ii[:, None] - inj[None, :, 0]) ** 2 + (jj[:, None] - inj[None, :, 1]) ** 2).min()
    else:
        d = 50.0
    z = float(ctx["depth"][ii, jj, kk].mean())
    reg = np.bincount(ctx["eqlnum"][ii, jj, kk]).argmax()
    woc, goc = ctx["contacts"].get(int(reg), ctx["contacts"][min(ctx["contacts"])])
    return np.array([d / 50.0, (woc - z) / 100.0, (z - goc) / 100.0], np.float32)


def _num(s, default=0.0):
    s = s.strip("'")
    if not s or "*" in s:
        return default
    try:
        return float(s)
    except ValueError:
        return default


def _records(lines, i):
    """The records of the keyword whose name is on line i-1: (list of token lists, next line index)."""
    out = []
    while i < len(lines):
        s = lines[i].split("--")[0].strip()
        i += 1
        if not s:
            continue
        if s.startswith("/"):
            break
        toks = s.replace("/", " ").split()
        # expand n* defaults so positions stay right
        exp = []
        for t in toks:
            if t.endswith("*") and t[:-1].isdigit():
                exp += ["*"] * int(t[:-1])
            else:
                exp.append(t)
        out.append(exp)
    return out, i


def schedule_controls(sch_path, wells):
    """Rate targets in force over each report interval, (n_report, n_wells, 4):
    ORAT, WRAT, GRAT target and open flag, from WCONHIST / WCONPROD / WELOPEN.  Interval k is the
    one that ends at the k-th DATES record (report step k, 1-based k = index + 1)."""
    lines = open(sch_path, errors="replace").read().splitlines()
    idx = {w: n for n, w in enumerate(wells)}
    st = np.zeros((len(wells), 4))
    snaps = []
    i = 0
    while i < len(lines):
        s = lines[i].split("--")[0].strip()
        i += 1
        if not s:
            continue
        kw = s.split()[0]
        if kw in ("WCONHIST", "WCONPROD"):
            recs, i = _records(lines, i)
            for r in recs:
                w = r[0].strip("'")
                if w not in idx:
                    continue
                n = idx[w]
                status = r[1].strip("'").upper() if len(r) > 1 else "OPEN"
                st[n, 0] = _num(r[3]) if len(r) > 3 else 0.0
                st[n, 1] = _num(r[4]) if len(r) > 4 else 0.0
                st[n, 2] = _num(r[5]) if len(r) > 5 else 0.0
                st[n, 3] = 1.0 if status in ("OPEN", "*") else 0.0
        elif kw == "WELOPEN":
            recs, i = _records(lines, i)
            for r in recs:
                w = r[0].strip("'")
                if w in idx and len(r) > 1:
                    st[idx[w], 3] = 1.0 if r[1].strip("'").upper() == "OPEN" else 0.0
        elif kw == "DATES":
            recs, i = _records(lines, i)
            for _ in recs:  # one report step per date
                snaps.append(st.copy())
    return np.asarray(snaps)


def completion_cells(comp_rows):
    """(ii, jj, kk) 0-based cell indices from (i, j, k1, k2) completion rows."""
    cells = [(i, j, k) for i, j, k1, k2 in comp_rows for k in range(k1, k2 + 1)]
    return (np.array([c[0] for c in cells]), np.array([c[1] for c in cells]), np.array([c[2] for c in cells]))


def well_rows(P, So, Sg, Sw, K, Phi, cells, ctrl, t, nz, geo=None, t_scale=None):
    """Features of ONE well for N members: P, So, Sg, Sw (N, T, nx, ny, nz); K, Phi (N, nx, ny, nz);
    cells (ii, jj, kk); ctrl (T, 4) rate targets and open flag at the T report steps; t (T,) days.
    geo: the well's GEO_FEATURES (geo_features), appended as 3 constant columns.
    Returns (N, T, 14), or (N, T, 17) with geo."""
    ii, jj, kk = cells
    N, T = P.shape[:2]
    loc = lambda a: a[:, :, ii, jj, kk].mean(-1)  # noqa: E731  (N, T)
    k_c, f_c = K[:, ii, jj, kk], Phi[:, ii, jj, kk]
    stat = np.stack([k_c.mean(1), f_c.mean(1), k_c.sum(1) / 10.0, np.full(N, len(ii) / 20.0),
                     np.full(N, kk.mean() / nz)], 1)  # (N, 5)
    # tt = np.broadcast_to((np.asarray(t, float) / float(np.max(t)))[None, :], (N, T))
    # t_scale: the training time scale (last trained day, 3312). Scaling by max(t) of the axis passed in
    # only matches training when that axis ends at 3312: a 247-step or out-of-time axis must use t_scale.
    _ts = float(np.max(t)) if t_scale is None else float(t_scale)
    tt = np.broadcast_to((np.asarray(t, float) / _ts)[None, :], (N, T))
    c = np.asarray(ctrl, float)
    cs = np.stack([c[:, 0] / Q_SCALE, c[:, 1] / Q_SCALE, c[:, 2] / (Q_SCALE * 100.0), c[:, 3]], 1)  # (T, 4)
    out = np.concatenate([np.stack([loc(P), loc(So), loc(Sg), loc(Sw)], -1),
                          np.broadcast_to(stat[:, None, :], (N, T, 5)),
                          tt[..., None],
                          np.broadcast_to(cs[None], (N, T, 4))], -1)
    if geo is not None:
        out = np.concatenate([out, np.broadcast_to(np.asarray(geo, np.float32)[None, None], (N, T, len(geo)))], -1)
    return out.astype(np.float32)


def build(P, So, Sg, Sw, K, Phi, comp, wells, ctrl_steps, t, Y=None, ctx=None):
    """Every producer as rows: X (N n_pr, T, 14) member-major (row = m * n_pr + w), and Y (N n_pr, T, 3)
    from Y (N, T, 3 n_pr) if given."""
    nz = P.shape[-1]
    n_pr = len(wells)
    X = np.stack([well_rows(P, So, Sg, Sw, K, Phi, completion_cells(comp[w]), ctrl_steps[:, n], t, nz,
                            geo=None if ctx is None else geo_features(completion_cells(comp[w]), ctx))
                  for n, w in enumerate(wells)], 1)  # (N, n_pr, T, F)
    X = X.reshape(-1, X.shape[2], X.shape[3])
    if Y is None:
        return X
    Yw = np.stack([Y[:, :, q * n_pr:(q + 1) * n_pr] for q in range(3)], -1)  # (N, T, n_pr, 3)
    Yw = Yw.transpose(0, 2, 1, 3).reshape(-1, Y.shape[1], 3)
    return X, Yw.astype(np.float32)


def fill_between_anchors(r10, d10, dA, tgt=None, modes=("history", "liquid", "history")):
    """Rates at every report day from the well model's rates at the trained (anchor) days, the same fill
    as the HM/compare forward (utils/well_open_mask.fill_rates_between_anchors, first version): per rate,
    the ratio rate / schedule target is interpolated in time between the anchors and multiplied by the
    target at each day ("history": the rate's own target, "liquid": ORAT + WRAT), or the rate itself is
    interpolated ("linear", also used where a well has no target at any anchor).
    r10 (n_wells, T10, 3) at days d10; dA (TA,) days; tgt (TA, n_wells, 3) ORAT, WRAT, GRAT targets at dA
    or None (a new well with a constant target: the fill is then linear). Anchor days in dA keep r10."""
    r10 = np.asarray(r10, float)
    d10, dA = np.asarray(d10, float), np.asarray(dA, float)
    n, _, nq = r10.shape
    out = np.zeros((n, len(dA), nq))
    ia = np.array([int(np.argmin(np.abs(dA - d))) for d in d10])
    on = np.abs(dA[ia] - d10) < 0.5
    for q in range(nq):
        for w in range(n):
            ya = r10[w, :, q]
            v = None
            if tgt is not None and modes[q] in ("history", "liquid"):
                hc = tgt[:, w, 0] + tgt[:, w, 1] if modes[q] == "liquid" else tgt[:, w, q]
                ha = np.interp(d10, dA, hc)
                ok = ha > 1e-6
                if ok.any():
                    v = np.interp(dA, d10[ok], ya[ok] / ha[ok]) * hc
            if v is None:
                v = np.interp(dA, d10, ya)
            v[ia[on]] = ya[on]
            out[w, :, q] = np.clip(v, 0.0, None)
    return out
