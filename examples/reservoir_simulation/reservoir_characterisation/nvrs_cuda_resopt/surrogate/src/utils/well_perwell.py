# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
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
No absolute (i, j) position: the model must not learn a well by where it is.  A new well (well
placement) is a new row: its completion cells, the surrogate's states there and its rate target.
"""
from __future__ import annotations

import numpy as np

FEATURES = ("p", "So", "Sg", "Sw", "k", "phi", "kh", "n", "depth", "t", "qo_target", "qw_target",
            "qg_target", "open")
Q_SCALE = 10000.0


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


def well_rows(P, So, Sg, Sw, K, Phi, cells, ctrl, t, nz):
    """Features of ONE well for N members: P, So, Sg, Sw (N, T, nx, ny, nz); K, Phi (N, nx, ny, nz);
    cells (ii, jj, kk); ctrl (T, 4) rate targets and open flag at the T report steps; t (T,) days.
    Returns (N, T, 14)."""
    ii, jj, kk = cells
    N, T = P.shape[:2]
    loc = lambda a: a[:, :, ii, jj, kk].mean(-1)  # noqa: E731  (N, T)
    k_c, f_c = K[:, ii, jj, kk], Phi[:, ii, jj, kk]
    stat = np.stack([k_c.mean(1), f_c.mean(1), k_c.sum(1) / 10.0, np.full(N, len(ii) / 20.0),
                     np.full(N, kk.mean() / nz)], 1)  # (N, 5)
    tt = np.broadcast_to((np.asarray(t, float) / float(np.max(t)))[None, :], (N, T))
    c = np.asarray(ctrl, float)
    cs = np.stack([c[:, 0] / Q_SCALE, c[:, 1] / Q_SCALE, c[:, 2] / (Q_SCALE * 100.0), c[:, 3]], 1)  # (T, 4)
    out = np.concatenate([np.stack([loc(P), loc(So), loc(Sg), loc(Sw)], -1),
                          np.broadcast_to(stat[:, None, :], (N, T, 5)),
                          tt[..., None],
                          np.broadcast_to(cs[None], (N, T, 4))], -1)
    return out.astype(np.float32)


def build(P, So, Sg, Sw, K, Phi, comp, wells, ctrl_steps, t, Y=None):
    """Every producer as rows: X (N n_pr, T, 14) member-major (row = m * n_pr + w), and Y (N n_pr, T, 3)
    from Y (N, T, 3 n_pr) if given."""
    nz = P.shape[-1]
    n_pr = len(wells)
    X = np.stack([well_rows(P, So, Sg, Sw, K, Phi, completion_cells(comp[w]), ctrl_steps[:, n], t, nz)
                  for n, w in enumerate(wells)], 1)  # (N, n_pr, T, F)
    X = X.reshape(-1, X.shape[2], X.shape[3])
    if Y is None:
        return X
    Yw = np.stack([Y[:, :, q * n_pr:(q + 1) * n_pr] for q in range(3)], -1)  # (N, T, n_pr, 3)
    Yw = Yw.transpose(0, 2, 1, 3).reshape(-1, Y.shape[1], 3)
    return X, Yw.astype(np.float32)
