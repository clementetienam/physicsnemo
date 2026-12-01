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

from .eclio import Grid, find_outputs, read_compdat, read_egrid, read_init, read_summary, read_unrst

RATE_KEYS_PROD = ("WOPR", "WWPR", "WGPR")
RATE_KEYS_INJ = ("WWIR", "WGIR")


@dataclass
class Run:
    grid: Grid
    static: np.ndarray  # (S, Z, X, Y): log10 k_h, log10 k_v, phi, depth (scaled), active
    t: np.ndarray  # (n+1,) restart times, days
    state: np.ndarray  # (n+1, 3, Z, X, Y): p, Sw, Sg  (p raw; scaled later)
    controls: np.ndarray  # (n, 2, Z, X, Y): production / injection rate density per interval
    wells: list  # [(name, [(z, x, y), ...])]
    rates: dict  # well -> (n, 3) oil/water/gas production (or injection in col 1/2)
    inj: dict  # well -> bool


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
    static = np.stack([np.log10(np.maximum(kx, 1e-3)), np.log10(np.maximum(kz, 1e-3)), phi,
                       (dep - d0) / max(d1 - d0, 1.0) * act, act]).astype(np.float32)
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
                wells.setdefault(c.well, []).append((z, x, y))
    names = sorted(wells)
    n = n1 - 1
    ctrl = np.zeros((n, 2, g.nz, g.nx, g.ny), np.float32)
    rates, inj = {}, {}
    for w in names:
        cells = wells[w]
        r = np.zeros((n, 3), np.float32)
        is_inj = False
        for k in range(n):
            t0, t1 = rst.t[k], rst.t[k + 1]
            qo, qw, qg = (_rate_at(summ, key, w, t0, t1) for key in RATE_KEYS_PROD)
            wi, gi = (_rate_at(summ, key, w, t0, t1) for key in RATE_KEYS_INJ)
            if wi + gi > qo + qw + qg:
                is_inj = True
                r[k] = (0.0, wi, gi)
                for (z, x, y) in cells:
                    ctrl[k, 1, z, x, y] += (wi + gi) / len(cells)
            else:
                r[k] = (qo, qw, qg)
                for (z, x, y) in cells:
                    ctrl[k, 0, z, x, y] += (qo + qw + qg) / len(cells)
        rates[w], inj[w] = r, is_inj
    return Run(g, static, rst.t, state, ctrl, [(w, wells[w]) for w in names], rates, inj)


@dataclass
class Scales:
    p_ref: float
    p_scale: float
    q_scale: float
    r_scale: np.ndarray  # (3,)

    @staticmethod
    def fit(runs: list[Run]) -> "Scales":
        p = np.concatenate([r.state[:, 0][r.static[-1][None].repeat(len(r.state), 0) > 0] for r in runs])
        q = np.concatenate([r.controls[r.controls > 0] for r in runs]) if any((r.controls > 0).any() for r in runs) else np.ones(1)
        rr = np.concatenate([np.concatenate(list(r.rates.values())) for r in runs if r.rates]) if any(r.rates for r in runs) else np.ones((1, 3))
        return Scales(float(np.median(p)), float(p.std() + 1e-6), float(np.percentile(q, 95) + 1e-6),
                      np.percentile(np.abs(rr), 95, axis=0) + 1e-6)

    def to_dict(self):
        return {"p_ref": self.p_ref, "p_scale": self.p_scale, "q_scale": self.q_scale, "r_scale": self.r_scale.tolist()}

    @staticmethod
    def from_dict(d):
        return Scales(d["p_ref"], d["p_scale"], d["q_scale"], np.array(d["r_scale"]))


def scaled(run: Run, s: Scales):
    u = run.state.copy()
    u[:, 0] = (u[:, 0] - s.p_ref) / s.p_scale * run.static[-1]
    q = np.sign(run.controls) * np.log1p(np.abs(run.controls) / s.q_scale * 10.0)
    return u, q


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
