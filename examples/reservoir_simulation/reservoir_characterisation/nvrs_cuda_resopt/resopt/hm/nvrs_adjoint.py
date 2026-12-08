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

"""History matching with gradients from NVRS-CUDA itself (adjoint or tangent linear).

The simulator records its trajectory (deck keyword ``ADJOINT 1``) and, after the
forward run, returns dF/dlog(m) for log multipliers of in-layer transmissibility
and pore volume per layer:

* adjoint (default):      all 2 x n_layers parameters for one backward pass;
* tangent linear:         ``NVRS_ADJ_TL="T:3,PV:3"``, forward solves only, cost per
                          parameter; used to check the adjoint.

F is the data misfit 1/2 sum ((p - d)/sigma)^2 over an observation file
(``NVRS_ADJ_OBS``), and the parameter vector reaches the simulator through
``NVRS_ADJ_MULT`` (lines "T|PV layer multiplier").  This module builds those
files, runs NVRS, reads the gradient back and minimises the regularised misfit
(randomised-maximum-likelihood style) with L-BFGS-B:

    J(x) = F(m = exp(x)) + 1/2 ||(x - x_prior) / s_prior||^2

Twin experiment (run on the Linux/cluster side where NVRS is built):

    python -m resopt.hm.nvrs_adjoint twin --deck decks/NORNE.DATA --nvrs-dir <cuda dir> \\
        --dtseq dt_sequence.txt --layers 22 --sigma 5 --iters 15 --out runs/nvrs_hm
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from resopt import permspace as ps  # m <-> k: ln k or k / maxK


# ----------------------------------------------------------------- simulator I/O
@dataclass
class NvrsCase:
    deck: Path                 # NVRS run deck (e.g. decks/NORNE.DATA)
    nvrs_dir: Path             # directory holding the nvrs_cuda binary
    work: Path                 # scratch directory for decks and outputs
    dtseq: Path | None = None  # imposed substeps: identical paths across runs
    gpu: str = "0"
    extra: str = "ONLINEPRIOR 0\nNEWTONTOL 1e-6\n"
    env: dict = field(default_factory=dict)

    def run(self, tag: str, mult: dict | None = None, obs: Path | None = None,
            adjoint: bool = True, tl: str = "", steps_only_objective: bool = False) -> Path:
        """Run NVRS once; return its output directory."""
        self.work.mkdir(parents=True, exist_ok=True)
        out = self.work / f"OUT_{tag}"
        deck = self.work / f"{tag}.DATA"
        txt = Path(self.deck).read_text(errors="replace")
        txt = re.sub(r"^OUTDIR\s+\S+", "", txt, flags=re.M)
        txt += f"\nOUTDIR {out}\n" + self.extra + ("ADJOINT 1\n" if adjoint else "")
        if self.dtseq:
            txt += f"DTSEQFILE {self.dtseq}\n"
        deck.write_text(txt)
        env = dict(os.environ, NVRS_AUTOPLOT="0", CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=self.gpu, **self.env)
        if mult:
            mf = self.work / f"{tag}.mult"
            mf.write_text("".join(f"{k} {l} {v:.12g}\n" for (k, l), v in mult.items()))
            env["NVRS_ADJ_MULT"] = str(mf)
        if obs:
            env["NVRS_ADJ_OBS"] = str(obs)
        if tl:
            env["NVRS_ADJ_TL"] = tl
            env["NVRS_ADJ_SKIPBACK"] = "1"
        if steps_only_objective:
            env["NVRS_ADJ_STEPS"] = "0"
        log = self.work / f"{tag}.log"
        with open(log, "w") as f:
            subprocess.run(["mpirun", "-n", "1", "./nvrs_cuda", str(deck)], cwd=self.nvrs_dir,
                           env=env, stdout=f, stderr=subprocess.STDOUT, check=False)
        return out


def read_gradient(out: Path, which: str = "adjoint") -> tuple[float, dict]:
    path = out / ("adjoint_gradient.txt" if which == "adjoint" else "tangent_gradient.txt")
    obj, grad = float("nan"), {}
    for line in path.read_text().splitlines():
        t = line.split()
        if not t or t[0].startswith("#"):
            continue
        if t[0] == "objective":
            obj = float(t[1])
        elif t[0] in ("T", "PV") and len(t) == 3:
            grad[(t[0], int(t[1]))] = float(t[2])
    return obj, grad


# ----------------------------------------------------------------- observations
def active_index(egrid: Path):
    from resopt.ml.pressure_prior import read_ecl
    rec = dict((k, a) for k, a in read_ecl(egrid) if k in ("GRIDHEAD", "ACTNUM"))
    nx, ny, nz = (int(v) for v in rec["GRIDHEAD"][1:4])
    act = np.asarray(rec["ACTNUM"]) > 0
    idx = np.full(act.size, -1)
    idx[act] = np.arange(int(act.sum()))
    return idx, (nx, ny, nz)


def well_block_cells(field_deck: Path, egrid: Path) -> list[int]:
    """Local (active) indices of every completed cell named by COMPDAT."""
    from resopt.generic_ar.eclio import read_compdat
    idx, (nx, ny, _) = active_index(egrid)
    cells = set()
    for c in read_compdat(Path(field_deck)):
        for k in range(c.k1, c.k2 + 1):
            g = (c.i - 1) + nx * (c.j - 1) + nx * ny * (k - 1)
            if 0 <= g < idx.size and idx[g] >= 0:
                cells.add(int(idx[g]))
    return sorted(cells)


def write_observations(truth_out: Path, cells: list[int], path: Path, sigma: float,
                       every: int = 1, seed: int = 0) -> int:
    """Well-block pressure of a reference run at its report times, with noise."""
    from resopt.ml.pressure_prior import restart_series
    s = restart_series(next(Path(truth_out).glob("*.UNRST")))
    rng = np.random.default_rng(seed)
    lines = ["# t_days cell value sigma (NVRS_ADJ_OBS)"]
    n = 0
    for k in range(1, len(s["t"]), every):
        for c in cells:
            v = float(s["p"][k][c]) + sigma * rng.standard_normal()
            lines.append(f"{s['t'][k]:.10g} {c} {v:.10g} {sigma:.6g}")
            n += 1
    Path(path).write_text("\n".join(lines) + "\n")
    return n


# ----------------------------------------------------------------- per-cell, well data
# NVRS_ADJ_CELLS=1 + NVRS_ADJ_WELLOBS=<file>: F = 1/2 sum ((y - d)/sigma)^2 over producer well
# data (WOPR WWPR WGPR WWCT WGOR) and dF/dlog T for every connection pair, dF/dlog WI and
# dF/dlog PV for every cell, from one forward + one backward run (adjoint.cu).
WELL_KIND = {"WOPR": 0, "WWPR": 1, "WGPR": 2, "WWCT": 3, "WGOR": 4}


def write_wellobs(path: Path, lay, d, sd, mask, cells: dict, scale=(1, 1, 1, 1, 1)) -> int:
    """The NVRS_ADJ_WELLOBS file for the data ``d`` (layout ``lay``, observation sd ``sd``,
    ``mask`` the data matched).  ``cells``: well -> local active completion cells.  ``scale``:
    simulator rate unit -> observation unit per kind (``calibrate_scale``).  Injector data
    (WBHP) are left out: the adjoint's objective covers producer data only."""
    wells = sorted({w for q, w in lay.rows if q in WELL_KIND})
    wid = {w: i for i, w in enumerate(wells)}
    lines = ["# NVRS_ADJ_WELLOBS (resopt.hm.nvrs_adjoint)"]
    lines += [f"W {wid[w]} {len(cells[w])} " + " ".join(str(c) for c in cells[w]) for w in wells]
    lines += [f"S {k} {s:.12g}" for k, s in enumerate(scale)]
    nt, n = len(lay.times), 0
    for r, (q, w) in enumerate(lay.rows):
        if q not in WELL_KIND:
            continue
        for k, t in enumerate(lay.times):
            i = r * nt + k
            if mask[i]:
                lines.append(f"O {t:.10g} {wid[w]} {WELL_KIND[q]} {d[i]:.10g} {sd[i]:.10g}")
                n += 1
    Path(path).write_text("\n".join(lines) + "\n")
    return n


def read_wellobs(out: Path) -> np.ndarray:
    """adjoint_wellobs.txt -> rows (t, well, kind, simulated, observed, sigma)."""
    return np.loadtxt(Path(out) / "adjoint_wellobs.txt", comments="#", ndmin=2)


def read_cell_gradient(out: Path, n_cells: int):
    """-> F, pairs (n_p, 2) int, dF/dlog T per pair, dF/dlog WI per cell, dF/dlog PV per cell."""
    F, _ = read_gradient(out)
    a = np.loadtxt(Path(out) / "adjoint_gradient_conn.txt", comments="#", ndmin=2)
    b = np.loadtxt(Path(out) / "adjoint_gradient_cells.txt", comments="#", ndmin=2)
    gwi, gpv = np.zeros(n_cells), np.zeros(n_cells)
    c = b[:, 0].astype(int)
    gwi[c], gpv[c] = b[:, 1], b[:, 2]
    return F, a[:, :2].astype(int), a[:, 2], gwi, gpv


def chain_to_lnk(k, pairs, gT, gWI, gPV, dlnpv_dlnk):
    """dF/dln k per active cell from the simulator's parameter gradients.  Two-point flux with
    half transmissibilities proportional to k (uniform geometry; kv/kh is a constant factor):
    T_ij = k_i k_j / (k_i + k_j) a  ->  dln T / dln k_i = k_j / (k_i + k_j).  Peaceman WI with
    k_x = k_y = k: dln WI / dln k = 1.  Pore volume through the porosity-permeability relation."""
    k = np.asarray(k, float)
    i, j = pairs[:, 0], pairs[:, 1]
    s = k[i] + k[j]
    g = np.zeros(k.size)
    np.add.at(g, i, gT * k[j] / s)
    np.add.at(g, j, gT * k[i] / s)
    return g + gWI + gPV * dlnpv_dlnk


def calibrate_scale(out: Path, lay, summary_data) -> tuple:
    """Simulator-unit -> observation-unit factor per kind: the adjoint's own y (run with unit
    factors) against the same run's summary at the same report times."""
    w = read_wellobs(out)
    wells = sorted({w_ for q, w_ in lay.rows if q in WELL_KIND})
    nt = len(lay.times)
    ratios = {k: [] for k in range(5)}
    for t, wi, kind, ysim, _o, _s in w:
        if not np.isfinite(ysim) or abs(ysim) < 1e-12:
            continue
        q = [q_ for q_, k_ in WELL_KIND.items() if k_ == int(kind)][0]
        r = lay.rows.index((q, wells[int(wi)]))
        kt = int(np.argmin(np.abs(lay.times - t)))
        v = summary_data[r * nt + kt]
        if abs(v) > 1e-9:
            ratios[int(kind)].append(v / ysim)
    s = [float(np.median(ratios[k])) if ratios[k] else 1.0 for k in range(5)]
    return tuple(s), {k: (float(np.min(v)), float(np.max(v))) for k, v in ratios.items() if v}


class CellAdjoint:
    """The data misfit of producer well data and its gradient in ln k of every cell, from one
    NVRS-CUDA forward + adjoint run of a member deck (study's case, history schedule up to
    ``tend``).  Imposes no learned dt: NVRS's own controller, Newton to ``newton_tol`` (the
    adjoint assumes converged steps; 1e-4 by default: 1e-6 chopped steps on a hard field)."""

    def __init__(self, study, lay, d, sd, mask, work: Path, tend: float, gpu=None, kv_kh: float = 0.1, log=print,
                 newton_tol: float = 1e-4, online_ml: bool = False):
        # online_ml: NVRS-CUDA's in-run ML time step and ML Newton prior (ONLINEDT / ONLINEPRIOR,
        # on in every other study run).  The prior changes only the Newton start and the learned
        # dt only which substeps are taken; the discrete adjoint differentiates the steps taken
        ml = "" if online_ml else "ONLINEDT 0\nONLINEPRIOR 0\n"
        self.base_extra = f"{ml}NEWTONTOL {newton_tol:g}\n"
        self.EXTRA = "ADJOINT 1\n" + self.base_extra
        from resopt.case import Ensemble, nvrs_env, _linux
        self.st, self.lay, self.work, self.tend, self.log = study, lay, Path(work), float(tend), log
        self.work.mkdir(parents=True, exist_ok=True)
        self.d, self.sd, self.mask = np.asarray(d, float), np.asarray(sd, float), np.asarray(mask, bool)
        self.prod_mask = self.mask & np.concatenate([np.full(len(lay.times), q in WELL_KIND) for q, _ in lay.rows])
        self.n_d = int(self.prod_mask.sum())
        nx, ny, _ = study.dims
        act = np.asarray(study.case.actnum, bool)
        self.act = act
        local = np.full(act.size, -1)
        local[act] = np.arange(int(act.sum()))
        from resopt.generic_ar.eclio import read_compdat
        self.cells = {}
        for c in read_compdat(study.case.field):
            for kk in range(c.k1, c.k2 + 1):
                g = (c.i - 1) + nx * (c.j - 1) + nx * ny * (kk - 1)
                if 0 <= g < act.size and local[g] >= 0:
                    self.cells.setdefault(c.well, []).append(int(local[g]))
        # NVRS's internal rates: oil and water stb/day, gas scf/day; the summary's WGPR is
        # Mscf/day (FIELD), so gas and GOR carry 1e-3.  Measured on SMALL3P with ``calibrate``:
        # every ratio within 1e-7 of these
        self.scale = (1.0, 1.0, 1.0e-3, 1.0, 1.0e-3)
        self.kv_kh, self.n, self._linux = kv_kh, 0, _linux
        self.gpu = gpu if gpu is not None else study.gpus[0]
        self._env = nvrs_env()
        self.Ens = Ensemble
        self.last = {}
        self._memo = {}

    def _run(self, x, tag, scale, adjoint=True, dtseq: Path | None = None, obsf: Path | None = None, poro=None):
        """``obsf``: an NVRS_ADJ_WELLOBS file written by the caller (any linear objective in the
        well data, ``resopt.hm.nvrs_torch``); default: the study's data and sd.  ``poro``: the
        porosity of every cell; default the prior's porosity-ln k fit of x."""
        st = self.st
        if obsf is None:
            obsf = self.work / f"{tag}.wellobs"
            write_wellobs(obsf, self.lay, self.d, self.sd, self.prod_mask, self.cells, scale)
        extra = self.EXTRA if adjoint else self.base_extra
        if dtseq is not None:  # replay a run's accepted substeps (finite-difference checks)
            extra += f"DTSEQFILE {self._linux(dtseq)}\nDTSEQFALLBACK 100\nDTKEEP 1\n"
        deck = st.case.member(self.work, tag, ps.to_k(x), st.poro_of(x) if poro is None else np.asarray(poro, float),
                              schedule=st.hist_schedule(),
                              tend=self.tend, extra=extra, kv_kh=self.kv_kh)
        env = self._env + (f"export NVRS_ADJ_CELLS=1 NVRS_ADJ_WELLOBS={self._linux(obsf)}; " if adjoint else "")
        rc = self.Ens([self.gpu], 1, env=env).run([deck])[0]
        out = deck.parent / "OUTPUT"
        if rc != 0:
            raise RuntimeError(f"NVRS adjoint run {tag} failed (rc {rc}); see {deck.parent / 'nvrs.log'}")
        return out

    def calibrate(self, x):
        """Run once with unit factors and set the unit factors from the run's own summary."""
        from resopt.hm import observations as obs
        out = self._run(x, "calib", (1.0,) * 5)
        layc = obs.Layout(self.lay.times[self.lay.times <= self.tend], self.lay.rows, self.lay.producers, self.lay.injectors)
        self.scale, rng = calibrate_scale(out, layc, obs.data(out, layc))
        self.log(f"  NVRS adjoint units (simulator -> observation, per kind OPR WPR GPR WCT GOR): "
                 + " ".join(f"{s:.6g}" for s in self.scale) + f"; spread {rng}")
        return self.scale

    def grad_lnk(self, out: Path, x):
        """(F, dF/d ln k on the full grid) from an adjoint run's output at the field x."""
        x = np.asarray(x, float)
        F, pairs, gT, gWI, gPV = read_cell_gradient(out, int(self.act.sum()))
        k = ps.to_k(x[self.act])
        phi = self.st.poro_of(x)[self.act]
        a, b = self.st.state["poro_fit"]
        raw = a + b * x[self.act]
        dpv = np.where((raw > 0.02) & (raw < 0.35), b / np.maximum(phi, 1e-6), 0.0)
        g = np.zeros(x.size)
        # transmissibility / WI part from d/d ln k to d/dm; the pore-volume part is already d/dm (phi = a + b m)
        g[self.act] = chain_to_lnk(k, pairs, gT, gWI, gPV, 0.0) * ps.dlnk_dm(x[self.act]) + gPV * dpv
        return float(F), g

    def grad_parts(self, out: Path, x):
        """(F, [dF/d ln k at fixed porosity, dF/d ln phi]) on the full grid, concatenated: ln k
        through the transmissibilities and well indices, porosity through the pore volume
        (PV proportional to phi, so dF/d ln phi = dF/d ln PV)."""
        x = np.asarray(x, float)
        F, pairs, gT, gWI, gPV = read_cell_gradient(out, int(self.act.sum()))
        gk, gp = np.zeros(x.size), np.zeros(x.size)
        gk[self.act] = chain_to_lnk(ps.to_k(x[self.act]), pairs, gT, gWI, gPV, 0.0) * ps.dlnk_dm(x[self.act])
        gp[self.act] = gPV
        return float(F), np.concatenate([gk, gp])

    GRAD_MAX = 1.0e4  # |dF/dlog parameter| above this (clean runs: < 20) is a broken adjoint

    def run_grad(self, x, tag, obsf: Path | None = None, dtseq: Path | None = None, poro=None):
        """One forward + adjoint run (Newton to the configured tolerance, 1e-4) -> (out, F,
        gradient, bad).  The gradient: dF/d ln k with porosity tied to ln k (poro None), or
        [dF/d ln k, dF/d ln phi] concatenated (porosity given: an independent field).

        A few cells can carry gradients far out of line with the rest (seen on SMALL3P: 34 well
        cells with |dF/d log WI| of 1e4-2e6 while the median cell is ~1e2; a rerun with Newton to
        1e-6 gave the same numbers to 5 digits, at 5x the cost).  Those cells are winsorised -- the
        gradient of every other voxel is kept -- and the run's own misfit F is returned, so a line
        search can back off from a bad trial point instead of losing the whole point.  ``bad``
        only when F itself is not finite."""
        grad = (lambda o: self.grad_lnk(o, x)) if poro is None else (lambda o: self.grad_parts(o, x))
        out = self._run(x, tag, self.scale, True, dtseq, obsf, poro)
        F, g = grad(out)
        if not np.isfinite(F):
            self.log(f"    {tag}: misfit not finite: point rejected")
            return out, F, np.zeros_like(g), True
        g = np.where(np.isfinite(g), g, 0.0)
        a = np.abs(g)
        if a.max() > self.GRAD_MAX:
            cap = max(self.GRAD_MAX, 10.0 * float(np.percentile(a[a > 0], 99.0)) if (a > 0).any() else self.GRAD_MAX)
            n_out = int((a > cap).sum())
            if n_out:
                g = np.clip(g, -cap, cap)
                self.log(f"    {tag}: {n_out} cell gradients out of line (max |g| {a.max():.3g}) winsorised to "
                         f"|g| <= {cap:.3g}; the other {g.size - n_out} kept")
        return out, F, g, False

    def misfit_grad(self, x):
        """x: ln k on the full grid (natural order) -> (F, dF/dx on the full grid)."""
        x = np.asarray(x, float)
        # the optimiser asks again for points it has seen (the start, each stage's result):
        # one NVRS run per distinct point
        key = hash(x.tobytes())
        if key in self._memo:
            return self._memo[key]
        self.n += 1
        t0 = __import__("time").time()
        out, F, g, bad = self.run_grad(x, f"A{self.n:04d}")
        if bad:
            raise RuntimeError(f"NVRS adjoint run A{self.n:04d}: broken gradient")
        self.last = {"out": out, "F": F}
        self.log(f"    NVRS adjoint eval {self.n}: F {F:.6g} |g| {np.linalg.norm(g):.4g} "
                 f"({__import__('time').time() - t0:.0f}s)")
        self._memo = dict(list(self._memo.items())[-7:])  # the 8 latest points
        self._memo[key] = (float(F), g)
        return float(F), g

    def misfit_summary(self, out: Path) -> float:
        """F from a run's summary (the same producer data, the same sigma)."""
        from resopt.hm import observations as obs
        y = obs.data(out, self.lay)
        r = (y - self.d)[self.prod_mask] / self.sd[self.prod_mask]
        return 0.5 * float(r @ r)

    def check(self, x, directions: dict, eps: float = 0.01) -> list[dict]:
        """g . v from one adjoint run against central differences of full NVRS runs along each
        direction v (ln k), the perturbed runs replaying the base run's substeps."""
        F, g = self.misfit_grad(x)
        base = self.last["out"]
        Fs = self.misfit_summary(base)
        self.log(f"  check: F adjoint {F:.8g}, F from the summary {Fs:.8g}")
        rows = []
        for name, v in directions.items():
            Fp = self.misfit_summary(self._run(x + eps * v, f"fd_{name}_p", self.scale, False, base / "dt_sequence.txt"))
            Fm = self.misfit_summary(self._run(x - eps * v, f"fd_{name}_m", self.scale, False, base / "dt_sequence.txt"))
            fd, ad = (Fp - Fm) / (2 * eps), float(g @ v)
            rows.append({"direction": name, "fd": fd, "adjoint": ad, "rel": abs(ad - fd) / max(abs(fd), 1e-30),
                         "F+": Fp, "F-": Fm})
            self.log(f"  check {name}: FD {fd:.6g}  adjoint {ad:.6g}  relative difference {rows[-1]['rel']:.3%}")
        return rows


# ----------------------------------------------------------------- inversion
def history_match(case: NvrsCase, obs: Path, nlayers: int, x_prior=None, s_prior: float = 1.0,
                  iters: int = 15, log=print) -> dict:
    """L-BFGS-B on the regularised misfit, gradient from the NVRS adjoint."""
    from scipy.optimize import minimize

    keys = [("T", l) for l in range(nlayers)] + [("PV", l) for l in range(nlayers)]
    x0 = np.zeros(len(keys)) if x_prior is None else np.asarray(x_prior, float)
    xp = x0.copy()
    hist = []

    def fg(x):
        mult = {k: float(np.exp(v)) for k, v in zip(keys, x)}
        out = case.run(f"hm{len(hist):03d}", mult=mult, obs=obs, adjoint=True)
        F, g = read_gradient(out)
        gx = np.array([g.get(k, 0.0) for k in keys])  # dF/dlog m
        reg = 0.5 * np.sum(((x - xp) / s_prior) ** 2)
        J = F + reg
        gJ = gx + (x - xp) / s_prior ** 2
        hist.append({"J": J, "F": F, "reg": reg, "x": x.tolist()})
        log(f"  [nvrs-hm] eval {len(hist):3d}: misfit {F:.6g}  regularised {J:.6g}  |grad| {np.linalg.norm(gJ):.3g}")
        return J, gJ

    res = minimize(fg, x0, jac=True, method="L-BFGS-B", bounds=[(-2.3, 2.3)] * len(keys),
                   options={"maxiter": iters})
    return {"x": res.x.tolist(), "keys": [f"{k}{l}" for k, l in keys], "J": float(res.fun),
            "history": hist, "message": str(res.message)}


def check_gradient(case: NvrsCase, obs: Path, params: list[tuple[str, int]], eps: float = 0.01,
                   log=print) -> list[dict]:
    """Adjoint vs tangent linear vs central finite differences of full runs."""
    out = case.run("chk_base", obs=obs, adjoint=True,
                   tl=",".join(f"{k}:{l}" for k, l in params))
    _, g_tl = read_gradient(out, "tangent")
    out_a = case.run("chk_adj", obs=obs, adjoint=True)
    _, g_ad = read_gradient(out_a, "adjoint")
    rows = []
    for k, l in params:
        Fp, _ = read_gradient(case.run(f"chk_{k}{l}_p", mult={(k, l): 1 + eps}, obs=obs,
                                       steps_only_objective=True))
        Fm, _ = read_gradient(case.run(f"chk_{k}{l}_m", mult={(k, l): 1 - eps}, obs=obs,
                                       steps_only_objective=True))
        fd = (Fp - Fm) / (np.log(1 + eps) - np.log(1 - eps))
        rows.append({"param": f"{k}{l}", "fd": fd, "tangent": g_tl.get((k, l)),
                     "adjoint": g_ad.get((k, l))})
        log(f"  [check] {k}{l}: FD {fd:.6g}  tangent {g_tl.get((k, l))}  adjoint {g_ad.get((k, l))}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["twin", "check"])
    ap.add_argument("--deck", required=True)
    ap.add_argument("--nvrs-dir", required=True)
    ap.add_argument("--field-deck", default="", help="corner-point deck with COMPDAT (default: FIELDDECK of --deck)")
    ap.add_argument("--dtseq", default="")
    ap.add_argument("--layers", type=int, default=22)
    ap.add_argument("--sigma", type=float, default=5.0, help="observation noise [psi]")
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--truth-sd", type=float, default=0.3, help="sd of the true log multipliers")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--out", default="runs/nvrs_hm")
    a = ap.parse_args(argv)

    work = Path(a.out).resolve()
    case = NvrsCase(Path(a.deck).resolve(), Path(a.nvrs_dir).resolve(), work,
                    Path(a.dtseq).resolve() if a.dtseq else None, a.gpu)
    keys = [("T", l) for l in range(a.layers)] + [("PV", l) for l in range(a.layers)]
    rng = np.random.default_rng(7)
    x_true = rng.normal(0, a.truth_sd, len(keys))
    truth = case.run("truth", mult={k: float(np.exp(v)) for k, v in zip(keys, x_true)}, adjoint=False)
    fd = a.field_deck
    if not fd:
        m = re.search(r"^FIELDDECK\s+(\S+)", Path(a.deck).read_text(errors="replace"), re.M)
        fd = str((Path(a.nvrs_dir) / m.group(1)).resolve()) if m else a.deck
    cells = well_block_cells(Path(fd), next(Path(truth).glob("*.EGRID")))
    obs = work / "observations.txt"
    nobs = write_observations(truth, cells, obs, a.sigma)
    print(f"  {len(cells)} well-block cells, {nobs} observations, sigma {a.sigma} psi")
    if a.mode == "check":
        rows = check_gradient(case, obs, [("T", 14), ("PV", 14), ("T", 6)])
        (work / "gradient_check.json").write_text(json.dumps(rows, indent=1))
        return 0
    res = history_match(case, obs, a.layers, s_prior=max(a.truth_sd, 1e-3), iters=a.iters)
    res["x_true"] = x_true.tolist()
    err0 = float(np.sqrt(np.mean(x_true ** 2)))
    err1 = float(np.sqrt(np.mean((np.asarray(res["x"]) - x_true) ** 2)))
    res["rmse_log_mult_prior"], res["rmse_log_mult_posterior"] = err0, err1
    (work / "nvrs_hm.json").write_text(json.dumps(res, indent=1))
    print(f"  log-multiplier RMSE: prior {err0:.3f} -> matched {err1:.3f}; {res['message']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
