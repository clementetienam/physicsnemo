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

"""NVRS-CUDA as a PyTorch operation: y = nvrs(ln k), differentiable.

    y = NvrsWellData.apply(x, sim)       # x: ln k on the full grid, y: producer well data

forward   one NVRS-CUDA run (ADJOINT 1) of the member deck; y = the simulated WOPR WWPR WGPR WWCT
          WGOR at the observation times (observation units), in the order of ``sim.d`` / ``sim.sd``.
backward  autograd hands in w = dL/dy.  NVRS's discrete adjoint (adjoint.cu) returns the gradient of
          F = 1/2 sum ((y - d)/sigma)^2 for any (d, sigma) it is given, and dF/dy = (y - d)/sigma^2;
          with sigma = 1 and d = y - w that is w, so the adjoint run returns w^T dy/dln k = dL/dln k
          for any loss L.  When w is a multiple c of the forward run's own residual (L the data
          misfit plus terms not in y) the forward run's gradient times c is the answer: no second run.

PyTorch does not differentiate through the CUDA code: the simulator's own adjoint is the backward
pass, and autograd chains it with everything else in the graph (the misfit, TV, priors), so the
optimisers in ``torch.optim`` run on NVRS directly.

    python -m resopt.hm.nvrs_torch check   [--config config/small3p.yaml]
    python -m resopt.hm.nvrs_torch lbfgs   [--iters 30 --lam-factor 0.01]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from resopt import permspace as ps  # m <-> k: ln k or k / maxK
import torch

from resopt.hm.nvrs_adjoint import CellAdjoint, read_wellobs


class NvrsSim:
    """Forward runs and vector-Jacobian products of NVRS-CUDA on one ``CellAdjoint`` setup."""

    def __init__(self, ca: CellAdjoint, log=print):
        self.ca, self.log = ca, log
        self._fw = {}  # x -> forward record (the 8 latest)
        self.d = self.sd = None
        self.last_bad = False  # the last forward / adjoint gave a broken gradient
        self.n_fwd = self.n_vjp = self.n_reuse = 0

    @staticmethod
    def _key(x, poro=None):
        b = np.ascontiguousarray(x, float).tobytes()
        return hash(b if poro is None else b + np.ascontiguousarray(poro, float).tobytes())

    def forward(self, x, dtseq: Path | None = None, keep: bool = True, poro=None) -> np.ndarray:
        """poro None: porosity tied to ln k (the prior's fit), gradient dF/d ln k; poro given:
        an independent field, gradient [dF/d ln k, dF/d ln phi] concatenated."""
        x = np.asarray(x, float)
        k = self._key(x, poro)
        if keep and k in self._fw:
            self.last_bad = self._fw[k]["bad"]
            return self._fw[k]["y"].copy()
        ca = self.ca
        ca.n += 1
        self.n_fwd += 1
        t0 = time.time()
        out, F, g, bad = ca.run_grad(x, f"T{ca.n:04d}", None, dtseq, poro)
        w = read_wellobs(out)
        y, d, sd = w[:, 3].copy(), w[:, 4].copy(), w[:, 5].copy()
        if self.d is None:
            self.d, self.sd, self.rows = d, sd, w[:, :3].copy()
        self.last_bad = bad
        rec = {"out": out, "y": y, "F": F, "g": g, "bad": bad}
        if keep:
            self._fw = dict(list(self._fw.items())[-7:])
            self._fw[k] = rec
        self.log(f"    NVRS forward {ca.n}: misfit {F:.6g} ({time.time() - t0:.0f}s)")
        return y

    def record(self, x, poro=None):
        k = self._key(x, poro)
        if k not in self._fw:
            self.forward(x, poro=poro)
        return self._fw[k]

    def vjp(self, x, w, poro=None) -> np.ndarray:
        """w^T dy/d ln k on the full grid ([.., w^T dy/d ln phi] with an independent poro)."""
        x = np.asarray(x, float)
        w = np.nan_to_num(np.asarray(w, float))
        e = self.record(x, poro)
        y = e["y"]
        r = np.where(np.isfinite(y), (y - self.d) / self.sd ** 2, 0.0)
        rr = float(r @ r)
        c = float(w @ r) / rr if rr > 0 else 0.0
        if np.linalg.norm(w - c * r) <= 1e-9 * max(np.linalg.norm(w), 1e-300):
            self.n_reuse += 1
            return c * e["g"]  # w is the misfit's own residual: the forward run's gradient
        ca = self.ca
        ca.n += 1
        self.n_vjp += 1
        t0 = time.time()
        tag = f"V{ca.n:04d}"
        base = Path(e["out"]).parents[1] / f"{Path(e['out']).parent.name}.wellobs"
        head = [ln for ln in base.read_text().splitlines() if ln[:1] in ("W", "S", "#")] if base.exists() else []
        if not head:  # the default wellobs of the forward run's tag
            raise FileNotFoundError(f"no wellobs header next to {e['out']}")
        obsf = ca.work / f"{tag}.wellobs"
        yv = np.where(np.isfinite(y), y, 0.0)
        lines = head + [f"O {t:.10g} {int(wi)} {int(kd)} {yv[i] - w[i]:.17g} 1"
                        for i, (t, wi, kd) in enumerate(self.rows)]
        tmp = obsf.with_suffix(".tmp")
        tmp.write_text("\n".join(lines) + "\n")
        os.replace(tmp, obsf)
        _, _, g, bad = ca.run_grad(x, tag, obsf, None, poro)
        self.last_bad = self.last_bad or bad
        self.log(f"    NVRS adjoint (vector-Jacobian product) {ca.n} ({time.time() - t0:.0f}s)")
        return g


class NvrsWellData(torch.autograd.Function):
    """y = NVRS-CUDA(x): producer well data from ln k on the full grid."""

    @staticmethod
    def forward(ctx, x, sim: NvrsSim):
        xn = x.detach().double().cpu().numpy()
        ctx.sim, ctx.xn = sim, xn
        return torch.as_tensor(sim.forward(xn), dtype=x.dtype, device=x.device)

    @staticmethod
    def backward(ctx, gy):
        g = ctx.sim.vjp(ctx.xn, gy.detach().double().cpu().numpy())
        return torch.as_tensor(g, dtype=gy.dtype, device=gy.device), None


class NvrsWellDataKP(torch.autograd.Function):
    """y = NVRS-CUDA(ln k, phi): ln k and porosity as independent fields."""

    @staticmethod
    def forward(ctx, x, phi, sim: NvrsSim):
        xn, pn = x.detach().double().cpu().numpy(), phi.detach().double().cpu().numpy()
        ctx.sim, ctx.xn, ctx.pn = sim, xn, pn
        return torch.as_tensor(sim.forward(xn, poro=pn), dtype=x.dtype, device=x.device)

    @staticmethod
    def backward(ctx, gy):
        g = ctx.sim.vjp(ctx.xn, gy.detach().double().cpu().numpy(), ctx.pn)
        n = ctx.xn.size
        gk = torch.as_tensor(g[:n], dtype=gy.dtype, device=gy.device)
        gphi = torch.as_tensor(g[n:] / np.maximum(ctx.pn, 1e-6), dtype=gy.dtype, device=gy.device)  # d/d phi
        return gk, gphi, None


class SurrogateSim:
    """The autoregressive surrogate in NvrsSim's place: ``data(x, phi)`` is differentiable, so
    autograd through the surrogate's rollout is the backward pass (no adjoint runs).  ``d`` /
    ``sd`` the assimilated data and noise sd in the surrogate's layout ``lay``."""
    name = "the surrogate"

    def __init__(self, sur, lay, d, sd, log=print):
        self.sur, self.lay, self.log = sur, lay, log
        self.d, self.sd = np.asarray(d, float), np.asarray(sd, float)
        self.last_bad = False
        self.n_fwd = self.n_vjp = self.n_reuse = 0

    def data(self, x, phi=None):
        self.n_fwd += 1
        y = self.sur.hm_data_torch(x, phi, self.lay).to("cpu", torch.float64)
        self.last_bad = not bool(torch.isfinite(y).all())
        return torch.nan_to_num(y, nan=0.0, posinf=1e6, neginf=-1e6)


def nvrs(x, sim: NvrsSim, phi=None):
    """Producer well data from NVRS-CUDA; ``phi`` given: porosity is an independent input.  A
    differentiable forward (``SurrogateSim``) is called directly: autograd is its adjoint."""
    if hasattr(sim, "data"):
        return sim.data(x, phi)
    return NvrsWellData.apply(x, sim) if phi is None else NvrsWellDataKP.apply(x, phi, sim)


def total_variation(x, dims, eps=0.05, wz=1.0):
    """Smoothed isotropic TV (as resopt.hm.gradient.total_variation), in torch."""
    nx, ny, nz = dims
    X = x.reshape(nz, ny, nx)
    gx = torch.zeros_like(X)
    gy = torch.zeros_like(X)
    gz = torch.zeros_like(X)
    gx[:, :, :-1] = X[:, :, 1:] - X[:, :, :-1]
    gy[:, :-1, :] = X[:, 1:, :] - X[:, :-1, :]
    gz[:-1, :, :] = wz * (X[1:, :, :] - X[:-1, :, :])
    return torch.sqrt(gx ** 2 + gy ** 2 + gz ** 2 + eps ** 2).sum()


def gaussian_smoother(dims, sigma):
    """S v: separable Gaussian smoothing of a natural-order field (zero padding, so S = S^T),
    in torch: the prior-covariance-like preconditioner of a gradient update."""
    nx, ny, nz = dims
    ks = []
    for s, n in zip(sigma, (nz, ny, nx)):
        if s <= 0:
            ks.append(None)
            continue
        r = int(min(np.ceil(3 * s), n - 1))
        t = torch.arange(-r, r + 1, dtype=torch.float64)
        k = torch.exp(-0.5 * (t / s) ** 2)
        ks.append(k / k.sum())

    def S(v):
        X = v.reshape(1, 1, nz, ny, nx)
        for ax, k in enumerate(ks):
            if k is None:
                continue
            shape = [1, 1, 1, 1, 1]
            shape[2 + ax] = len(k)
            pad = [0, 0, 0, 0, 0, 0]
            pad[2 * (2 - ax)] = pad[2 * (2 - ax) + 1] = len(k) // 2
            X = torch.nn.functional.conv3d(torch.nn.functional.pad(X, pad), k.to(X.dtype).reshape(shape))
        return X.reshape(-1)
    return S


def torch_hm(st, ca, sim, x0, param="none", lam_factor=0.01, iters=30, max_eval=None, smooth=(1.0, 4.0, 4.0),
             levelset=None, tk=None, log=print, poro=True, tp=None, first_step=(None, 0.05), honour=None, p0=None):
    """min 1/2 |(nvrs(x) - d)/sd|^2 [+ lambda TV(x)] with torch.optim.LBFGS (strong Wolfe), the
    gradient through NVRS-CUDA's adjoint (``NvrsWellData``).

    param none       x = clip(x0 + S z): ln k in every cell, S a Gaussian smoothing (the update is
                     spread over a correlation length), TV-regularised.
    param level_set  x = m_lo + (m_hi - m_lo) H_eps(-(phi0 + S z)): the signed distance phi to the
                     sand boundary of x0 is what moves (Villegas-style level-set update: the facies
                     boundaries move, the facies values stay those of the prior library); no TV.
    poro True: porosity is a second field, phi = clip(phi_fit(x) exp(S z_phi), 0.02, 0.35) -- the
    prior's porosity-ln k fit of the current x (it follows the facies) times an independent
    smooth log correction -- its gradient from the pore-volume part of NVRS's adjoint; False:
    phi = phi_fit(x) only.  ``honour`` (resopt.hm.honour.Honour): the well voxels, all layers, keep
    their well-log perm and poro -- in the start (and so in its level set) and in every evaluated
    field (their gradient is zero).  Returns (ln k, phi, history).
    first_step = (largest change of the level set [cells] or ln k, of ln phi) on L-BFGS's first
    step: torch's first step is g / |g|_1, which over 2 x 25,000 variables moved the signed
    distance by a fraction of a cell (the boundaries never moved).  Each block is multiplied by a
    constant c chosen from the gradient at the start so that step moves it by first_step at most
    (None: 1 cell for level_set, 0.5 for ln k); later steps are L-BFGS's own.
    z starts at 0.  Cells whose adjoint gradient is far out of line are winsorised
    (CellAdjoint.run_grad) and a bad trial point keeps its own (large) misfit, so the strong Wolfe
    line search backs off to a shorter step; only a non-finite misfit gets loss +1e9."""
    act = torch.as_tensor(ca.act)
    if honour is not None:
        x0 = honour.apply(np.asarray(x0, float)[None], honour.k)[0]
        log(f"  well data honoured: ln k and poro of {len(honour.idx)} well voxels (all layers) kept at the well logs")
    x0t = torch.as_tensor(np.asarray(x0, float))
    S = gaussian_smoother(st.dims, smooth) if smooth else (lambda v: v)
    a = st.c["history_matching"].get("adjoint") or {}
    eps_tv, wz = float(a.get("tv_eps", 0.05)), float(a.get("tv_wz", 1.0))
    if param == "level_set":
        P = levelset
        phi0 = torch.as_tensor(P.encode(np.asarray(x0)[None])[0], dtype=torch.float64)

        def field(z):
            phi = (phi0 + ck[0] * S(z)).to(P.dt).to(P.dev)
            return P._dec(phi[None])[0].to("cpu", torch.float64).clamp(st.lo, st.hi)
    else:
        def field(z):
            return (x0t + ck[0] * S(z)).clamp(st.lo, st.hi)

    n = x0t.numel()
    pa, pb = (float(v) for v in st.state["poro_fit"])

    p0t = None if p0 is None else torch.as_tensor(np.asarray(p0, float))  # the start's own porosity

    def porosity(x, zp):
        base = (pa + pb * x).clamp(0.02, 0.35) if p0t is None else p0t
        return base if zp is None else (base * torch.exp(ck[1] * S(zp))).clamp(0.02, 0.35)

    def terms(zz):
        z, zp = (zz[:n], zz[n:]) if poro else (zz, None)
        x = torch.where(act, field(z), x0t)
        ph = porosity(x, zp)
        if honour is not None:
            x, ph = (v[0] for v in honour(x[None], ph[None]))
        y = nvrs(x, sim, ph) if poro else nvrs(x, sim)
        d, sd = torch.as_tensor(sim.d), torch.as_tensor(sim.sd)
        J = 0.5 * (((y - d) / sd) ** 2).sum()
        R = total_variation(x, st.dims, eps_tv, wz) if param != "level_set" else torch.zeros((), dtype=torch.float64)
        return x, ph, J, R

    ck = [1.0, 1.0]
    z = torch.zeros(2 * n if poro else n, dtype=torch.float64, requires_grad=True)
    _, _, J0, R0 = terms(z)
    lam = lam_factor * float(J0) / float(R0) if float(R0) > 0 else 0.0
    (J0 + lam * R0).backward()  # the start's gradient (its NVRS run is reused by the first evaluation)
    g = z.grad.detach().clone()
    z.grad = None
    Tk = float(first_step[0] if first_step[0] is not None else (1.0 if param == "level_set" else 0.5))
    blocks = [(g[:n], Tk)] + ([(g[n:], float(first_step[1]))] if poro else [])
    # block b: gradient c_b S g_b, first step dz = -g'/|g'|_1, change c_b S dz_b; with A_b = |S g_b|_1 and
    # M_b = max|S S g_b| the change is c_b^2 M_b / sum_j c_j A_j: equal to T_b for every block when
    # c_b / c_0 = sqrt(T_b M_0 / (T_0 M_b)) and c_0 = T_0 sum_j r_j A_j / M_0
    A = [float(gb.abs().sum()) for gb, _ in blocks]
    M = [float(S(gb).abs().max()) for gb, _ in blocks]
    if all(m > 0 for m in M):
        r = [np.sqrt(T * M[0] / (blocks[0][1] * m)) for (_, T), m in zip(blocks, M)]
        c0 = blocks[0][1] * sum(rj * aj for rj, aj in zip(r, A)) / M[0]
        for b in range(len(blocks)):
            ck[b] = c0 * r[b]
    log(f"  first-step scaling: c = {', '.join(f'{c:.4g}' for c in ck[:len(blocks)])} (largest first change "
        f"{Tk:g} {'cells' if param == 'level_set' else 'in ln k'}" + (f", {float(first_step[1]):g} in ln phi)" if poro else ")"))
    log(f"  torch LBFGS (strong Wolfe) on {getattr(sim, 'name', 'NVRS-CUDA')}, {param}: J(x0) {float(J0):.6g}, lambda {lam:.4g}, "
        f"smoothing {smooth}, porosity {'independent' if poro else 'tied to ln k'}, target J <= {ca.n_d / 2:g}")
    opt = torch.optim.LBFGS([z], lr=1.0, max_iter=int(iters), max_eval=int(max_eval or 1.5 * iters),
                            history_size=20, tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn="strong_wolfe")
    hist, best = [], {"J": np.inf, "x": None, "phi": None}
    t0 = time.time()

    def closure():
        opt.zero_grad()
        x, ph, J, R = terms(z)
        L = J + lam * R
        L.backward()
        bad = sim.last_bad
        e = {"eval": len(hist) + 1, "J": float(J), "R": float(R), "grad": float(z.grad.norm()), "bad": bad,
             "s": round(time.time() - t0)}
        xn, pn = x.detach().numpy(), ph.detach().numpy()
        if tp is not None:
            e["poro_rmse"] = float(np.sqrt(np.mean((pn[ca.act] - tp[ca.act]) ** 2)))
        if tk is not None:
            e["rmse"] = float(np.sqrt(np.mean((xn[ca.act] - tk[ca.act]) ** 2)))
            e["corr"] = float(np.corrcoef(xn[ca.act], tk[ca.act])[0, 1])
        hist.append(e)
        if not bad and e["J"] < best["J"]:
            best.update(J=e["J"], x=xn.copy(), phi=pn.copy())
        log(f"    torch eval {e['eval']}: J {e['J']:.6g}  TV {e['R']:.6g}  |g| {e['grad']:.4g}"
            + (f"  ln k RMSE {e['rmse']:.3f} corr {e['corr']:.3f}" if "rmse" in e else "")
            + (f"  poro RMSE {e['poro_rmse']:.4f}" if "poro_rmse" in e else "") + ("  BROKEN" if bad else ""))
        if bad:
            z.grad.zero_()
            return L.detach() + 1e9
        return L

    opt.step(closure)
    log(f"  torch LBFGS done: J {hist[0]['J']:.6g} -> best {best['J']:.6g} in {len(hist)} evaluations "
        f"({sim.n_fwd} forward runs, {sim.n_vjp} extra adjoint runs)")
    return best["x"], best["phi"], hist


# ----------------------------------------------------------------- command line
def _setup(cfg_path, sub):
    from resopt.hm import observations as obs
    from resopt.study import Study, load_cfg
    st = Study(load_cfg(cfg_path))
    h = st.c["history_matching"]
    a = dict(h.get("adjoint") or {})
    lay = st.layout()
    d = np.array(st.state["d_obs"])
    Cd = obs.noise_variance(d, lay, {k: tuple(v) for k, v in (h.get("noise") or {}).items()}, h.get("data_scaling"))
    A = np.tile(lay.times, len(lay.rows)) <= st.t_assim
    ca = CellAdjoint(st, lay, d, np.sqrt(Cd), A, st.out / "hm_nvrs_TORCH_none" / sub, st.t_assim,
                     log=st.log, newton_tol=float(a.get("nvrs_newton_tol", 1e-4)),
                         online_ml=str(a.get("nvrs_online_ml", "Yes")).lower() in ("yes", "true", "1"))
    M0 = np.load(st.out / "prior.npz")["logk"].astype(float)
    truth = st.case.field.parent / "truth_perm.npy"
    tk = ps.to_m(np.load(truth)) if truth.exists() else None
    return st, ca, NvrsSim(ca, st.log), M0.mean(0), tk, a


def check(cfg_path, eps=0.01, seed=0):
    """Autograd's gradient through NVRS against central differences of full runs (the perturbed
    runs replay the base run's substeps), for the misfit and for a random linear functional."""
    st, ca, sim, x0, _, _ = _setup(cfg_path, "check")
    act = ca.act
    rng = np.random.default_rng(seed)
    from scipy.ndimage import gaussian_filter
    nx, ny, nz = st.dims
    v = gaussian_filter(rng.standard_normal((nz, ny, nx)), (1, 3, 3)).ravel()
    v = np.where(act, v / np.abs(v[act]).max(), 0.0)
    x = torch.tensor(x0, dtype=torch.float64, requires_grad=True)
    y = nvrs(x, sim)
    d, sd = torch.as_tensor(sim.d), torch.as_tensor(sim.sd)
    w = torch.as_tensor(rng.standard_normal(len(sim.d)) * sim.sd)
    L1 = 0.5 * (((y - d) / sd) ** 2).sum()
    g1, = torch.autograd.grad(L1, x, retain_graph=True)
    L2 = (w * y).sum()
    g2, = torch.autograd.grad(L2, x)
    base = sim.record(x0)["out"] / "dt_sequence.txt"
    yp = sim.forward(x0 + eps * v, base, keep=False)
    ym = sim.forward(x0 - eps * v, base, keep=False)
    dn, sdn, wn = sim.d, sim.sd, w.numpy()
    f1 = lambda y_: 0.5 * np.sum(((y_ - dn) / sdn) ** 2)
    rows = [("misfit 1/2|(y-d)/sd|^2 (forward run's own adjoint)", (f1(yp) - f1(ym)) / (2 * eps), float(g1.numpy() @ v)),
            ("random linear functional w.y (second adjoint run)", float(wn @ (yp - ym)) / (2 * eps), float(g2.numpy() @ v))]
    res = []
    L1 = L1.detach()
    st.log(f"  torch check: misfit from torch {float(L1):.8g}, from the adjoint run {sim.record(x0)['F']:.8g}")
    for name, fd, ad in rows:
        rel = abs(ad - fd) / max(abs(fd), 1e-30)
        st.log(f"  torch check {name}: FD {fd:.6g}  autograd {ad:.6g}  relative difference {rel:.3%}")
        res.append({"loss": name, "fd": fd, "autograd": ad, "rel": rel})
    p = ca.work / "torch_gradient_check.json"
    p.write_text(json.dumps({"misfit_torch": float(L1), "misfit_adjoint": sim.record(x0)["F"], "rows": res}, indent=1))
    st.log(f"  torch check: {sim.n_fwd} forward runs, {sim.n_vjp} extra adjoint runs, {sim.n_reuse} reused; {p}")
    return res


def lbfgs(cfg_path, iters=30, lam_factor=0.01, max_eval=None):
    """min 1/2|(nvrs(x) - d)/sd|^2 + lambda TV(x) over ln k in every cell with torch.optim.LBFGS
    (strong Wolfe line search), from the prior mean (the same start as ADJOINT).  lambda =
    lam_factor x J(x0)/TV(x0).  Bounds by clamping inside the graph."""
    st, ca, sim, x0, tk, a = _setup(cfg_path, "lbfgs")
    eps_tv, wz = float(a.get("tv_eps", 0.05)), float(a.get("tv_wz", 1.0))
    z = torch.tensor(x0, dtype=torch.float64, requires_grad=True)
    act = torch.as_tensor(ca.act)
    hist = []
    st_ = {"lam": None, "t0": time.time()}

    def terms(zz):
        x = torch.where(act, zz.clamp(st.lo, st.hi), torch.as_tensor(x0))
        y = nvrs(x, sim)
        d, sd = torch.as_tensor(sim.d), torch.as_tensor(sim.sd)
        J = 0.5 * (((y - d) / sd) ** 2).sum()
        R = total_variation(x, st.dims, eps_tv, wz)
        return x, J, R

    with torch.no_grad():
        _, J0, R0 = terms(z)
    lam = lam_factor * float(J0) / float(R0)
    target = ca.n_d / 2.0
    st.log(f"  torch LBFGS (strong Wolfe) on NVRS-CUDA: J(x0) {float(J0):.6g}, TV(x0) {float(R0):.6g}, "
           f"lambda {lam:.4g} ({lam_factor:g} x J/TV), target J <= {target:g}")
    opt = torch.optim.LBFGS([z], lr=1.0, max_iter=int(iters), max_eval=int(max_eval or 1.5 * iters),
                            history_size=20, tolerance_grad=1e-9, tolerance_change=1e-12,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        x, J, R = terms(z)
        L = J + lam * R
        L.backward()
        e = {"eval": len(hist) + 1, "J": float(J), "R": float(R), "L": float(L),
             "grad": float(z.grad.norm()), "s": round(time.time() - st_["t0"])}
        if tk is not None:
            xn = x.detach().numpy()
            e["rmse"] = float(np.sqrt(np.mean((xn[ca.act] - tk[ca.act]) ** 2)))
            e["corr"] = float(np.corrcoef(xn[ca.act], tk[ca.act])[0, 1])
        hist.append(e)
        st.log(f"    torch eval {e['eval']}: J {e['J']:.6g}  TV {e['R']:.6g}  loss {e['L']:.6g}  |g| {e['grad']:.4g}"
               + (f"  ln k RMSE {e['rmse']:.3f} corr {e['corr']:.3f}" if "rmse" in e else ""))
        return L

    opt.step(closure)
    with torch.no_grad():
        x = torch.where(act, z.clamp(st.lo, st.hi), torch.as_tensor(x0)).numpy()
    best = min(hist, key=lambda e: e["J"])
    p = ca.work / "torch_lbfgs.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"lambda": lam, "target": target, "history": hist,
                               "n_forward": sim.n_fwd, "n_extra_adjoint": sim.n_vjp, "n_reused": sim.n_reuse}, indent=1))
    os.replace(tmp, p)
    np.save(ca.work / "torch_lbfgs_x.npy", x)
    st.log(f"  torch LBFGS done: J {hist[0]['J']:.6g} -> {hist[-1]['J']:.6g} (best {best['J']:.6g}); "
           f"{sim.n_fwd} NVRS runs, {sim.n_vjp} extra adjoint runs; {p}")
    return hist


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["check", "lbfgs"])
    ap.add_argument("--config", default="config/small3p.yaml")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--lam-factor", type=float, default=0.01)
    ap.add_argument("--eps", type=float, default=0.01)
    a = ap.parse_args(argv)
    if a.mode == "check":
        check(a.config, a.eps)
    else:
        lbfgs(a.config, a.iters, a.lam_factor)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
