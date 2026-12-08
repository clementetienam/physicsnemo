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

"""Deterministic adjoint history matching on the grid (one estimate of ln k in every cell).

    min_x  J(x) + lambda R(x),   lo <= x <= hi

J(x) = 0.5 ||(g(x) - d) / sd||^2 with its gradient from the forward model's adjoint (for the
surrogate: reverse-mode differentiation of the whole rollout).  No latent space, no perturbed
data, no ensemble.

R is a total-variation regulariser (Rudin, Osher & Fatemi 1992; Vogel 2002), smoothed:
    R(x) = sum_cells sqrt(|D_x x|^2 + |D_y x|^2 + w_z^2 |D_z x|^2 + eps^2)
TV penalises the number and length of edges, not their height, so a channel's sharp facies
contrast survives where a Tikhonov (smoothness / Gaussian prior) term would blur it.

The weight lambda follows Morozov's discrepancy principle: start at lambda_0 = J(x0) / R(x0)
(both terms equal at the start) and divide by ``lambda_factor`` stage by stage, each stage an
L-BFGS-B solve warm-started from the last, until the data misfit reaches the noise level,
J <= tau n_d / 2 (a chi-square with n_d degrees of freedom has mean n_d), or ``max_stages``.
Fitting below the noise level would only fit noise: a stage that lands below (1 - band) of the
target is redone by bisecting log(lambda) between it and the previous stage until J is within
+-band of the target.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def total_variation(x: np.ndarray, dims, eps: float = 0.05, wz: float = 1.0):
    """Smoothed isotropic TV of a natural-order field (i fastest) and its gradient."""
    nx, ny, nz = dims
    X = np.asarray(x, float).reshape(nz, ny, nx)
    gx, gy, gz = np.zeros_like(X), np.zeros_like(X), np.zeros_like(X)
    gx[:, :, :-1] = X[:, :, 1:] - X[:, :, :-1]
    gy[:, :-1, :] = X[:, 1:, :] - X[:, :-1, :]
    gz[:-1, :, :] = wz * (X[1:, :, :] - X[:-1, :, :])
    mag = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2 + eps ** 2)
    px, py, pz = gx / mag, gy / mag, gz / mag
    g = np.zeros_like(X)  # D^T p for each forward difference D
    g[:, :, 1:] += px[:, :, :-1]
    g[:, :, :-1] -= px[:, :, :-1]
    g[:, 1:, :] += py[:, :-1, :]
    g[:, :-1, :] -= py[:, :-1, :]
    g[1:, :, :] += wz * pz[:-1, :, :]
    g[:-1, :, :] -= wz * pz[:-1, :, :]
    return float(mag.sum()), g.ravel()


@dataclass
class AdjointResult:
    x: np.ndarray
    misfit: float
    history: list = field(default_factory=list)      # data misfit J after every L-BFGS-B iteration
    stages: list = field(default_factory=list)       # (lambda, J, R, iterations) per stage
    n_grad: int = 0


def deterministic_adjoint(misfit_grad, x0, lo, hi, dims, n_d, reg="tv", tv_eps=0.05, wz=1.0,
                          lambda0=None, lambda_factor=10.0, max_stages=4, tau=1.0, max_iter=40,
                          callback=None, band=0.2, bisect_steps=4, first_step=None,
                          smooth=None) -> AdjointResult:
    """``misfit_grad(x) -> (J, dJ/dx)``.  reg: tv or none (plain bounded least squares).

    ``first_step``: with bounds on every variable L-BFGS-B's first step is the whole negative
    gradient (no 1/|g| scaling), which on NVRS moved ln k by up to 7.6 and put cells on the
    bounds.  Given a value, each solve's objective is scaled so that first step changes x by at
    most ``first_step`` in any cell (the minimiser is unchanged; L-BFGS-B's curvature takes over
    from the second iteration).

    ``smooth`` = (sigma_z, sigma_y, sigma_x) in cells: a prior-preconditioned gradient.  Each
    solve runs in x = clip(x_start + S z, lo, hi) with S a Gaussian smoothing (zero-padded, so
    S = S^T) and z from 0, so dF/dz = S dF/dx: the update spreads over the neighbourhood the
    smoothing defines instead of piling into the few cells where the data are most sensitive
    (on NVRS the bare gradient put the well-block cells on the bounds and left the rest).  x is
    still ln k in every cell; the bounds are the clip, its gradient masked where it binds."""
    from scipy.optimize import minimize
    x = np.clip(np.asarray(x0, float), lo, hi)
    log = callback or (lambda msg: None)
    res = AdjointResult(x=x, misfit=np.inf)
    target = tau * n_d / 2.0

    def reg_fn(v):
        if reg == "tv":
            return total_variation(v, dims, tv_eps, wz)
        return 0.0, np.zeros_like(v)

    J0, _ = misfit_grad(x)
    R0, _ = reg_fn(x)
    res.n_grad += 1
    lam = float(lambda0) if lambda0 is not None else (J0 / R0 if R0 > 0 else 0.0)
    log(f"ADJOINT (deterministic, grid, {reg.upper()}): J(x0) = {J0:.5g}, R(x0) = {R0:.5g}, "
        f"discrepancy target J <= {target:.5g} (tau {tau:g} x n_d {n_d} / 2), lambda_0 = {lam:.4g}")
    res.history.append(float(J0))
    stages = max_stages if reg == "tv" else 1

    if smooth is not None:
        from scipy.ndimage import gaussian_filter
        nx_, ny_, nz_ = dims
        sig = tuple(float(s) for s in smooth)

        def S(v):
            return gaussian_filter(np.asarray(v, float).reshape(nz_, ny_, nx_), sig, mode="constant").ravel()

    def solve(lam, xs, label):
        last = {}
        scale = 1.0
        if smooth is not None:  # x = clip(xs + c S z): z is what L-BFGS-B moves, from 0
            # unbounded, L-BFGS-B's first step is the unit vector -g_z/|g_z|: c sets its largest
            # change of x to first_step (the objective scale below then does not change it)
            c = 1.0
            if first_step:
                J0_, gJ0 = misfit_grad(xs)
                g0 = gJ0 + lam * reg_fn(xs)[1]
                Sg = S(g0)
                m = float(np.abs(S(Sg)).max())
                if m > 0:
                    c = float(first_step) * float(np.linalg.norm(Sg)) / m

            def X(z):
                return np.clip(xs + c * S(z), lo, hi)

            def grad_z(z, gx):
                raw = xs + c * S(z)
                return c * S(np.where((raw < lo) | (raw > hi), 0.0, gx))
            v0, bnds = np.zeros_like(xs), None
        else:
            def X(z):
                return z

            def grad_z(z, gx):
                return gx
            v0, bnds = xs, [(lo, hi)] * xs.size
        if first_step:
            J, gJ = misfit_grad(xs)
            _, gR = reg_fn(xs)
            g = gJ + lam * gR
            if smooth is None:
                g = np.where(((xs <= lo) & (g > 0)) | ((xs >= hi) & (g < 0)), 0.0, g)  # projected
                gmax = float(np.abs(g).max())
            else:  # the first step moves x by S S g / scale: bound its largest cell change
                gmax = float(np.abs(S(grad_z(v0, g))).max())
            if gmax > 0:
                scale = float(first_step) / gmax

        def f(v):
            x = X(v)
            J, gJ = misfit_grad(x)
            R, gR = reg_fn(x)
            res.n_grad += 1
            last["J"], last["R"] = J, R
            return scale * (J + lam * R), scale * grad_z(v, gJ + lam * gR)

        def cb(v):
            res.history.append(float(last.get("J", np.nan)))

        r = minimize(f, v0, jac=True, method="L-BFGS-B", bounds=bnds, callback=cb,
                     options={"maxiter": int(max_iter), "maxcor": 20})
        xr = X(r.x)
        J, _ = misfit_grad(xr)
        R, _ = reg_fn(xr)
        res.n_grad += 1
        res.stages.append((lam, float(J), float(R), int(r.nit)))
        log(f"  {label}: lambda {lam:.4g}: J {J:.5g}, R {R:.5g}, {r.nit} L-BFGS-B iterations "
            f"({r.message if isinstance(r.message, str) else r.message.decode()})")
        return xr, float(J)

    prev = None  # (lambda, x, J) of the last stage still above the target
    for s in range(stages):
        xn, J = solve(lam, x, f"stage {s + 1}")
        if reg != "tv" or J > target:
            prev = (lam, xn, J)
            x = xn
            res.x, res.misfit = x, J
            if reg != "tv":
                break
            lam /= lambda_factor
            continue
        if J >= (1 - band) * target or prev is None:
            x, res.x, res.misfit = xn, xn, J
            log(f"  discrepancy principle met (J {J:.5g} <= {target:.5g}): stop")
            break
        # overshot below the noise level: bisect log(lambda) between the previous stage (J above the
        # target) and this one, warm-started from the over-regularised side, until J is in the band
        lam_hi, x_hi = prev[0], prev[1]
        lam_lo, best = lam, (xn, J)
        for b in range(bisect_steps):
            lm = float(np.sqrt(lam_hi * lam_lo))
            xb, Jb = solve(lm, x_hi, f"  bisection {b + 1}")
            if Jb > (1 + band) * target:
                lam_hi, x_hi = lm, xb
            else:
                best = (xb, Jb)
                if Jb >= (1 - band) * target:
                    break
                lam_lo = lm
        x, res.x, res.misfit = best[0], best[0], best[1]
        log(f"  discrepancy principle: J {best[1]:.5g} (target {target:.5g}, band +-{band:.0%}): stop")
        break
    return res
