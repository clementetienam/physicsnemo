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

"""Posterior sampling after an ensemble smoother: pCN-MCMC and SMC in the prior-ensemble subspace.

Coordinates.  The prior ensemble Z_0 (N, n) gives the affine subspace z = zbar_0 + xi B, with
B (r, n) the scaled principal anomalies (r = N - 1) and xi ~ N(0, I_r) its Gaussian prior.  Every
Kalman-type update (aREKI, ES-MDA, iES) is a combination of ensemble anomalies, so an iES posterior
lies in this subspace; ``Subspace.coords`` recovers its xi by least squares.

    posterior   pi(xi) ~ N(xi; 0, I) exp(-Phi(xi)),   Phi = 0.5 ||(g(z(xi)) - d) / sd||^2

pCN-MCMC (Cotter, Roberts, Stuart & White 2013): xi' = sqrt(1 - b^2) xi + b eta, accepted with
    min(1, exp(Phi(xi) - Phi(xi'))) -- the prior is preserved exactly, so the step does not
    degrade with dimension.  N chains in parallel (one batched forward per step), started from the
    iES members; b adapted towards 25 % acceptance during burn-in, then fixed.

SMC (Del Moral, Doucet & Jasra 2006; Beskos, Jasra, Kantas & Thiery 2016) bridging from the
    Gaussian q fitted to the iES posterior to pi:  pi_phi ~ q^(1 - phi) (N(0, I) e^-Phi)^phi,
    phi 0 -> 1, each increment chosen by bisection so the effective sample size stays at
    ess_frac P; systematic resampling; mutation by Metropolis random walks with the particles'
    covariance as the proposal (adaptive scale).  Starting from q (already close to pi) needs
    few temperatures; the weights correct q's Gaussian error.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class Subspace:
    def __init__(self, Z0: np.ndarray):
        Z0 = np.asarray(Z0, float)
        self.mean = Z0.mean(0)
        U, s, Vt = np.linalg.svd((Z0 - self.mean) / np.sqrt(len(Z0) - 1), full_matrices=False)
        r = int(np.sum(s > s[0] * 1e-8))
        self.B = s[:r, None] * Vt[:r]  # (r, n): z = mean + xi B, xi ~ N(0, I_r)
        self.r = r

    def z(self, Xi):
        return self.mean + np.atleast_2d(Xi) @ self.B

    def coords(self, Z):
        return np.linalg.lstsq(self.B.T, (np.atleast_2d(Z) - self.mean).T, rcond=None)[0].T


@dataclass
class SampleResult:
    Xi: np.ndarray                     # final samples (P, r)
    Phi: np.ndarray                    # their data misfits
    map_xi: np.ndarray                 # highest posterior density visited
    map_logpost: float
    history: list = field(default_factory=list)   # mean Phi per step
    log: list = field(default_factory=list)
    n_forward: int = 0


def _logprior(Xi):
    return -0.5 * np.sum(Xi ** 2, axis=1)


def pcn(phi_fn, Xi0, n_steps=60, beta=0.2, target=0.25, burn=None, seed=0, callback=None) -> SampleResult:
    """``phi_fn(Xi (P, r)) -> Phi (P,)`` batched.  Chains start at Xi0."""
    rng = np.random.default_rng(seed)
    X = np.array(Xi0, float)
    F = phi_fn(X)
    lp = _logprior(X) - F
    k = int(np.argmax(lp))
    res = SampleResult(X, F, X[k].copy(), float(lp[k]), [float(F.mean())], [], len(X))
    burn = n_steps // 2 if burn is None else burn
    for s in range(n_steps):
        Xn = np.sqrt(1 - beta ** 2) * X + beta * rng.standard_normal(X.shape)
        Fn = phi_fn(Xn)
        res.n_forward += len(X)
        acc = np.log(rng.uniform(size=len(X))) < (F - Fn)
        X[acc], F[acc] = Xn[acc], Fn[acc]
        lp = _logprior(X) - F
        k = int(np.argmax(lp))
        if lp[k] > res.map_logpost:
            res.map_xi, res.map_logpost = X[k].copy(), float(lp[k])
        rate = float(acc.mean())
        msg = (f"pCN step {s + 1}/{n_steps}: acceptance {rate:.2f}, beta {beta:.3f}, mean Phi {F.mean():.5g}, "
               f"min Phi {F.min():.5g}, best log posterior {res.map_logpost:.5g}")
        if s < burn:
            beta = float(np.clip(beta * np.exp(rate - target), 0.01, 1.0))
        res.history.append(float(F.mean()))
        res.log.append(msg)
        if callback:
            callback(msg)
    res.Xi, res.Phi = X, F
    return res


def _systematic(w, rng):
    P = len(w)
    c = np.cumsum(w)
    c[-1] = 1.0
    return np.searchsorted(c, (rng.uniform() + np.arange(P)) / P)


def smc(phi_fn, Xi_q, n_particles=40, ess_frac=0.5, n_mutate=3, seed=0, jitter=1e-3, max_temps=30,
        callback=None, center=None) -> SampleResult:
    """Tempered SMC from q = N(center, cov of ``Xi_q``) to the posterior (center: the mean of
    ``Xi_q`` unless given, e.g. the previous stage's MAP)."""
    rng = np.random.default_rng(seed)
    Xi_q = np.atleast_2d(np.asarray(Xi_q, float))
    r = Xi_q.shape[1]
    mq = Xi_q.mean(0) if center is None else np.asarray(center, float)
    Cq = np.cov(Xi_q.T) + jitter * np.eye(r) if len(Xi_q) > 1 else np.eye(r)
    Cq = Cq + max(jitter, 1e-6 * np.trace(Cq) / r) * np.eye(r)
    Lq = np.linalg.cholesky(Cq)
    Lq_inv = np.linalg.inv(Lq)
    _, logdet = np.linalg.slogdet(Cq)

    def logq(X):
        y = (X - mq) @ Lq_inv.T
        return -0.5 * np.sum(y ** 2, 1) - 0.5 * logdet

    X = mq + rng.standard_normal((n_particles, r)) @ Lq.T
    F = phi_fn(X)
    res = SampleResult(X, F, X[0].copy(), -np.inf, [float(F.mean())], [], n_particles)
    lw = np.zeros(n_particles)
    phi_t = 0.0

    def ell(X, F):  # log of the target relative to q: log N(0, I) - Phi - log q
        return _logprior(X) - F - logq(X)

    def track(X, F):
        lp = _logprior(X) - F
        k = int(np.argmax(lp))
        if lp[k] > res.map_logpost:
            res.map_xi, res.map_logpost = X[k].copy(), float(lp[k])
    track(X, F)
    scale = 2.38 / np.sqrt(r)
    for t in range(max_temps):
        L = ell(X, F)

        def ess(dphi):
            a = lw + dphi * L
            w = np.exp(a - a.max())
            w /= w.sum()
            return 1.0 / np.sum(w ** 2)
        if ess(1.0 - phi_t) >= ess_frac * n_particles:
            dphi = 1.0 - phi_t
        else:
            lo, hi = 0.0, 1.0 - phi_t
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if ess(mid) >= ess_frac * n_particles else (lo, mid)
            dphi = max(lo, 1e-6)
        phi_t = min(1.0, phi_t + dphi)
        lw = lw + dphi * L
        w = np.exp(lw - lw.max())
        w /= w.sum()
        e = 1.0 / np.sum(w ** 2)
        idx = _systematic(w, rng)
        X, F, lw = X[idx], F[idx], np.zeros(n_particles)

        def logpi(X, F, p=phi_t):
            return (1 - p) * logq(X) + p * (_logprior(X) - F)
        C = np.cov(X.T) + 1e-9 * np.eye(r) if len(np.unique(idx)) > 1 else Cq
        Lc = np.linalg.cholesky(C + 1e-9 * np.trace(C) / r * np.eye(r))
        accs = []
        for _ in range(n_mutate):
            Xn = X + scale * rng.standard_normal(X.shape) @ Lc.T
            Fn = phi_fn(Xn)
            res.n_forward += n_particles
            acc = np.log(rng.uniform(size=n_particles)) < logpi(Xn, Fn) - logpi(X, F)
            X[acc], F[acc] = Xn[acc], Fn[acc]
            track(X, F)
            accs.append(acc.mean())
        a = float(np.mean(accs))
        scale = float(np.clip(scale * np.exp(a - 0.25), 0.05, 3.0))
        msg = (f"SMC temperature {t + 1}: phi {phi_t:.4f} (ESS before resampling {e:.1f}/{n_particles}), "
               f"{len(np.unique(idx))} distinct after resampling, acceptance {a:.2f}, mean Phi {F.mean():.5g}, "
               f"min Phi {F.min():.5g}")
        res.history.append(float(F.mean()))
        res.log.append(msg)
        if callback:
            callback(msg)
        if phi_t >= 1.0:
            break
    res.Xi, res.Phi = X, F
    return res


def rwm(phi_fn, Xi0, n_steps=60, step=0.1, target=0.25, burn=None, seed=1, callback=None) -> SampleResult:
    """Random-walk Metropolis MCMC in the whitened subspace: xi' = xi + step N(0, I), accepted with
    min(1, exp(log pi(xi') - log pi(xi))), log pi = -1/2 |xi|^2 - Phi; the step adapted toward the
    target acceptance during burn-in.  Chains start at Xi0 (the best-of-best field)."""
    rng = np.random.default_rng(seed)
    X = np.array(Xi0, float)
    F = phi_fn(X)
    lp = _logprior(X) - F
    k = int(np.argmax(lp))
    res = SampleResult(X, F, X[k].copy(), float(lp[k]), [float(F.mean())], [], len(X))
    burn = n_steps // 2 if burn is None else burn
    for s in range(n_steps):
        Xn = X + step * rng.standard_normal(X.shape)
        Fn = phi_fn(Xn)
        res.n_forward += len(X)
        lpn = _logprior(Xn) - Fn
        acc = np.log(rng.uniform(size=len(X))) < (lpn - lp)
        X[acc], F[acc], lp[acc] = Xn[acc], Fn[acc], lpn[acc]
        k = int(np.argmax(lp))
        if lp[k] > res.map_logpost:
            res.map_xi, res.map_logpost = X[k].copy(), float(lp[k])
        rate = float(acc.mean())
        msg = (f"MCMC (random walk) step {s + 1}/{n_steps}: acceptance {rate:.2f}, step {step:.4f}, mean Phi "
               f"{F.mean():.5g}, min Phi {F.min():.5g}, best log posterior {res.map_logpost:.5g}")
        if s < burn:
            step = float(np.clip(step * np.exp(rate - target), 1e-4, 2.0))
        res.history.append(float(F.mean()))
        res.log.append(msg)
        if callback:
            callback(msg)
    res.Xi, res.Phi = X, F
    return res


def gauss_newton(g_fn, xi0, d, sd, iters=10, h=0.05, lam=1.0, callback=None) -> SampleResult:
    """Gauss-Newton (Levenberg-Marquardt) for the MAP in the whitened subspace:
    min 1/2 |(g(xi) - d) / sd|^2 + 1/2 |xi|^2.  The Jacobian by forward differences, all r + 1
    fields in one batched forward call (g_fn: (P, r) -> (P, n_d)); the step
    (J^T J + (1 + lam) I) dxi = -(J^T res + xi), lam up 10x on a rejected step, down 3x on an accepted."""
    x = np.array(xi0, float).ravel()
    r = x.size

    def obj(gx, xx):
        return 0.5 * float(np.sum(((gx - d) / sd) ** 2)) + 0.5 * float(xx @ xx)
    gx = g_fn(x[None])[0]
    J0 = obj(gx, x)
    res = SampleResult(x[None].copy(), np.array([J0 - 0.5 * float(x @ x)]), x.copy(), -J0, [J0], [], 1)
    for it in range(iters):
        X = np.vstack([x[None], x[None] + h * np.eye(r)])
        G = g_fn(X)
        res.n_forward += len(X)
        gx = G[0]
        Jm = ((G[1:] - gx) / h).T / sd[:, None]           # (n_d, r), whitened by the data noise
        rv = (gx - d) / sd
        A = Jm.T @ Jm + np.eye(r)
        b = -(Jm.T @ rv + x)
        J = obj(gx, x)
        for _ in range(6):
            dx = np.linalg.solve(A + lam * np.eye(r), b)
            xn = x + dx
            gn = g_fn(xn[None])[0]
            res.n_forward += 1
            Jn = obj(gn, xn)
            if Jn < J:
                x, lam = xn, max(lam / 3.0, 1e-4)
                J = Jn
                break
            lam *= 10.0
        res.history.append(J)
        msg = f"Gauss-Newton iteration {it + 1}/{iters}: objective {J:.6g}, lambda {lam:.3g}, |dx| {np.linalg.norm(dx):.4g}"
        res.log.append(msg)
        if callback:
            callback(msg)
        if lam > 1e6:
            break
    res.Xi = x[None]
    res.Phi = np.array([J - 0.5 * float(x @ x)])
    res.map_xi, res.map_logpost = x.copy(), -J
    return res


# ── 2026-12-17 (user): SMC and MCMC history matching straight from the prior ─────────────────────────────
# The samplers above start from an ensemble smoother's posterior.  These start from the prior ensemble itself
# (its members are exact draws of N(0, I) in the subspace coordinates) and carry each particle's simulated data
# G, so the final posterior needs no extra forward.  g_fn(Xi (P, r)) -> G (P, n_d), batched (one surrogate
# forward of the whole ensemble); phi_of(G) -> Phi (P,).
#
# SMC: adaptive tempering with pCN mutations (Kantas, Beskos & Jasra 2014; Beskos, Jasra, Law, Tempone & Zhou
#      2017), pi_t ~ N(0, I) exp(-t Phi), t 0 -> 1, each increment set by bisection so the effective sample size
#      of the incremental weights exp(-dt Phi) is ess_frac P; systematic resampling; n_mutate pCN steps per
#      temperature, invariant for pi_t (accept min(1, exp(-t (Phi' - Phi)))), beta adapted toward 25 %
#      acceptance.  Stops at t = 1 or after max_temps (then the result is the tempered posterior at t, said so).
# pCN: N parallel pCN chains on the full posterior (t = 1), from the prior members.
# MCMC: N parallel random-walk Metropolis chains, same start and target.

def _ess(lw):
    w = np.exp(lw - lw.max())
    w /= w.sum()
    return 1.0 / np.sum(w ** 2), w


def smc_pcn_from_prior(g_fn, phi_of, Xi0, max_temps=25, n_mutate=3, ess_frac=0.5, beta=0.2, target=0.25,
                       seed=0, callback=None, G0=None, beta_min=0.002):
    # (user 2026-12-17) beta_min: floor of the adapted pCN step (was fixed at 0.002); with a lower target
    # acceptance and more moves the later temperatures keep exploring instead of only resampling
    rng = np.random.default_rng(seed)
    X = np.array(Xi0, float)
    P = len(X)
    G = np.asarray(g_fn(X) if G0 is None else G0, float)
    F = phi_of(G)
    res = SampleResult(X, F, X[int(np.argmin(F))].copy(), -np.inf, [float(F.mean())], [], 0 if G0 is not None else P)
    res.temps, res.accept, res.ess = [0.0], [], []
    t = 0.0
    for k in range(max_temps):
        if _ess(-(1.0 - t) * F)[0] >= ess_frac * P:
            dt = 1.0 - t
        else:
            lo, hi = 0.0, 1.0 - t
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if _ess(-mid * F)[0] >= ess_frac * P else (lo, mid)
            dt = max(lo, 1e-12)
        e, w = _ess(-dt * F)
        t = min(1.0, t + dt)
        idx = _systematic(w, rng)
        X, G, F = X[idx].copy(), G[idx].copy(), F[idx].copy()
        nd = len(np.unique(idx))
        accs = []
        for _ in range(n_mutate):
            Xn = np.sqrt(1.0 - beta ** 2) * X + beta * rng.standard_normal(X.shape)
            Gn = np.asarray(g_fn(Xn), float)
            Fn = phi_of(Gn)
            res.n_forward += P
            acc = np.log(rng.uniform(size=P)) < -t * (Fn - F)
            X[acc], G[acc], F[acc] = Xn[acc], Gn[acc], Fn[acc]
            a = float(acc.mean())
            accs.append(a)
            # beta = float(np.clip(beta * np.exp(a - target), 0.002, 1.0))
            beta = float(np.clip(beta * np.exp(a - target), beta_min, 1.0))
        res.temps.append(t); res.accept.append(float(np.mean(accs))); res.ess.append(float(e))
        res.history.append(float(F.mean()))
        msg = (f"SMC temperature {k + 1}: t {t:.3e}, ESS {e:.0f}/{P}, {nd} distinct after resampling, pCN "
               f"acceptance {np.mean(accs):.2f}, beta {beta:.4f}, mean Phi {F.mean():.6g}, min Phi {F.min():.6g}")
        res.log.append(msg)
        if callback:
            callback(msg)
        if t >= 1.0:
            break
    res.Xi, res.Phi, res.G, res.t_final = X, F, G, t
    return res


def chains_from_prior(g_fn, phi_of, Xi0, kind="pCN", n_steps=50, step=0.05, target=0.25, burn=None, seed=1,
                      callback=None, G0=None):
    rng = np.random.default_rng(seed)
    X = np.array(Xi0, float)
    P = len(X)
    G = np.asarray(g_fn(X) if G0 is None else G0, float)
    F = phi_of(G)
    res = SampleResult(X, F, X[int(np.argmin(F))].copy(), -np.inf, [float(F.mean())], [], 0 if G0 is not None else P)
    res.accept = []
    burn = n_steps // 2 if burn is None else burn
    for s in range(n_steps):
        eta = rng.standard_normal(X.shape)
        Xn = np.sqrt(1.0 - step ** 2) * X + step * eta if kind == "pCN" else X + step * eta
        Gn = np.asarray(g_fn(Xn), float)
        Fn = phi_of(Gn)
        res.n_forward += P
        la = (F - Fn) if kind == "pCN" else (_logprior(Xn) - Fn) - (_logprior(X) - F)
        acc = np.log(rng.uniform(size=P)) < la
        X[acc], G[acc], F[acc] = Xn[acc], Gn[acc], Fn[acc]
        a = float(acc.mean())
        if s < burn:
            step = float(np.clip(step * np.exp(a - target), 1e-4, 1.0 if kind == "pCN" else 2.0))
        res.accept.append(a); res.history.append(float(F.mean()))
        msg = (f"{'pCN' if kind == 'pCN' else 'random-walk'} MCMC step {s + 1}/{n_steps}: acceptance {a:.2f}, "
               f"step {step:.4f}, mean Phi {F.mean():.6g}, min Phi {F.min():.6g}")
        res.log.append(msg)
        if callback:
            callback(msg)
    res.Xi, res.Phi, res.G = X, F, G
    return res
