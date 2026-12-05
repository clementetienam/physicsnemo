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

"""Refinement of an ensemble history match: the MAP member and the best-fitting member of a
matched ensemble are each taken further by seven methods, on the same forward model and the
same posterior as the ensemble method.

Every method works on a displacement from the start member z_s along the prior-ensemble
subspace of the parameterisation's space (resopt.hm.sampling.Subspace: z = mean + xi B,
xi ~ N(0, I_r) under the prior):

    z(xi) = z_s + (xi - xi_s) B,     xi_s = the start's subspace coordinates,
    -log posterior(xi) = 1/2 |xi|^2 + Phi(xi),   Phi = 1/2 |(g(z(xi)) - d) / sigma|^2

so the start is reproduced exactly (a level-set member is not in the prior span) and the prior
term is the ensemble's own.  The searches (L-BFGS, GA, PSO, RML, DGN) move xi in its ``k``
leading directions (the subspace is ordered by the prior's singular values); the samplers
(pCN-MCMC, SMC) move all r.

  lbfgs  L-BFGS-B on the k leading coordinates, the gradient by central differences (2k forward
         runs, batched); the surrogate forward in use (a rock-rate proxy) has no adjoint
  ga     real-coded genetic algorithm (SBX crossover, polynomial mutation, elitism; as the well
         placement GA, resopt.optim.wells.ga), box xi_s +- ``box`` on the k coordinates
  pso    particle swarm with constriction (Clerc & Kennedy 2002), same box
  rml    randomised maximum likelihood (Oliver 1996; Kitanidis 1995): n samples, each minimising
         1/2 |xi - xi_j|^2 + 1/2 |(g - d_j)/sigma|^2 with a prior draw xi_j and perturbed data d_j
         by L-BFGS-B from the start -- a posterior sample per objective
  dgn    distributed Gauss-Newton with trust regions (Gao, Vink, Chen et al. 2017, SPE J.): the
         same RML objectives solved together, each Gauss-Newton step's sensitivity fitted by
         least squares to the forward runs of all points visited so far (no adjoint)
  pcn    preconditioned Crank-Nicolson MCMC (Cotter et al. 2013), chains started at xi_s, the
         step size adapted to an acceptance of 0.25 during burn-in
  smc    tempered sequential Monte Carlo from q = N(xi_s, cov of the matched ensemble) to the
         posterior (resopt.hm.sampling.smc)

Each method returns its best point (highest posterior density visited) and, for the samplers and
RML/DGN, its sample, so a spread can be scored as well.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize

METHODS = ("lbfgs", "ga", "pso", "rml", "dgn", "pcn", "smc")


class Target:
    """The posterior on the displacement coordinates.  ``phi_batch(Z (P, n_z)) -> (P,)`` data
    misfit of parameter vectors; ``forward_batch(Z) -> G (P, n_d)`` predictions on the assimilated
    data (RML / DGN need the vector)."""

    def __init__(self, sub, z_start, forward_batch, d, sd):
        self.sub, self.zs = sub, np.asarray(z_start, float)
        self.xs = sub.coords(self.zs)[0]
        self.fwd, self.d, self.sd = forward_batch, np.asarray(d, float), np.asarray(sd, float)
        self.n_fwd = 0

    def z(self, Xi):
        return self.zs + (np.atleast_2d(Xi) - self.xs) @ self.sub.B

    def G(self, Xi):
        Xi = np.atleast_2d(Xi)
        self.n_fwd += len(Xi)
        return self.fwd(self.z(Xi))

    def phi(self, Xi):
        G = self.G(Xi)
        return 0.5 * np.sum(((G - self.d) / self.sd) ** 2, axis=1)

    def nlp(self, Xi):
        Xi = np.atleast_2d(Xi)
        return 0.5 * np.sum(Xi ** 2, 1) + self.phi(Xi)


def _embed(t, k):
    """eta (P, k) -> xi (P, r): the start's coordinates with the k leading ones moved."""
    def f(E):
        E = np.atleast_2d(E)
        X = np.repeat(t.xs[None], len(E), 0)
        X[:, :k] = t.xs[:k] + E
        return X
    return f


def lbfgs(t, k=30, iters=40, h=0.05, log=print):
    emb = _embed(t, k)

    def fg(e):
        E = np.vstack([e, e + h * np.eye(k), e - h * np.eye(k)])  # one batch: f and the central differences
        f = t.nlp(emb(E))
        return float(f[0]), (f[1:k + 1] - f[k + 1:]) / (2 * h)
    hist = []
    r = minimize(fg, np.zeros(k), jac=True, method="L-BFGS-B",
                 options={"maxiter": int(iters)}, callback=lambda e: hist.append(float(t.nlp(emb(e))[0])))
    log(f"    L-BFGS: -log posterior {hist[0] if hist else r.fun:.5g} -> {r.fun:.5g} in {r.nit} iterations")
    return emb(r.x)[0], None, hist


def ga(t, k=30, pop=40, gens=30, box=2.0, pc=0.9, eta_c=15, eta_m=20, elite=2, seed=0, log=print):
    rng = np.random.default_rng(seed)
    emb = _embed(t, k)
    X = rng.uniform(-box, box, (pop, k))
    X[0] = 0.0  # the start itself is in the first population
    f = t.nlp(emb(X))
    hist = []
    pm = 1.0 / k
    for g in range(gens):
        o = np.argsort(f)
        hist.append(float(f[o[0]]))
        kids = [X[o[e]].copy() for e in range(elite)]
        while len(kids) < pop:
            a, b = (X[min(rng.integers(pop, size=2), key=lambda z: f[z])] for _ in range(2))
            c1, c2 = a.copy(), b.copy()
            if rng.random() < pc:  # simulated binary crossover
                u = rng.random(k)
                be = np.where(u <= 0.5, (2 * u) ** (1 / (eta_c + 1)), (1 / (2 * (1 - u))) ** (1 / (eta_c + 1)))
                c1, c2 = 0.5 * ((1 + be) * a + (1 - be) * b), 0.5 * ((1 - be) * a + (1 + be) * b)
            for c in (c1, c2):  # polynomial mutation
                m = rng.random(k) < pm
                u = rng.random(k)
                dl = np.where(u < 0.5, (2 * u) ** (1 / (eta_m + 1)) - 1, 1 - (2 * (1 - u)) ** (1 / (eta_m + 1)))
                c[m] += dl[m] * 2 * box
                kids.append(np.clip(c, -box, box))
        X = np.array(kids[:pop])
        f = t.nlp(emb(X))
    b = int(np.argmin(f))
    hist.append(float(f[b]))
    log(f"    GA: -log posterior {hist[0]:.5g} -> {hist[-1]:.5g} ({gens} generations of {pop})")
    return emb(X[b])[0], emb(X), hist


def pso(t, k=30, swarm=40, iters=30, box=2.0, chi=0.7298, c1=1.49618, c2=1.49618, vmax=0.4, seed=0, log=print):
    rng = np.random.default_rng(seed)
    emb = _embed(t, k)
    X = rng.uniform(-box, box, (swarm, k))
    X[0] = 0.0
    V = rng.uniform(-vmax, vmax, (swarm, k))
    f = t.nlp(emb(X))
    P, fP = X.copy(), f.copy()
    g = int(np.argmin(fP))
    hist = [float(fP[g])]
    for _ in range(iters):
        r1, r2 = rng.random((swarm, k)), rng.random((swarm, k))
        V = np.clip(chi * (V + c1 * r1 * (P - X) + c2 * r2 * (P[g] - X)), -vmax, vmax)
        X = X + V
        out = np.abs(X) > box
        V[out] *= -0.5
        X = np.clip(X, -box, box)
        f = t.nlp(emb(X))
        better = f < fP
        P[better], fP[better] = X[better], f[better]
        g = int(np.argmin(fP))
        hist.append(float(fP[g]))
    log(f"    PSO: -log posterior {hist[0]:.5g} -> {hist[-1]:.5g} ({iters} iterations of {swarm})")
    return emb(P[g])[0], emb(P), hist


def _rml_targets(t, n, seed):
    rng = np.random.default_rng(seed)
    Xstar = rng.standard_normal((n, t.sub.r))
    Dstar = t.d + rng.standard_normal((n, t.d.size)) * t.sd
    return Xstar, Dstar


def rml(t, k=30, n=10, iters=25, h=0.05, seed=1, log=print):
    """n RML samples; each objective 1/2|xi - xi_j|^2 + 1/2|(g - d_j)/sigma|^2 on the k leading
    coordinates (the others held at the start's), L-BFGS-B with central-difference gradients."""
    emb = _embed(t, k)
    Xstar, Dstar = _rml_targets(t, n, seed)
    out = []
    for j in range(n):
        def obj(E):
            X = emb(E)
            G = t.G(X)
            return 0.5 * np.sum((X - Xstar[j]) ** 2, 1) + 0.5 * np.sum(((G - Dstar[j]) / t.sd) ** 2, 1)

        def fg(e):
            f = obj(np.vstack([e, e + h * np.eye(k), e - h * np.eye(k)]))
            return float(f[0]), (f[1:k + 1] - f[k + 1:]) / (2 * h)
        r = minimize(fg, np.zeros(k), jac=True, method="L-BFGS-B", options={"maxiter": int(iters)})
        out.append(emb(r.x)[0])
    X = np.array(out)
    f = t.nlp(X)
    log(f"    RML: {n} samples, -log posterior best {f.min():.5g}, median {np.median(f):.5g}")
    return X[int(np.argmin(f))], X, [float(v) for v in np.sort(f)]


def dgn(t, k=30, n=10, iters=12, radius=1.0, seed=1, log=print):
    """Gao et al. (2017) distributed Gauss-Newton on the same n RML objectives as ``rml``
    (resopt.hm.surrogate_hm.dgn), in the k leading coordinates."""
    from resopt.hm.surrogate_hm import dgn as _dgn
    emb = _embed(t, k)
    Xstar, Dstar = _rml_targets(t, n, seed)
    rng = np.random.default_rng(seed + 7)
    E0 = 0.3 * rng.standard_normal((n, k))  # starts scattered round the start member
    E0[0] = 0.0
    E, _G, hist, nf = _dgn(lambda E: t.G(emb(E)), E0, Xstar[:, :k] - t.xs[:k], Dstar, t.sd ** 2, iters=int(iters),
                           radius=float(radius))
    X = emb(E)
    f = t.nlp(X)
    log(f"    DGN (Gao et al. 2017): {n} objectives, {nf} forward runs, -log posterior best {f.min():.5g}")
    return X[int(np.argmin(f))], X, hist


def pcn_(t, chains=20, steps=40, beta=0.2, log=print):
    from resopt.hm.sampling import pcn
    r = pcn(lambda Xi: t.phi(Xi), np.repeat(t.xs[None], int(chains), 0), n_steps=int(steps), beta=float(beta))
    log(f"    pCN-MCMC: {r.log[-1] if r.log else ''}")
    return r.map_xi, r.Xi, r.history


def smc_(t, ens_xi, particles=60, mutate=3, temps=12, log=print):
    from resopt.hm.sampling import smc
    r = smc(lambda Xi: t.phi(Xi), ens_xi, n_particles=int(particles), n_mutate=int(mutate),
            max_temps=int(temps), center=t.xs)
    log(f"    SMC: {r.log[-1] if r.log else ''}")
    return r.map_xi, r.Xi, r.history


def refine(t, methods, ens_xi=None, cfg=None, log=print):
    """Run ``methods`` from the target's start.  Returns {method: dict(xi, sample, history, s,
    n_forward)}."""
    cfg = dict(cfg or {})
    k = min(int(cfg.get("k", 30)), t.sub.r)
    out = {}
    for m in methods:
        t0, n0 = time.time(), t.n_fwd
        m_ = m.lower()
        if m_ == "lbfgs":
            x, S, h = lbfgs(t, k, int(cfg.get("lbfgs_iters", 40)), log=log)
        elif m_ == "ga":
            x, S, h = ga(t, k, int(cfg.get("pop", 40)), int(cfg.get("gens", 30)), float(cfg.get("box", 2.0)), log=log)
        elif m_ == "pso":
            x, S, h = pso(t, k, int(cfg.get("pop", 40)), int(cfg.get("gens", 30)), float(cfg.get("box", 2.0)), log=log)
        elif m_ == "rml":
            x, S, h = rml(t, k, int(cfg.get("rml_samples", 10)), int(cfg.get("rml_iters", 25)), log=log)
        elif m_ == "dgn":
            x, S, h = dgn(t, k, int(cfg.get("rml_samples", 10)), int(cfg.get("dgn_iters", 12)), log=log)
        elif m_ == "pcn":
            x, S, h = pcn_(t, int(cfg.get("pcn_chains", 20)), int(cfg.get("pcn_steps", 40)), log=log)
        elif m_ == "smc":
            if ens_xi is None or len(ens_xi) < 2:
                continue
            x, S, h = smc_(t, ens_xi, int(cfg.get("smc_particles", 60)), log=log)
        else:
            raise ValueError(f"refine method {m}: one of {', '.join(METHODS)}")
        out[m_] = {"xi": np.asarray(x, float), "sample": None if S is None else np.atleast_2d(S),
                   "history": [float(v) for v in h], "s": round(time.time() - t0, 1), "n_forward": t.n_fwd - n0}
    return out
