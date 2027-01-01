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

"""Well placement and rate optimisation: decision encoding, GA and PSO.

Decision vector x in [0,1]^D, decoded to
    producers:  (i, j, k_top, k_bot) per producer
    injectors:  (i, j, k_top, k_bot, rate) per injector
Locations are snapped to the nearest *active* column cell (ACTNUM), so every
candidate is a valid deck.  The same encoding serves both optimisers, and
``forward(plan) -> Profile`` can be NVRS-CUDA (via ``nvrs_forward``) or the
surrogate.

GA: real-coded, tournament selection, SBX crossover, polynomial mutation, elitism.
PSO: global-best with constriction (Clerc-Kennedy chi = 0.7298, c1 = c2 = 1.49618).
Both evaluate a population per generation in parallel through ``evaluate_batch``
so two GPUs can each run a forward simulation.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .npv import Economics, Profile, npv


@dataclass
class Well:
    name: str
    kind: str  # "PROD" | "INJ"
    i: int
    j: int
    k1: int
    k2: int
    rate: float = 0.0  # injectors: surface water rate; producers use BHP control

    def compdat(self) -> str:
        return f"  '{self.name}' {self.i} {self.j} {self.k1} {self.k2} 'OPEN' 1* 1* 0.2159 /"


@dataclass
class Plan:
    wells: list[Well]

    @property
    def n_prod(self):
        return sum(w.kind == "PROD" for w in self.wells)

    @property
    def n_inj(self):
        return sum(w.kind == "INJ" for w in self.wells)

    def schedule(self, prod_bhp: float, inj_bhp_max: float, prod_orat: float | None = None) -> str:
        """ECLIPSE SCHEDULE fragment (WELSPECS / COMPDAT / WCONPROD / WCONINJE).
        prod_orat: producers on an oil-rate target with prod_bhp as the lower BHP limit (the control the
        per-well forward assumes); None: on BHP alone."""
        out = ["WELSPECS"]
        for w in self.wells:
            ph = "OIL" if w.kind == "PROD" else "WATER"
            out.append(f"  '{w.name}' 'G1' {w.i} {w.j} 1* '{ph}' /")
        out += ["/", "COMPDAT"] + [w.compdat() for w in self.wells] + ["/", "WCONPROD"]
        if prod_orat:
            # out += [f"  '{w.name}' 'OPEN' 'ORAT' {prod_orat:.1f} 4* {prod_bhp} /" for w in self.wells
            #         if w.kind == "PROD"]
            # a producer with its own rate (> 0, set by the rate optimiser) keeps it; otherwise the shared target
            out += [f"  '{w.name}' 'OPEN' 'ORAT' {(w.rate or prod_orat):.1f} 4* {prod_bhp} /" for w in self.wells
                    if w.kind == "PROD"]
        else:
            out += [f"  '{w.name}' 'OPEN' 'BHP' 5* {prod_bhp} /" for w in self.wells if w.kind == "PROD"]
        out += ["/", "WCONINJE"]
        out += [f"  '{w.name}' 'WATER' 'OPEN' 'RATE' {w.rate:.1f} 1* {inj_bhp_max} /"
                for w in self.wells if w.kind == "INJ"]
        out.append("/")
        return "\n".join(out)


@dataclass
class Space:
    actnum: np.ndarray  # (nx, ny, nz) bool
    n_prod: int
    n_inj: int
    rate_min: float = 1000.0
    rate_max: float = 30000.0
    min_spacing: int = 3  # cells; closer pairs are pushed apart
    _cols: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.actnum = np.asarray(self.actnum, bool)
        cols = np.argwhere(self.actnum.any(axis=2))  # active (i, j) columns
        if len(cols) == 0:
            raise ValueError("no active columns")
        self._cols = cols

    @property
    def dim(self) -> int:
        return 4 * self.n_prod + 5 * self.n_inj

    def _snap(self, u_i, u_j):
        nx, ny, _ = self.actnum.shape
        target = np.array([u_i * (nx - 1), u_j * (ny - 1)])
        c = self._cols[np.argmin(((self._cols - target) ** 2).sum(1))]
        return int(c[0]), int(c[1])

    def _layers(self, i, j, u1, u2):
        ks = np.flatnonzero(self.actnum[i, j])
        a, b = sorted((ks[int(u1 * (len(ks) - 1))], ks[int(u2 * (len(ks) - 1))]))
        return int(a), int(b)

    def rate_indices(self) -> np.ndarray:
        """Positions of the injection-rate coordinates in the decision vector."""
        return np.array([4 * self.n_prod + 5 * k + 4 for k in range(self.n_inj)], int)

    def decode(self, x: np.ndarray) -> Plan:
        x = np.clip(np.asarray(x, float), 0.0, 1.0)
        wells, p, used = [], 0, []
        for n in range(self.n_prod + self.n_inj):
            kind = "PROD" if n < self.n_prod else "INJ"
            i, j = self._snap(x[p], x[p + 1])
            for (ii, jj) in used:  # enforce spacing by nudging along the line from the neighbour
                if max(abs(i - ii), abs(j - jj)) < self.min_spacing:
                    i, j = self._snap(min(1, x[p] + 0.05), min(1, x[p + 1] + 0.05))
            used.append((i, j))
            k1, k2 = self._layers(i, j, x[p + 2], x[p + 3])
            rate = 0.0
            if kind == "INJ":
                rate = self.rate_min + x[p + 4] * (self.rate_max - self.rate_min)
            name = f"{'P' if kind == 'PROD' else 'I'}{n + 1 if kind == 'PROD' else n - self.n_prod + 1}"
            # ECLIPSE indices are 1-based
            wells.append(Well(name, kind, i + 1, j + 1, k1 + 1, k2 + 1, rate))
            p += 4 if kind == "PROD" else 5
        return Plan(wells)


def encode(space: "Space", plan: Plan) -> np.ndarray:
    """Decision vector for a plan (the inverse of Space.decode, up to snapping)."""
    nx, ny, _ = space.actnum.shape
    x = []
    for w in plan.wells:
        i, j = w.i - 1, w.j - 1
        ks = np.flatnonzero(space.actnum[i, j]) if 0 <= i < nx and 0 <= j < ny else np.array([0])
        ks = ks if len(ks) else np.array([0])
        pos = lambda k: float(np.argmin(np.abs(ks - k)) / max(len(ks) - 1, 1))  # noqa: E731
        x += [i / max(nx - 1, 1), j / max(ny - 1, 1), pos(w.k1 - 1), pos(w.k2 - 1)]
        if w.kind == "INJ":
            x.append((w.rate - space.rate_min) / max(space.rate_max - space.rate_min, 1e-9))
    return np.clip(np.array(x, float), 0.0, 1.0)


@dataclass
class SubSpace:
    """Optimise part of a Space: ``locations`` (rates held at ``fixed_rate``), ``rates``
    (locations held at ``x_fixed``), or ``both`` (the whole Space)."""

    base: "Space"
    target: str = "both"
    x_fixed: np.ndarray | None = None
    fixed_rate: float = 4000.0

    def __post_init__(self):
        self._ri = self.base.rate_indices()
        if self.target == "rates" and self.x_fixed is None:
            raise ValueError("optimising rates alone needs fixed well locations")
        if self.target == "locations":
            self._free = np.setdiff1d(np.arange(self.base.dim), self._ri)
        elif self.target == "rates":
            self._free = self._ri
        else:
            self._free = np.arange(self.base.dim)

    def __getattr__(self, k):  # n_prod, n_inj, actnum, rate_min, ... from the base space
        return getattr(self.base, k)

    @property
    def dim(self) -> int:
        return len(self._free)

    def rate_indices(self) -> np.ndarray:
        return np.flatnonzero(np.isin(self._free, self._ri))

    def full(self, u) -> np.ndarray:
        if self.x_fixed is not None:
            x = np.array(self.x_fixed, float)
        else:
            x = np.full(self.base.dim, 0.5)
            x[self._ri] = (self.fixed_rate - self.base.rate_min) / max(self.base.rate_max - self.base.rate_min, 1e-9)
        x[self._free] = u
        return x

    def decode(self, u) -> Plan:
        return self.base.decode(self.full(u))


Forward = Callable[[Plan], Profile]


def evaluate_batch(X, space: Space, forward: Forward, econ: Economics, workers: int = 2):
    plans = [space.decode(x) for x in X]
    if hasattr(forward, "many"):          # a forward that takes the whole population at once
        profiles = forward.many(plans)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            profiles = list(ex.map(forward, plans))
    out = [npv(pr, econ) for pr in profiles]
    return np.array([v for v, _ in out]), [d for _, d in out], plans


@dataclass
class Result:
    best_x: np.ndarray
    best_npv: float
    best_plan: Plan
    best_info: dict
    history: list[dict]


def ga(space, forward, econ, pop=24, gens=30, pc=0.9, eta_c=15, eta_m=20, elite=2,
       seed=0, workers=2, callback=None) -> Result:
    rng = np.random.default_rng(seed)
    D = space.dim
    pm = 1.0 / D
    X = rng.random((pop, D))
    f, info, plans = evaluate_batch(X, space, forward, econ, workers)
    hist = []
    for g in range(gens):
        order = np.argsort(-f)
        hist.append({"gen": g, "best": float(f[order[0]]), "mean": float(f.mean())})
        if callback:
            callback(hist[-1], plans[order[0]])
        children = [X[order[e]].copy() for e in range(elite)]
        while len(children) < pop:
            a, b = (X[max(rng.integers(pop, size=2), key=lambda z: f[z])] for _ in range(2))
            c1, c2 = a.copy(), b.copy()
            if rng.random() < pc:  # SBX
                u = rng.random(D)
                beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta_c + 1)), (1 / (2 * (1 - u))) ** (1 / (eta_c + 1)))
                c1 = 0.5 * ((1 + beta) * a + (1 - beta) * b)
                c2 = 0.5 * ((1 - beta) * a + (1 + beta) * b)
            for c in (c1, c2):  # polynomial mutation
                m = rng.random(D) < pm
                u = rng.random(D)
                d = np.where(u < 0.5, (2 * u) ** (1 / (eta_m + 1)) - 1, 1 - (2 * (1 - u)) ** (1 / (eta_m + 1)))
                c[m] += d[m]
                children.append(np.clip(c, 0, 1))
        X = np.array(children[:pop])
        f, info, plans = evaluate_batch(X, space, forward, econ, workers)
    b = int(np.argmax(f))
    hist.append({"gen": gens, "best": float(f[b]), "mean": float(f.mean())})  # the last generation too
    if callback:
        callback(hist[-1], plans[b])
    return Result(X[b], float(f[b]), plans[b], info[b], hist)


def pso(space, forward, econ, swarm=24, iters=30, chi=0.7298, c1=1.49618, c2=1.49618,
        vmax=0.2, seed=0, workers=2, callback=None) -> Result:
    rng = np.random.default_rng(seed)
    D = space.dim
    X = rng.random((swarm, D))
    V = (rng.random((swarm, D)) - 0.5) * vmax
    f, info, plans = evaluate_batch(X, space, forward, econ, workers)
    P, fP = X.copy(), f.copy()
    P_plan, P_info = list(plans), list(info)  # each particle's personal-best plan
    g = int(np.argmax(fP))
    hist = []
    for it in range(iters):
        hist.append({"gen": it, "best": float(fP[g]), "mean": float(f.mean())})
        if callback:
            callback(hist[-1], P_plan[g])
        r1, r2 = rng.random((swarm, D)), rng.random((swarm, D))
        V = chi * (V + c1 * r1 * (P - X) + c2 * r2 * (P[g] - X))
        V = np.clip(V, -vmax, vmax)
        X = X + V
        out = (X < 0) | (X > 1)  # reflect at the box
        V[out] *= -0.5
        X = np.clip(X, 0, 1)
        f, info, plans = evaluate_batch(X, space, forward, econ, workers)
        for s in np.flatnonzero(f > fP):
            P[s], fP[s], P_plan[s], P_info[s] = X[s], f[s], plans[s], info[s]
        g = int(np.argmax(fP))
    hist.append({"gen": iters, "best": float(fP[g]), "mean": float(f.mean())})  # the last step too
    if callback:
        callback(hist[-1], P_plan[g])
    return Result(P[g], float(fP[g]), P_plan[g], P_info[g], hist)
