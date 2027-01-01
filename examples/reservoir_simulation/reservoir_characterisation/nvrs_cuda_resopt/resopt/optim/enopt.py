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

"""EnOpt / StoSAG: ensemble-based robust optimisation of expected NPV.

Chen, Oliver & Zhang (SPE J. 2009) estimate the gradient of the objective from an
ensemble of control perturbations; StoSAG (Fonseca et al., IJNME 2017) pairs each
perturbation with one geological realisation, which gives an unbiased estimate of the
gradient of the *expected* NPV over the realisations:

    u_j = u_bar + C_u^{1/2} z_j,     z_j ~ N(0, I),   j = 1..N
    g   = 1/(N-1) sum_j (u_j - u_bar) (J(u_j, m_j) - J(u_bar, m_j))
    d   = C_u g / ||C_u g||_inf
    u   <- clip(u_bar + a d, 0, 1)     with backtracking on the mean objective

C_u: a smooth covariance along each well's time-varying controls (spherical, range
``corr_len`` control steps) so the perturbations are smooth schedules; placement
coordinates are perturbed independently.  The decision vector is the same [0,1]^D
encoding the GA/PSO use (``wells.Space``), so locations are optimised as a continuous
relaxation and snapped to active cells when decoded.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class EnOptResult:
    u: np.ndarray
    J: float
    history: list


def spherical_cov(n, corr_len, sd):
    i = np.arange(n)
    h = np.abs(i[:, None] - i[None]) / max(corr_len, 1e-9)
    c = np.where(h < 1, 1 - 1.5 * h + 0.5 * h**3, 0.0)
    return sd**2 * c


def enopt(objective: Callable[[np.ndarray, int], float], u0: np.ndarray, n_real: int,
          N: int = 20, iters: int = 20, step: float = 0.3, sd: float = 0.1, cov: np.ndarray | None = None,
          max_backtrack: int = 4, workers: int = 2, seed: int = 0, callback=None, ahead=None) -> EnOptResult:
    """Maximise E_j[ objective(u, j) ] over j = 0..n_real-1.

    ``objective(u, j)``: NPV of decision vector u in realisation j (any forward model).
    ``cov``: control covariance (D x D); default sd^2 I.
    ``ahead``: called with the (N, D) perturbed controls before they are evaluated, for a forward that runs them together."""
    rng = np.random.default_rng(seed)
    D = u0.size
    C = cov if cov is not None else sd**2 * np.eye(D)
    import torch
    from resopt.hm.param import _device
    _d = _device()  # the GPU (user, 2026-12-04: the optimisation runs on the GPU)
    L = torch.linalg.cholesky(torch.as_tensor(C + 1e-12 * np.eye(D), dtype=torch.float64, device=_d))
    ex = ThreadPoolExecutor(workers)

    def mean_J(u):
        return float(np.mean(list(ex.map(lambda j: objective(u, j), range(n_real)))))

    u = np.clip(np.asarray(u0, float), 0, 1)
    J = mean_J(u)
    hist = [{"iter": 0, "J": J, "step": step}]
    if callback:
        callback(hist[-1], u)
    for it in range(1, iters + 1):
        reals = rng.integers(0, n_real, N)
        Z = rng.standard_normal((N, D))
        U = np.clip(u + (torch.as_tensor(Z, dtype=torch.float64, device=_d) @ L.T).cpu().numpy(), 0, 1)
        if ahead:
            ahead(U)
        base = dict(zip(set(reals.tolist()), ex.map(lambda j: objective(u, j), set(reals.tolist()))))
        Jp = np.array(list(ex.map(lambda k: objective(U[k], int(reals[k])), range(N))))
        dJ = Jp - np.array([base[int(j)] for j in reals])
        Ut = torch.as_tensor(U - U.mean(0), dtype=torch.float64, device=_d)
        g = Ut.T @ torch.as_tensor(dJ, dtype=torch.float64, device=_d) / (N - 1)
        d = (torch.as_tensor(C, dtype=torch.float64, device=_d) @ g).cpu().numpy()
        nrm = np.abs(d).max()
        if nrm == 0:
            break
        d = d / nrm
        a, improved = step, False
        for _ in range(max_backtrack + 1):
            un = np.clip(u + a * d, 0, 1)
            Jn = mean_J(un)
            if Jn > J:
                u, J, improved = un, Jn, True
                break
            a *= 0.5
        step = a * (1.5 if improved else 1.0)
        hist.append({"iter": it, "J": J, "step": a, "improved": improved})
        if callback:
            callback(hist[-1], u)
        if not improved and a < 1e-3:
            break
    ex.shutdown()
    return EnOptResult(u, J, hist)
