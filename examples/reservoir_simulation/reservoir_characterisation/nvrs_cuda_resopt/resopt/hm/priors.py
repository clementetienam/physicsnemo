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

"""Prior realisations of the static fields.

Two-point statistics (the Norne workflow's generator, ported):
  layer-by-layer stationary Gaussian random fields sampled by FFT (circulant
  embedding of a Gaussian covariance), correlation length drawn per layer
  around ``range_cells``; porosity and log-permeability are coupled with
  correlation rho, perm = exp(mu_k + s_k (rho X1 + sqrt(1-rho^2) X2)),
  fault multipliers ~ N(0.6, 0.5) clipped to bounds.  Same parameters as
  ``norne/src/inverse/utils/ensemble_generation.py::NorneInitialEnsemble``.
"""

from __future__ import annotations

import numpy as np


# ------------------------------------------------------------------ two-point
def fft_gaussian(shape2d, corr_len, rng, sdev=1.0):
    """Stationary Gaussian field with Gaussian covariance, unit variance, by FFT."""
    nx, ny = shape2d
    px, py = 2 * nx, 2 * ny  # embed to avoid wrap-around correlation
    kx = np.fft.fftfreq(px)[:, None]
    ky = np.fft.fftfreq(py)[None, :]
    L = max(corr_len, 1e-3)
    spec = np.exp(-(np.pi * L) ** 2 * (kx ** 2 + ky ** 2))  # FT of exp(-(r/L)^2)
    noise = rng.standard_normal((px, py)) + 1j * rng.standard_normal((px, py))
    f = np.fft.ifft2(np.sqrt(spec) * noise).real[:nx, :ny]
    return sdev * (f - f.mean()) / (f.std() + 1e-12)


def two_point_ensemble(dims, actnum, poro_mean, logk_mean, n, poro_sd=0.05, logk_sd=1.0,
                       rho=0.7, range_cells=26.0, range_sd=2.0, n_faults=53,
                       fault_mean=0.6, fault_sd=0.5, fault_bounds=(1e-5, 2.0), seed=0):
    """Return perm (n, ncell), poro (n, ncell), fault multipliers (n, n_faults).

    ``dims`` = (nx, ny, nz); field vectors are in ECLIPSE order (i fastest).
    ``poro_mean`` / ``logk_mean`` are full-grid base fields (as in Norne)."""
    rng = np.random.default_rng(seed)
    nx, ny, nz = dims
    act = np.asarray(actnum).reshape(-1).astype(bool)
    N = nx * ny * nz
    perm = np.zeros((n, N))
    poro = np.zeros((n, N))
    for r in range(n):
        X1 = np.empty((nz, ny, nx))
        X2 = np.empty((nz, ny, nx))
        for k in range(nz):
            L1 = rng.normal(range_cells, range_sd)
            L2 = rng.normal(range_cells, range_sd)
            X1[k] = fft_gaussian((nx, ny), L1, rng).T
            X2[k] = fft_gaussian((nx, ny), L2, rng).T
        x1, x2 = X1.reshape(-1), X2.reshape(-1)
        poro[r, act] = np.clip(poro_mean[act] + poro_sd * x1[act], 0.01, 0.4)
        z = rho * x1 + np.sqrt(1 - rho ** 2) * x2
        perm[r, act] = np.exp(logk_mean[act] + logk_sd * z[act])
    faults = np.clip(fault_mean + fault_sd * rng.standard_normal((n, n_faults)), *fault_bounds)
    return perm, poro, faults
