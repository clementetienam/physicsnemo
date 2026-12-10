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

Multiple-point statistics (new here):
  Direct Sampling (Mariethoz, Renard & Straubhaar, WRR 2010) per layer from a
  2-D categorical or continuous training image: visit nodes on a random path,
  take the n nearest informed neighbours as a data event, scan the training image
  at random until the event distance falls under a threshold (or a fraction f is
  scanned), and paste the central value.  Facies are then mapped to perm/poro
  by per-facies distributions.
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


# ------------------------------------------------------------ multiple-point
def direct_sampling_2d(ti: np.ndarray, shape, n_neigh=24, threshold=0.05, max_frac=0.3,
                       categorical=True, rng=None, hard=None):
    """One realisation of size ``shape`` from 2-D training image ``ti``.

    ``hard``: optional array of shape ``shape`` with NaN where unconditioned."""
    rng = rng or np.random.default_rng()
    nx, ny = shape
    tx, ty = ti.shape
    sim = np.full(shape, np.nan) if hard is None else np.array(hard, float)
    path = rng.permutation(nx * ny)
    span = np.nanmax(ti) - np.nanmin(ti) + 1e-12
    max_scan = max(1, int(max_frac * tx * ty))
    # candidate offsets in order of distance (search template)
    R = 12
    oi, oj = np.mgrid[-R:R + 1, -R:R + 1]
    order = np.argsort(oi.ravel() ** 2 + oj.ravel() ** 2)[1:]
    offs = np.stack([oi.ravel()[order], oj.ravel()[order]], 1)
    for p in path:
        i, j = divmod(p, ny)
        if not np.isnan(sim[i, j]):
            continue
        ev = []
        for di, dj in offs:
            a, b = i + di, j + dj
            if 0 <= a < nx and 0 <= b < ny and not np.isnan(sim[a, b]):
                ev.append((di, dj, sim[a, b]))
                if len(ev) == n_neigh:
                    break
        if not ev:
            sim[i, j] = ti[rng.integers(tx), rng.integers(ty)]
            continue
        ev = np.array(ev)
        lo_i, hi_i = int(max(0, -ev[:, 0].min())), int(tx - max(0, ev[:, 0].max()))
        lo_j, hi_j = int(max(0, -ev[:, 1].min())), int(ty - max(0, ev[:, 1].max()))
        if hi_i <= lo_i or hi_j <= lo_j:
            sim[i, j] = ti[rng.integers(tx), rng.integers(ty)]
            continue
        # vectorised scan of a random subset of training-image positions
        ci = rng.integers(lo_i, hi_i, max_scan)
        cj = rng.integers(lo_j, hi_j, max_scan)
        vals = ti[ci[:, None] + ev[:, 0].astype(int)[None], cj[:, None] + ev[:, 1].astype(int)[None]]
        if categorical:
            d = np.mean(vals != ev[:, 2][None], axis=1)
        else:
            d = np.sqrt(np.mean(((vals - ev[:, 2][None]) / span) ** 2, axis=1))
        ok = np.flatnonzero(d <= threshold)
        best = ok[0] if ok.size else int(np.argmin(d))
        sim[i, j] = ti[ci[best], cj[best]]
    return sim


def mps_ensemble(dims, actnum, ti, n, facies_props, seed=0, **ds_kw):
    """Facies by Direct Sampling, then perm/poro per facies.

    ``facies_props``: {facies_code: (logk_mean, logk_sd, poro_mean, poro_sd)}."""
    rng = np.random.default_rng(seed)
    nx, ny, nz = dims
    act = np.asarray(actnum).reshape(-1).astype(bool)
    perm = np.zeros((n, nx * ny * nz))
    poro = np.zeros_like(perm)
    facies = np.zeros_like(perm, dtype=np.int16)
    for r in range(n):
        F = np.stack([direct_sampling_2d(ti, (nx, ny), rng=rng, **ds_kw).T for _ in range(nz)])
        f = F.reshape(-1).astype(int)
        facies[r] = f
        for code, (mk, sk, mp, sp) in facies_props.items():
            m = (f == code) & act
            perm[r, m] = np.exp(mk + sk * rng.standard_normal(m.sum()))
            poro[r, m] = np.clip(mp + sp * rng.standard_normal(m.sum()), 0.01, 0.4)
    return perm, poro, facies


def channel_training_image(nx=120, ny=120, n_channels=8, width=4, seed=0):
    """Synthetic sinuous-channel training image (1 = sand, 0 = shale) for demos."""
    rng = np.random.default_rng(seed)
    ti = np.zeros((nx, ny), np.int8)
    y = np.arange(ny)
    for _ in range(n_channels):
        x0, amp, per, ph = rng.uniform(0, nx), rng.uniform(5, 15), rng.uniform(30, 80), rng.uniform(0, 6.3)
        xc = x0 + amp * np.sin(2 * np.pi * y / per + ph)
        for j in y:
            lo, hi = int(max(0, xc[j] - width)), int(min(nx, xc[j] + width))
            ti[lo:hi, j] = 1
    return ti


def channel_ensemble(dims, actnum, n, seed=0, n_channels=(4, 8), width=(2.0, 4.5), thickness=(2, 5),
                     amplitude=(3.0, 10.0), wavelength=(20.0, 60.0), levee=1.0,
                     facies_props=None):
    """Object-based (Boolean) fluvial channels: a non-Gaussian prior.

    Each realisation drops a random number of sinuous 3-D channel bodies into shale:
    random azimuth, sinuosity (amplitude, wavelength), width and thickness, each body
    spanning a random band of layers.  A rim of ``levee`` cells around every channel
    is levee/crevasse facies.  Facies: 0 shale, 1 levee, 2 channel sand.  Within a
    facies perm is log-normal and poro normal, cell by cell (the spatial structure is
    the channels', not a covariance).  Returns perm, poro (n, nx*ny*nz, natural order)
    and facies."""
    rng = np.random.default_rng(seed)
    nx, ny, nz = dims
    act = np.asarray(actnum).reshape(-1).astype(bool)
    fp = facies_props or {0: (np.log(5.0), 0.5, 0.08, 0.02),
                          1: (np.log(80.0), 0.4, 0.17, 0.02),
                          2: (np.log(1200.0), 0.35, 0.27, 0.02)}
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    perm = np.zeros((n, nx * ny * nz))
    poro = np.zeros_like(perm)
    facies = np.zeros((n, nx * ny * nz), np.int16)
    for r in range(n):
        F = np.zeros((nz, ny, nx), np.int16)  # natural order: k slowest, i fastest
        for _ in range(rng.integers(n_channels[0], n_channels[1] + 1)):
            th = rng.uniform(0, np.pi)
            amp, lam = rng.uniform(*amplitude), rng.uniform(*wavelength)
            w = rng.uniform(*width)
            ph = rng.uniform(0, 2 * np.pi)
            c0 = rng.uniform(0.15, 0.85) * np.array([nx, ny])
            # distance from the sinuous centre line, in a frame along the azimuth
            u = (X - c0[0]) * np.cos(th) + (Y - c0[1]) * np.sin(th)
            v = -(X - c0[0]) * np.sin(th) + (Y - c0[1]) * np.cos(th)
            d = np.abs(v - amp * np.sin(2 * np.pi * u / lam + ph))
            k0 = rng.integers(0, nz)
            kz = range(k0, min(nz, k0 + rng.integers(thickness[0], thickness[1] + 1)))
            for k in kz:
                sl = F[k].T  # (nx, ny) view
                sl[(d <= w + levee) & (sl < 1)] = 1
                sl[d <= w] = 2
        f = F.reshape(-1).astype(int)
        facies[r] = f
        for code, (mk, sk, mp, sp) in fp.items():
            m = f == code
            perm[r, m] = np.exp(mk + sk * rng.standard_normal(m.sum()))
            poro[r, m] = np.clip(mp + sp * rng.standard_normal(m.sum()), 0.02, 0.35)
        perm[r, ~act], poro[r, ~act] = 0.0, 0.0
    return perm, poro, facies


# --------------------------------------------------------------- mpslib backend
def mpslib_ensemble(dims, actnum, ti, n, facies_props, method="mps_snesim_tree", n_cond=16,
                    seed=0, hard=None, workdir=None):
    """Facies realisations with mpslib (Hansen, Vu & Bach, 2016; pip package ``scikit-mps``).

    ``method``: mps_snesim_tree, mps_snesim_list, mps_genesim (ENESIM/GENESIM family).
    Each layer is simulated as a 2-D field from the training image; layers are drawn
    independently (pass a 3-D ``ti`` with shape (tx, ty, tz) for full 3-D simulation).
    ``hard``: optional (nx, ny, nz) array of conditioning facies with NaN elsewhere.
    Falls back to the built-in Direct Sampling when mpslib cannot run here."""
    nx, ny, nz = dims
    try:
        import mpslib as mps
    except ImportError:
        return mps_ensemble(dims, actnum, ti, n, facies_props, seed=seed)
    rng = np.random.default_rng(seed)
    act = np.asarray(actnum).reshape(-1).astype(bool)
    perm = np.zeros((n, nx * ny * nz))
    poro = np.zeros_like(perm)
    facies = np.zeros_like(perm, dtype=np.int16)
    three_d = np.ndim(ti) == 3
    for r in range(n):
        F = np.zeros((nz, ny, nx), int)
        for k in (range(1) if three_d else range(nz)):
            O = mps.mpslib(method=method, verbose_level=-1)
            if workdir:
                O.parameter_filename = str(workdir)
            O.par["n_real"] = 1
            O.par["rseed"] = int(rng.integers(1, 2**31 - 1))
            O.par["n_cond"] = n_cond
            O.par["simulation_grid_size"] = np.array([nx, ny, nz if three_d else 1])
            O.ti = np.asarray(ti if three_d else ti[:, :, None], float)
            if hard is not None:
                h = hard if three_d else hard[:, :, k:k + 1]
                ii = np.argwhere(np.isfinite(h))
                if len(ii):
                    O.d_hard = np.column_stack([ii.astype(float), h[np.isfinite(h)]])
            O.run()
            sim = np.asarray(O.sim[0])
            if three_d:
                F = sim.transpose(2, 1, 0).astype(int)
            else:
                F[k] = sim[:, :, 0].T.astype(int)
        f = F.reshape(-1)
        facies[r] = f
        for code, (mk, sk, mp, sp) in facies_props.items():
            m = (f == code) & act
            perm[r, m] = np.exp(mk + sk * rng.standard_normal(m.sum()))
            poro[r, m] = np.clip(mp + sp * rng.standard_normal(m.sum()), 0.01, 0.4)
    return perm, poro, facies
