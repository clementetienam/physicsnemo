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

"""Ensemble level-set (ELS) and sparse ensemble level-set (SELE) history matching, C. Etienam's
PhD methods (Villegas, Etienam, Dorn & Babaei, Inverse Problems), with any ensemble assimilation
method of resopt.hm.ensemble (ESMDA, EKI, aREKI, EnRML, IES, IES2; EnKF).

Every member is the state

    Y = [a, phi_k, b, phi_poro]

phi_k is the signed distance (cells, per layer) to the sand / shale boundary of ln k: + in sand,
- in shale; phi_poro the same for porosity.  a and b are the codes of ln k and porosity:

  ELS   a = ln k, b = poro themselves (identity codec)
  SELE  a, b the sparse coefficients of ln k and porosity over a K-SVD codebook learnt for each
        (orthogonal matching pursuit); any parameterisation of resopt.hm.param (PCA, DCT,
        k-means, AE, VCAE) can stand in for K-SVD + OMP.

Each update is computed with Norne's gain (rows scaled by compute_rowwise_scaling) and multiplied,
member by member, by

    c = [loc, B(phi_k), loc, B(phi_poro)]

B the narrow band: 1 on the cells at the sand / shale boundary (|phi| <= band cells), 0 elsewhere,
so the level sets change only where the boundary is (the boundary moves); loc the well-distance
localisation (Norne's) on the field rows -- the cells of an identity codec; a code has no geometry,
so its rows take 1.

After the update the level sets are reinitialised to signed distances of their new zero contour,
and the spatial fields are recovered -- the codebook times the updated codes -- and recombined,
perm and porosity alike: the field is truncated (2-means cut) into sand 1 / shale 0, the level set
by its sign (+ 1, - 0); where the two agree the voxel value is kept, where they disagree the cell
takes the level set's facies value -- the mean of the member's field in that facies (sand mean or
shale mean).  The recombined fields are what the simulator gets.
"""

from __future__ import annotations

import numpy as np
import torch

from resopt.hm.param import _device

_DIST = {}


def _T(x, dev):
    return torch.as_tensor(np.asarray(x, float) if not torch.is_tensor(x) else x, dtype=torch.float32, device=dev)


def _layer_dist(nx, ny, dev):
    """(nx*ny, nx*ny) Euclidean distances between the cells of a layer, cached per device."""
    key = (nx, ny, str(dev))
    if key not in _DIST:
        y, x = torch.meshgrid(torch.arange(ny, device=dev), torch.arange(nx, device=dev), indexing="ij")
        c = torch.stack([y.ravel(), x.ravel()], 1).float()
        _DIST[key] = torch.cdist(c, c)
    return _DIST[key]


def signed_distance(F, cut, dims, dev=None, chunk=16):
    """(N, n) fields -> (N, n) signed distance per layer to the boundary of {F >= cut}: + in the
    sand (F >= cut), - in the shale; exact Euclidean (the distance to the nearest cell of the other
    facies, as scipy's distance_transform_edt), on the GPU.  numpy in -> numpy out, torch -> torch."""
    as_np = not torch.is_tensor(F)
    dev = dev or (F.device if torch.is_tensor(F) else _device())
    nx, ny, nz = dims
    F = _T(F, dev)
    N = F.shape[0]
    S = (F >= cut).reshape(N * nz, ny * nx)  # one image per member and layer
    D = _layer_dist(nx, ny, dev)
    out = torch.empty(S.shape, device=dev)
    big = torch.tensor(float("inf"), device=dev)
    for i in range(0, len(S), chunk):
        s = S[i:i + chunk]
        # distance of every cell to the nearest cell of the other facies
        d_sh = torch.where(s[:, None, :], big, D[None]).amin(-1)  # to the nearest shale cell
        d_sa = torch.where(s[:, None, :], D[None], big).amin(-1)  # to the nearest sand cell
        o = torch.where(s, d_sh, -d_sa)
        o = torch.where(s.all(1, keepdim=True), torch.full_like(o, 5.0), o)
        o = torch.where((~s).all(1, keepdim=True), torch.full_like(o, -5.0), o)
        out[i:i + chunk] = o
    out = out.reshape(N, -1)
    return out.cpu().numpy().astype(float) if as_np else out


def narrow_band(phi, band=1.0):
    """1 on the boundary cells (|phi| <= band), 0 elsewhere (numpy or torch)."""
    if torch.is_tensor(phi):
        return (phi.abs() <= band).float()
    return (np.abs(phi) <= band).astype(float)


def recombine(F, phi, cut, fallback):
    """Per member: field facies (F >= cut: 1, else 0) against level-set facies (phi > 0: 1, else
    0); agree -> the field value, disagree -> the mean of that member's field in the level set's
    facies (``fallback`` = (shale mean, sand mean) when a member has no cell of a facies).  On the
    GPU.  Returns (recombined fields, fraction of cells that disagreed); numpy or torch as given."""
    as_np = not torch.is_tensor(F)
    dev = F.device if torch.is_tensor(F) else _device()
    F, phi = _T(F, dev), _T(phi, dev)
    vox, ls = F >= cut, phi > 0
    nsa, nsh = vox.sum(1, keepdim=True), (~vox).sum(1, keepdim=True)
    m_sand = torch.where(nsa > 0, (F * vox).sum(1, keepdim=True) / nsa.clamp(min=1), torch.full_like(nsa, fallback[1], dtype=F.dtype))
    m_shale = torch.where(nsh > 0, (F * ~vox).sum(1, keepdim=True) / nsh.clamp(min=1), torch.full_like(nsh, fallback[0], dtype=F.dtype))
    bad = vox != ls
    out = torch.where(bad, torch.where(ls, m_sand, m_shale), F)
    dis = float(bad.float().mean())
    return (out.cpu().numpy().astype(float) if as_np else out), dis


class Identity:
    """The ELS codec: the field is its own code."""
    def encode(self, M):
        return np.array(M, float)

    def decode(self, Z):
        return np.array(Z, float)


def keep_fraction(phi, frac, dims):
    """Shift each member's level set, layer by layer, so its sand fraction (phi > 0) equals
    ``frac`` (N, nz): the zero contour moves in or out uniformly.  Without it every update can
    grow the sand (the anomalies of a signed distance are smooth, and reinitialisation keeps what
    the update gained), so the channels widen into blobs; with it they keep the member's prior
    width.  torch in -> torch out."""
    nx, ny, nz = dims
    N, m = phi.shape[0], nx * ny
    if frac.shape[0] != N:  # e.g. an extra mean row: the ensemble's mean proportion
        frac = frac.mean(0, keepdim=True).expand(N, nz)
    L = phi.reshape(N, nz, m)
    s = L.sort(-1).values
    idx = ((1.0 - frac) * m).round().long().clamp(0, m - 1)  # cells above the threshold ~ frac m
    thr = s.gather(-1, idx[..., None])
    lo = s.gather(-1, (idx - 1).clamp(min=0)[..., None])
    return (L - 0.5 * (thr + lo)).reshape(N, -1)  # the threshold between two cells: none sits on 0


def facies_clean(M, cut, means, frac, dims, iters=1, dev=None):
    """Noise cleaning of grid-space fields after an ensemble update (no parameterisation): the
    update adds sampling noise (the ensemble's Gaussian anomalies) that smears channels into
    speckle and blobs.  Per member and layer: the sand cells are the top ``frac`` of the field
    (each member keeps its channel proportion, ``frac`` (N, nz)), a 3 x 3 majority filter
    (``iters`` passes) removes isolated cells, and a cell whose value now contradicts its facies
    takes that facies' mean (``means`` = (shale, sand)); the others keep their value.  On the GPU,
    numpy in -> numpy out."""
    dev = dev or _device()
    nx, ny, nz = dims
    X = _T(M, dev)
    N = X.shape[0]
    ind = (keep_fraction(X - cut, frac, dims) > 0).float().reshape(N * nz, 1, ny, nx)
    w = torch.ones(1, 1, 3, 3, device=dev)
    for _ in range(int(iters)):
        ind = (torch.nn.functional.conv2d(ind, w, padding=1) >= 5).float()
    ind = ind.reshape(N, -1) > 0
    sand_ok = X >= cut
    out = torch.where(ind, torch.where(sand_ok, X, torch.full_like(X, means[1])),
                      torch.where(~sand_ok, X, torch.full_like(X, means[0])))
    return out.cpu().numpy().astype(float)


def _sizes(Y, n, ra, rb):
    o = np.cumsum([0, ra, n, rb, n])
    return [Y[:, o[i]:o[i + 1]] for i in range(4)]


def fields(Y, n, ra, rb, codec_k, codec_p, cut_k, cut_p, means_k, means_p, bounds_k, bounds_p, dev=None, honour=None):
    """State -> (ln k, poro, disagreement fractions), on the GPU: decode the codes (the codecs of
    resopt.hm.param run in torch on the GPU), bound, recombine with the level sets."""
    dev = dev or _device()
    a, fk, b, fp = _sizes(Y, n, ra, rb)
    K = _T(codec_k.decode(a), dev).clamp(*bounds_k)
    P = _T(codec_p.decode(b), dev).clamp(*bounds_p)
    K, dk = recombine(K, _T(fk, dev), cut_k, means_k)
    P, dp = recombine(P, _T(fp, dev), cut_p, means_p)
    if honour is not None:  # the well voxels keep their well-log values (resopt.hm.honour)
        K, P = honour(K, P)
    return K.cpu().numpy().astype(float), P.cpu().numpy().astype(float), (dk, dp)


def levelset_post(dims, n, cut_k, cut_p, means_k, means_p, bounds_k, bounds_p=(0.02, 0.35), band=1.0,
                  loc_weights=None, log=None, codec_k=None, codec_p=None, ra=None, rb=None, dev=None, honour=None,
                  frac_k=None, frac_p=None):
    """The (sparse) ensemble level set as a hook on any ensemble method's update (``post(M_new,
    M_old)`` of resopt.hm.ensemble.history_match), on the GPU: the update times [loc, B(phi_k),
    loc, B(phi_poro)] (the narrow band from the members before the update), reinitialisation of
    the level sets, then the decoded fields recombined.  With an identity codec the recombined
    fields are written back into the state; with a code (DCT, PCA, ...) the codes are kept as
    updated (the recombination is part of the state -> field map, ``fields``)."""
    dev = dev or _device()
    codec_k, codec_p = codec_k or Identity(), codec_p or Identity()
    ra, rb = ra or n, rb or n
    ident_k, ident_p = isinstance(codec_k, Identity), isinstance(codec_p, Identity)
    lw = torch.ones(n, device=dev) if loc_weights is None else _T(loc_weights, dev)

    def post(Mn, Mo):
        Mn_t, Mo_t = _T(Mn, dev), _T(Mo, dev)
        N = Mo_t.shape[0]
        _a, fk0, _b, fp0 = _sizes(Mo_t, n, ra, rb)
        la = lw.expand(N, n) if ident_k else torch.ones(N, ra, device=dev)
        lb = lw.expand(N, n) if ident_p else torch.ones(N, rb, device=dev)
        c = torch.cat([la, narrow_band(fk0, band), lb, narrow_band(fp0, band)], 1)
        Y = Mo_t + (Mn_t - Mo_t) * c
        a, fk, b, fp = _sizes(Y, n, ra, rb)
        if frac_k is not None:  # the sand proportion of every member and layer kept at its prior value
            fk, fp = keep_fraction(fk, frac_k, dims), keep_fraction(fp, frac_p, dims)
        fk, fp = signed_distance(fk, 0.0, dims, dev), signed_distance(fp, 0.0, dims, dev)  # reinitialise
        a_np, b_np = a.cpu().numpy().astype(float), b.cpu().numpy().astype(float)
        K = _T(codec_k.decode(a_np), dev).clamp(*bounds_k)
        P = _T(codec_p.decode(b_np), dev).clamp(*bounds_p)
        K, dis_k = recombine(K, fk, cut_k, means_k)
        P, dis_p = recombine(P, fp, cut_p, means_p)
        if honour is not None:
            K, P = honour(K, P)
        Y = torch.cat([K if ident_k else a, fk, P if ident_p else b, fp], 1)
        if log:
            log(f"    level set: band cells per member {float(narrow_band(fk, band).sum(1).mean()):.0f}; field and "
                f"level-set facies disagree in {dis_k:.1%} (perm), {dis_p:.1%} (poro) of the cells -> facies mean")
        return Y.cpu().numpy().astype(float)
    return post


def ensemble_level_set(K0, P0, forward, d_obs, Cd, dims, cut_k, cut_p, means_k, means_p, bounds_k,
                       bounds_p=(0.02, 0.35), method="ESMDA", n_assim=4, max_iter=8, band=1.0,
                       inflation=("none", 0.0), seed=0, log=print, loc_weights=None, ies2=None,
                       codec_k=None, codec_p=None, dev=None, honour=None, keep_frac=True, frac_scale=1.0):
    """ELS (identity codecs: the original ensemble level set, every cell in Y) or SELE (``codec_k``
    / ``codec_p`` fitted parameterisations of resopt.hm.param with ``encode`` / ``decode`` -- DCT,
    PCA, K-SVD + OMP, AE, VCAE -- only to reduce the dimension of Y) with any assimilation method
    of resopt.hm.ensemble on Y = [a, phi_k, b, phi_poro]; the level-set work on the GPU.
    ``forward(K, P) -> G`` (N, n_d); ``means_*`` = (shale, sand) library means (fallback).
    Returns (K, P, history of the mean misfit, the HMResult)."""
    from resopt.hm.ensemble import history_match
    dev = dev or _device()
    N, n = K0.shape
    codec_k, codec_p = codec_k or Identity(), codec_p or Identity()
    if honour is not None:  # the initial ensemble honours the well logs too
        K0, P0 = honour(K0, P0)
    a0, b0 = codec_k.encode(K0), codec_p.encode(P0)
    ra, rb = a0.shape[1], b0.shape[1]
    Y0 = np.hstack([a0, signed_distance(K0, cut_k, dims, dev), b0, signed_distance(P0, cut_p, dims, dev)])
    fr_k = fr_p = None
    if keep_frac:  # each member's sand fraction per layer, from its prior field
        nx, ny, nz = dims
        # frac_scale < 1 narrows the channels (a tunable channel-size parameter)
        fr_k = ((_T(K0, dev) >= cut_k).reshape(N, nz, nx * ny).float().mean(-1) * frac_scale).clamp(0.0, 1.0)
        fr_p = ((_T(P0, dev) >= cut_p).reshape(N, nz, nx * ny).float().mean(-1) * frac_scale).clamp(0.0, 1.0)
        log(f"  level set: sand fraction kept per member and layer (prior mean {float(fr_k.mean()):.3f} perm, "
            f"{float(fr_p.mean()):.3f} poro)")
    post = levelset_post(dims, n, cut_k, cut_p, means_k, means_p, bounds_k, bounds_p, band, loc_weights, log,
                         codec_k, codec_p, ra, rb, dev, honour, fr_k, fr_p)
    fmap = lambda Y: fields(Y, n, ra, rb, codec_k, codec_p, cut_k, cut_p, means_k, means_p, bounds_k, bounds_p, dev,
                            honour)[:2]
    name = "ELS" if isinstance(codec_k, Identity) else "SELE"
    log(f"  {name} ({method}): state [a {ra}, phi_k {n}, b {rb}, phi_poro {n}] on {dev}")

    def cb(it, msg, M, G):
        log(f"  {name} ({method}): {msg}")
    res = history_match(Y0, lambda Y: forward(*fmap(Y)), d_obs, Cd, method=method,
                        n_assim=n_assim, max_iter=max_iter, inflation=inflation, kalman="norne", seed=seed,
                        callback=cb, ies2=ies2, post=post)
    K, P = fmap(res.ensembles[-1])
    return K, P, res.misfit_mean, res
