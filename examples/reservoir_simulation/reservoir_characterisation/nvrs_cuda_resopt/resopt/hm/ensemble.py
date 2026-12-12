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

"""Ensemble history matching: alpha-REKI and ES-MDA (same update, different alpha rule).

    m_j <- m_j + C_md (C_dd + alpha C_d)^{-1} (d_obs + sqrt(alpha) C_d^{1/2} xi_j - g(m_j))

alpha-REKI (Iglesias & Yang 2021):
    1/alpha_i = min( max(n_d/(2 Phi_bar), sqrt(n_d/(2 Var Phi))), 1 - t_i ),  t_i = sum_{l<i} 1/alpha_l,
    stopping when t reaches 1 (the last step is cut so the sum is exactly 1).
    Note: norne/README.md section 4.2 prints alpha = min(n_d/(2 Phi_bar), rho alpha), which is the
    reciprocal; the logged alphas there (65 -> 11 as misfit falls) follow the correct rule.
ES-MDA (Emerick & Reynolds 2013): alpha_i = N_a for all N_a steps (sum 1/alpha = 1).

The update is solved in ensemble space with an SVD of the scaled data anomalies,
so n_d may be large.  Localisation multiplies the Kalman gain by a taper: Gaspari-Cohn on
the distance from a grid cell to the observed well (``distance_taper``; grid-space parameters),
or adaptive correlation-based (Luo & Bhakta 2020; ``adaptive_taper``; any parameter space,
latent included), recomputed every iteration.  Inflation against ensemble collapse: relaxation
to prior spread (RTPS, Whitaker & Hamill 2012) or multiplicative, after every update.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


# ---- linear algebra on the GPU (the Ada, resopt.hm.param._device), float64; numpy in and out so
# the methods keep their numpy bookkeeping (user, 2026-12-04: the HM runs on the GPU)
def _dev():
    from resopt.hm.param import _device
    return _device()


def _g(x):
    import torch
    return torch.as_tensor(np.asarray(x, float), dtype=torch.float64, device=_dev())


def _svd(A, full_matrices=False):
    import torch
    U, s, Vt = torch.linalg.svd(_g(A), full_matrices=full_matrices)
    return U.cpu().numpy(), s.cpu().numpy(), Vt.cpu().numpy()


def _solve(A, B):
    import torch
    return torch.linalg.solve(_g(A), _g(B)).cpu().numpy()


def _mm(*mats):
    """Chained matrix product on the GPU."""
    out = _g(mats[0])
    for m_ in mats[1:]:
        out = out @ _g(m_)
    return out.cpu().numpy()


def gaspari_cohn(r):
    r = np.abs(r)
    out = np.zeros_like(r, float)
    a = r <= 1
    b = (r > 1) & (r < 2)
    ra = r[a]
    out[a] = -0.25 * ra**5 + 0.5 * ra**4 + 0.625 * ra**3 - 5 / 3 * ra**2 + 1
    rb = r[b]
    out[b] = rb**5 / 12 - 0.5 * rb**4 + 0.625 * rb**3 + 5 / 3 * rb**2 - 5 * rb + 4 - 2 / (3 * rb)
    return out


def distance_taper(cell_xy: np.ndarray, data_xy: np.ndarray, length: float) -> np.ndarray:
    """(n_m, n_d) Gaspari-Cohn taper on the horizontal distance between each parameter's
    cell (n_m, 2) and each datum's well (n_d, 2), support 2 x ``length`` (cells)."""
    d = np.sqrt(((cell_xy[:, None, :] - data_xy[None, :, :]) ** 2).sum(-1))
    return gaspari_cohn(d / max(length, 1e-9)).astype(np.float32)


def adaptive_taper(kappa: float = 2.0):
    """Correlation-based localisation (Luo & Bhakta 2020): the taper is a smooth function of
    |corr(m_i, d_j)| over the ensemble, 0 below the sampling-noise level lambda =
    kappa / sqrt(N) (a correlation that small is not distinguishable from noise with N
    members) rising to 1 at |corr| = 1 (Gaspari-Cohn in 2 (1 - |rho|) / (1 - lambda)).
    Returns ``taper(M, G, Cd) -> (n_m, n_d)``, recomputed from the current ensemble."""
    def taper(M, G, Cd):
        N = M.shape[0]
        lam = min(kappa / np.sqrt(max(N - 1, 1)), 0.95)
        A = M - M.mean(0)
        B = G - G.mean(0)
        sa = np.sqrt((A ** 2).sum(0)) + 1e-12
        sb = np.sqrt((B ** 2).sum(0)) + 1e-12
        rho = _mm(A.T, B) / sa[:, None] / sb[None, :]
        return gaspari_cohn(2.0 * (1.0 - np.abs(rho)) / (1.0 - lam)).astype(np.float32)
    return taper


def inflate(M_new, M_old, kind="rtps", factor=0.5):
    """Inflation after an update: ``rtps`` (relaxation to prior spread): each parameter's
    posterior spread is pulled back to (1 - f) sigma_post + f sigma_prior; ``multiplicative``:
    the anomalies are scaled by ``factor`` (> 1).  The ensemble mean is kept."""
    if kind in (None, "none") or factor in (None, 0):
        return M_new
    mu = M_new.mean(0)
    A = M_new - mu
    if kind == "multiplicative":
        return mu + A * float(factor)
    sa = A.std(0) + 1e-12
    sb = M_old.std(0)
    return mu + A * ((1 - factor) * sa + factor * sb)[None] / sa[None]


# ---- Norne's own Kalman update (norne/src/inverse): Get_Kalman_Gain_EKI (truncated SVD at 99.99 %
# of the singular-value energy, pinvmatt / compute_tol), Get_Kalman_Gain_ESMDA (ensemble-space
# Cholesky solve), compute_rowwise_scaling and the well-distance Gaspari-Cohn Localisation.  Taken
# verbatim from the Norne files (only these functions are compiled; the modules themselves pull
# hydra, gstools and Norne's utils).
_NORNE = {}


def norne_inverse():
    if _NORNE:
        return _NORNE
    import ast
    import logging
    from pathlib import Path

    import scipy.ndimage as spndmo
    import torch
    inv = Path(__file__).resolve().parents[3] / "norne" / "src" / "inverse"
    ns = {"np": np, "torch": torch, "spndmo": spndmo, "logger": logging.getLogger("norne.inverse")}
    for fname, keep in (("inversion_operation_misc.py", {"Get_Kalman_Gain_EKI", "Get_Kalman_Gain_ESMDA",
                                                         "pinvmatt", "compute_tol", "Localisation"}),
                        ("history_matching.py", {"compute_rowwise_scaling"})):
        src = (inv / fname).read_text(encoding="utf-8")
        body = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in keep]
        if {n.name for n in body} != keep:
            raise RuntimeError(f"Norne functions {keep - {n.name for n in body}} not found in {inv / fname}")
        exec(compile(ast.Module(body=body, type_ignores=[]), str(inv / fname), "exec"), ns)
    _NORNE.update(ns)
    return _NORNE


def norne_data_setup(d_obs, N, noise_level=0.05, seed=12345, threshold=1e-4, mask=True):
    """Norne's data setup for every ensemble method, copied: history_matching.get_keep_mask (keep the data
    > 1e-4), compute_rowwise_scaling of the kept data, ensemble_generation's C_d (variance
    noise_level x scaled datum for 0 < scaled <= 1e10, else 1) and its perturbations (CPU torch
    generator seeded with cfg.custom.seed = 12345, z (N, n_d) standard normal).  Returns
    (keep (n_d,) bool, scale (n_kept,) -- Norne's row scaling, the data and predictions are
    multiplied by it -- Cd (n_kept,) Norne's C_d of the scaled data, pert_unit (n_kept, N)).
    ``mask=False`` keeps every datum (EnKF's time windows need the whole layout)."""
    import torch
    nn_ = norne_inverse()
    d = np.asarray(d_obs, float).ravel()
    keep = d > threshold if mask else np.ones(d.size, bool)
    sc = nn_["compute_rowwise_scaling"](d[keep].reshape(-1, 1))[:, 0]
    ds = d[keep] * sc
    var_s = np.where((ds > 0) & (ds <= 1e10), noise_level * ds, 1.0)
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    z = torch.randn(N, int(keep.sum()), generator=g).numpy().astype(float)
    return keep, sc, var_s, z.T


class _Rank0:
    rank = 0


def norne_localisation(dims, wells_ij, c=10.0):
    """Norne's Localisation: per-cell Gaspari-Cohn weight on the distance (cells) to the nearest
    well, support 2c; ``wells_ij`` 1-based (I, J).  Returns (n_cells,) in natural order."""
    nx, ny, nz = dims
    w = [(int(i) - 1, int(j) - 1) for i, j in wells_ij]
    return norne_inverse()["Localisation"](c, nx, ny, nz, 1, [], w, [])[:, 0]


def _norne_update(M, G, d_obs, Cd, alpha, method, pert_unit, loc_w=None):
    """Norne's update on the ensemble M (N, n_m) from predictions G (N, n_d): rows scaled as
    Norne (compute_rowwise_scaling of the observed data; C_d scaled the same way), perturbations
    fixed for the run (``pert_unit`` (n_d, N) standard normal), EKI gain for aREKI, ESMDA gain
    for ES-MDA; with ``loc_w`` the update is multiplied cell by cell (Norne: upd * locmat)."""
    import torch
    nn_ = norne_inverse()
    N = M.shape[0]
    sc = nn_["compute_rowwise_scaling"](np.asarray(d_obs, float).reshape(-1, 1))  # (n_d, 1)
    D = np.asarray(d_obs, float).reshape(-1, 1) * sc
    S = G.T * sc
    cd = np.asarray(Cd, float) * sc[:, 0] ** 2
    pert = pert_unit * np.sqrt(cd)[:, None]
    from resopt.hm.param import _device
    dev = _device()  # the GPU named by RESOPT_GPU_NAME (Ada); "cuda" alone is the A6000 under PCI order
    fn = nn_["Get_Kalman_Gain_EKI"] if method == "AREKI" else nn_["Get_Kalman_Gain_ESMDA"]
    upd = fn(M.T, S, np.diag(cd), float(alpha), dev, pert, D, N, _Rank0())
    upd = upd.detach().cpu().numpy().astype(float)  # (n_m, N)
    if loc_w is not None:
        upd = upd * np.asarray(loc_w, float)[:, None]
    return M + upd.T


@dataclass
class HMResult:
    ensembles: list[np.ndarray]
    predictions: list[np.ndarray]
    alphas: list[float]
    misfit_mean: list[float]
    misfit_best: list[float]
    log: list[str] = field(default_factory=list)


def _update(M, G, d_obs, Cd, alpha, rng, taper=None):
    N = M.shape[0]
    dM = (M - M.mean(0)) / np.sqrt(N - 1)
    dG = (G - G.mean(0)) / np.sqrt(N - 1)
    sd = np.sqrt(Cd)
    S = dG / sd  # scaled anomalies (N, n_d)
    U, s, Vt = _svd(S.T)  # n_d x N
    keep = s > 1e-10 * s.max()
    U, s = U[:, keep], s[keep]
    E = rng.standard_normal(G.shape) * np.sqrt(alpha) * sd
    R = (d_obs + E - G) / sd  # (N, n_d) scaled innovations
    # (S^T S + alpha I)^{-1} R^T via the SVD of S^T
    W = _mm(U, np.diag(1.0 / (s**2 + alpha)), U.T, R.T)  # (n_d, N)
    if callable(taper):  # adaptive localisation: from the current ensemble
        taper = taper(M, G, Cd)
    if taper is None:
        return M + _mm(dM.T, S, W).T
    # with a taper the gain no longer annihilates the complement of the ensemble subspace, so the
    # full inverse is needed: (S^T S + alpha I)^-1 = U (s^2 + alpha)^-1 U^T + (I - U U^T) / alpha
    W = W + (R.T - _mm(U, U.T, R.T)) / alpha
    K = _mm(dM.T, S)  # (n_m, n_d) un-normalised gain numerator
    K = K * taper
    return M + _mm(K, W).T


# METHODS = ("aREKI", "EKI", "ESMDA", "EnKF", "EnRML", "IES", "IES2")
# METHODS = ("aREKI", "ESMDA", "EnKF", "EnRML", "IES", "IES2")
# METHODS = ("aREKI", "ESMDA", "EnRML", "IES", "IES2")
METHODS = ("aREKI", "ESMDA", "EnRML", "IES2")  # EKI, EnKF, IES removed (user 2026-12-12); code paths stay


def history_match(prior: np.ndarray, forward: Callable[[np.ndarray], np.ndarray], d_obs, Cd_diag,
                  method="aREKI", n_assim=4, max_iter=20, rho=0.9, taper=None,
                  bounds: tuple[np.ndarray, np.ndarray] | None = None, seed=0,
                  callback=None, n_times=None, step=0.6, inflation=("rtps", 0.5),
                  kalman="norne", loc_weights=None, ies2=None, post=None, pert_unit=None,
                  enkf_one_forward=False) -> HMResult:
    """``forward(M) -> G`` maps an (N, n_m) ensemble to (N, n_d) predictions (batched,
    so it can fan out over GPUs).  Returns the ensemble at every iteration.

    method:
      aREKI  adaptive regularising ensemble Kalman inversion (Iglesias & Yang 2021)
      ESMDA  ensemble smoother with multiple data assimilation (Emerick & Reynolds 2013)
      EnKF   sequential: the data are assimilated in ``n_assim`` time windows, oldest first;
             the parameters are updated after each window and the model rerun from t=0
             (``n_times``: the number of report times when the data vector is
             [quantity 1 over time, quantity 2 over time, ...])
      EnRML  Levenberg-Marquardt ensemble randomised maximum likelihood (Chen & Oliver 2013)
      IES    iterative ensemble smoother, ensemble-subspace form (Evensen et al. 2019)
      IES2   iES version 2: Luo et al. (2015) iterative ensemble smoother, Levenberg-Marquardt
             form with TSVD and an inner lambda search (X. Luo's reference iES.m); ``ies2`` dict
             overrides its settings (beta, max_outer, max_inner, init_lambda, lambda_reduction,
             lambda_increment, tsvd_cut, min_rn_change)

    ``post(M_new, M_old) -> M``: applied to every proposed ensemble right after the method's update
    (before the bounds), e.g. the ensemble level set's narrow-band mask and facies recombination
    (resopt.hm.ensemble_levelset).
    """
    if post is None:
        def post(Mn, Mo):
            return Mn
    m = method.upper()
    infl = inflation or ("none", 0)
    if m == "ENKF":  # EnKF dropped as a method (user 2026-12-12); its code below is kept, never reached
        raise ValueError(f"EnKF is no longer a method: one of {', '.join(METHODS)}")
        return _enkf(prior, forward, d_obs, Cd_diag, n_assim, n_times, taper, bounds, seed, callback, infl, post,
                     one_forward=enkf_one_forward)
    if m == "ENRML":
        return _enrml(prior, forward, d_obs, Cd_diag, max_iter, bounds, seed, callback, infl=infl, post=post, pert=pert_unit)
    if m == "IES":  # IES dropped as a method (user 2026-12-12); its code below is kept, never reached
        raise ValueError(f"IES is no longer a method: one of {', '.join(METHODS)}")
        return _ies(prior, forward, d_obs, Cd_diag, max_iter, step, bounds, seed, callback, post=post, pert=pert_unit)
    if m == "IES2":
        return _ies2(prior, forward, d_obs, Cd_diag, bounds, seed, callback, post=post, pert_unit=pert_unit, **(ies2 or {}))
    if m not in ("AREKI", "ESMDA", "EKI"):
        raise ValueError(f"unknown ensemble method {method}: one of {', '.join(METHODS)}")
    rng = np.random.default_rng(seed)
    d_obs = np.asarray(d_obs, float)
    Cd = np.asarray(Cd_diag, float)
    nd = d_obs.size
    M = np.array(prior, float)
    res = HMResult([M.copy()], [], [], [], [])
    alpha_prev, inv_sum = np.inf, 0.0
    iters = n_assim if method.upper() == "ESMDA" else max_iter
    # Norne draws the data perturbations once for the whole run (ensemble_generation.py)
    if pert_unit is None:  # (Study passes Norne's own draw, norne_data_setup)
        pert_unit = np.random.default_rng(seed).standard_normal((nd, M.shape[0]))
    for it in range(iters):
        G = forward(M)
        res.predictions.append(G)
        phi = 0.5 * np.sum((G - d_obs) ** 2 / Cd, axis=1)
        res.misfit_mean.append(float(phi.mean()))
        res.misfit_best.append(float(phi.min()))
        if method.upper() == "ESMDA":
            alpha = float(n_assim)
        elif m == "EKI":
            # EKI (Iglesias, Law & Stuart 2013): the full-data update (alpha = 1) every iteration,
            # max_iter iterations, no annealing (the EKI gain, as aREKI)
            alpha = 1.0
        else:
            # Iglesias & Yang (2021):
            #   1/alpha = min( max(n_d/(2 mean Phi), sqrt(n_d/(2 var Phi))), 1 - t )
            # so alpha grows with the misfit (cautious steps far from the data).
            if kalman == "norne":
                # Norne's history_matching.py exactly: yyy = 0.5 (D - S)^T C_d^-1 (D - S) (N x N),
                # the row means (member i against every member j: 0.5 (d - g_i)^T C_d^-1 (d - g_mean)),
                # their mean and unbiased variance; on the GPU
                import torch
                from resopt.hm.param import _device
                E = torch.as_tensor((d_obs - G) / np.sqrt(Cd), dtype=torch.float64, device=_device())
                yyy = torch.nan_to_num((0.5 * (E @ E.T)).mean(1), nan=0.0)
                a_star, a_star2 = float(yyy.mean()), float(yyy.var())
                inv = max(nd / (2 * a_star), np.sqrt(nd / (2 * a_star2 + 1e-300)))
            else:
                inv = max(nd / (2 * phi.mean()), np.sqrt(nd / (2 * phi.var() + 1e-300)))
            inv = min(inv, 1 - inv_sum)
            alpha = 1 / inv
        inv_sum += 1 / alpha
        alpha_prev = alpha
        if kalman == "norne":
            M_new = _norne_update(M, G, d_obs, Cd, alpha, "AREKI" if m == "EKI" else m, pert_unit, loc_weights)
        else:
            M_new = _update(M, G, d_obs, Cd, alpha, rng, taper)
        M = post(inflate(M_new, M, *infl), M)
        if bounds is not None:
            M = np.clip(M, bounds[0], bounds[1])
        res.ensembles.append(M.copy())
        res.alphas.append(alpha)
        msg = f"iter {it}: alpha={alpha:.3g}  sum 1/alpha={inv_sum:.3f}  mean misfit={phi.mean():.4g}"
        res.log.append(msg)
        if callback:
            callback(it, msg, M, G)
        if inv_sum >= 1 - 1e-12 and m != "EKI":
            break
    G = forward(M)
    res.predictions.append(G)
    phi = 0.5 * np.sum((G - d_obs) ** 2 / Cd, axis=1)
    res.misfit_mean.append(float(phi.mean()))
    res.misfit_best.append(float(phi.min()))
    return res


def _record(res, G, d_obs, Cd):
    phi = 0.5 * np.sum((G - d_obs) ** 2 / Cd, axis=1)
    res.predictions.append(G)
    res.misfit_mean.append(float(phi.mean()))
    res.misfit_best.append(float(phi.min()))
    return phi


def _enkf(prior, forward, d_obs, Cd_diag, n_windows, n_times, taper, bounds, seed, callback, infl=("none", 0),
          post=lambda Mn, Mo: Mn, one_forward=False):
    """EnKF over assimilation windows of report steps.  one_forward: the augmented-state EnKF, one
    forward of the prior, then each window updates the parameters and the predicted data together,
    y = [m, g] (the later windows' predictions come from the update, not a new forward)."""
    if one_forward:
        return _enkf_one_forward(prior, forward, d_obs, Cd_diag, n_windows, n_times, bounds, seed, callback,
                                 infl, post)
    rng = np.random.default_rng(seed)
    d_obs, Cd = np.asarray(d_obs, float), np.asarray(Cd_diag, float)
    nd = d_obs.size
    M = np.array(prior, float)
    res = HMResult([M.copy()], [], [], [], [])
    if n_times is not None and np.ndim(n_times) == 1 and np.size(n_times) == nd:
        t_of = np.unique(np.asarray(n_times), return_inverse=True)[1]  # each datum's report step, ranked 0..T-1
    else:
        t_of = np.arange(nd) % n_times if n_times else np.arange(nd)
    T = int(t_of.max()) + 1
    edges = np.linspace(0, T, max(1, min(n_windows, T)) + 1).astype(int)
    for w in range(len(edges) - 1):
        G = forward(M)
        phi = _record(res, G, d_obs, Cd)
        sel = (t_of >= edges[w]) & (t_of < edges[w + 1])
        tp = taper if (taper is None or callable(taper)) else taper[:, sel]
        M = post(inflate(_update(M, G[:, sel], d_obs[sel], Cd[sel], 1.0, rng, tp), M, *infl), M)
        if bounds is not None:
            M = np.clip(M, bounds[0], bounds[1])
        res.ensembles.append(M.copy())
        res.alphas.append(1.0)
        msg = f"window {w}: report steps {edges[w]}-{edges[w + 1] - 1}, {sel.sum()} data  mean misfit={phi.mean():.4g}"
        res.log.append(msg)
        if callback:
            callback(w, msg, M, G)
    _record(res, forward(M), d_obs, Cd)
    return res


def _enkf_one_forward(prior, forward, d_obs, Cd_diag, n_windows, n_times, bounds, seed, callback,
                      infl=("none", 0), post=lambda Mn, Mo: Mn):
    """Augmented-state EnKF: G = g(M) once; for each window w the Kalman update of y = [M, G] on
    that window's data d_w (gain from cov(y, g_w)), so M and every later prediction move together.
    The localisation / bounds (post, clip) act on M only; the predictions are not re-simulated."""
    rng = np.random.default_rng(seed)
    d_obs, Cd = np.asarray(d_obs, float), np.asarray(Cd_diag, float)
    nd = d_obs.size
    M = np.array(prior, float)
    n_m = M.shape[1]
    res = HMResult([M.copy()], [], [], [], [])
    if n_times is not None and np.ndim(n_times) == 1 and np.size(n_times) == nd:
        t_of = np.unique(np.asarray(n_times), return_inverse=True)[1]
    else:
        t_of = np.arange(nd) % n_times if n_times else np.arange(nd)
    T = int(t_of.max()) + 1
    edges = np.linspace(0, T, max(1, min(n_windows, T)) + 1).astype(int)
    G = np.asarray(forward(M), float)  # the only forward
    phi = _record(res, G, d_obs, Cd)
    for w in range(len(edges) - 1):
        sel = (t_of >= edges[w]) & (t_of < edges[w + 1])
        Y = np.hstack([M, G])
        Yn = inflate(_update(Y, G[:, sel], d_obs[sel], Cd[sel], 1.0, rng, None), Y, *infl)  # on all of u
        Mn = post(Yn[:, :n_m], M)
        if bounds is not None:
            Mn = np.clip(Mn, bounds[0], bounds[1])
        M, G = Mn, Yn[:, n_m:]
        # res.ensembles.append(M.copy())  (one 360 MB copy per time step on Norne: 200 steps ran the
        # host out of memory, 2026-12-12); only the latest ensemble is kept
        res.ensembles[-1:] = [M.copy()] if len(res.ensembles) > 1 else res.ensembles + [M.copy()]
        res.alphas.append(1.0)
        phi = _record(res, G, d_obs, Cd)  # the updated predictions (no forward)
        msg = (f"window {w}: report steps {edges[w]}-{edges[w + 1] - 1}, {sel.sum()} data, mean misfit of the "
               f"updated predictions={phi.mean():.4g}")
        res.log.append(msg)
        if callback:
            callback(w, msg, M, G)
    return res


def _enrml(prior, forward, d_obs, Cd_diag, max_iter, bounds, seed, callback, lam0=None, infl=("none", 0),
           post=lambda Mn, Mo: Mn, pert=None):
    """Approximate LM-EnRML: m_j <- m_j - dM dG^T ((1+lam) Cd + dG dG^T)^-1 (g_j - d_j);
    lam is divided by 10 when the mean objective falls, else multiplied by 10 (step rejected)."""
    rng = np.random.default_rng(seed)
    d_obs, Cd = np.asarray(d_obs, float), np.asarray(Cd_diag, float)
    sd = np.sqrt(Cd)
    M = np.array(prior, float)
    N = M.shape[0]
    D = d_obs + (rng.standard_normal((N, d_obs.size)) if pert is None else np.asarray(pert).T) * sd  # Norne's draw if given
    res = HMResult([M.copy()], [], [], [], [])
    G = forward(M)
    _record(res, G, d_obs, Cd)

    def obj(G):
        return float(np.mean(0.5 * np.sum((G - D) ** 2 / Cd, axis=1)))
    f = obj(G)
    lam = lam0 if lam0 is not None else 10.0 ** np.floor(np.log10(max(f / d_obs.size, 1.0)))
    for it in range(max_iter):
        dM = (M - M.mean(0)) / np.sqrt(N - 1)
        S = (G - G.mean(0)) / np.sqrt(N - 1) / sd  # (N, n_d) scaled sensitivity anomalies
        U, s, Vt = _svd(S)
        R = (G - D) / sd
        # rows: S^T((1+lam) I + S S^T)^-1 r in the scaled data space, via the SVD of S
        Wc = _mm(R, Vt.T) * (s / (1 + lam + s ** 2))  # (N, r)
        Mn = post(inflate(M - _mm(Wc, U.T, dM), M, *infl), M)
        if bounds is not None:
            Mn = np.clip(Mn, bounds[0], bounds[1])
        Gn = forward(Mn)
        fn = obj(Gn)
        if fn < f:
            M, G, f, lam = Mn, Gn, fn, lam / 10
            phi = _record(res, G, d_obs, Cd)
            res.ensembles.append(M.copy())
            msg = f"iter {it}: accepted, lambda={lam:.3g}  mean misfit={phi.mean():.4g}"
        else:
            lam *= 10
            msg = f"iter {it}: rejected, lambda -> {lam:.3g}"
        res.alphas.append(lam)
        res.log.append(msg)
        if callback:
            callback(it, msg, M, G)
        if lam > 1e8:
            break
    return res


def _ies(prior, forward, d_obs, Cd_diag, max_iter, gamma, bounds, seed, callback, post=lambda Mn, Mo: Mn, pert=None):
    """Subspace IES (Evensen, Raanes, Stordal & Hove 2019), diagonal C_D:
    X_i = X_0 + A_0 W_i,  W_{i+1} = W_i - gamma (W_i - S^T (S S^T + C_D)^-1 H),
    S = Y Omega^-1, Omega = I + W Pi, H = S W + D - G."""
    rng = np.random.default_rng(seed)
    d_obs, Cd = np.asarray(d_obs, float), np.asarray(Cd_diag, float)
    sd = np.sqrt(Cd)[:, None]
    X0 = np.array(prior, float).T  # (n_m, N)
    N = X0.shape[1]
    Pi = (np.eye(N) - 1.0 / N) / np.sqrt(N - 1)
    A0 = _mm(X0, Pi)
    D = d_obs[:, None] + (rng.standard_normal((d_obs.size, N)) if pert is None else np.asarray(pert)) * sd  # Norne's draw if given
    W = np.zeros((N, N))
    res = HMResult([X0.T.copy()], [], [], [], [])
    X = X0
    for it in range(max_iter):
        G = forward(X.T).T  # (n_d, N)
        phi = _record(res, G.T, d_obs, Cd)
        Y = _mm(G, Pi)
        Om = np.eye(N) + _mm(W, Pi)
        S = _solve(Om.T, Y.T).T  # S Omega = Y
        Ss = S / sd
        Hs = (_mm(S, W) + D - G) / sd
        W = W - gamma * (W - _solve(_mm(Ss.T, Ss) + np.eye(N), _mm(Ss.T, Hs)))
        X = post((X0 + _mm(A0, W)).T, X.T).T
        if bounds is not None:
            X = np.clip(X.T, bounds[0], bounds[1]).T
        res.ensembles.append(X.T.copy())
        res.alphas.append(gamma)
        msg = f"iter {it}: mean misfit={phi.mean():.4g}"
        res.log.append(msg)
        if callback:
            callback(it, msg, X.T, G.T)
    _record(res, forward(X.T), d_obs, Cd)
    return res


def _ies2(prior, forward, d_obs, Cd_diag, bounds, seed, callback, pert_unit=None, beta=0.0, max_outer=20, max_inner=5,
          init_lambda=1.0, lambda_reduction=0.9, lambda_increment=2.0, tsvd_cut=0.99, min_rn_change=1.0,
          post=lambda Mn, Mo: Mn, max_steps=None):
    """iES version 2: the iterative ensemble smoother of Luo, Stordal, Lorentzen & Naevdal (2015,
    SPE J., SPE-176023-PA) in the Levenberg-Marquardt form of Chen & Oliver (2013), following
    X. Luo's reference iES.m (github.com/lanhill/Iterative-Ensemble-Smoother):
      - data and predictions normalised by the observation-error std; perturbed data drawn once;
      - the ensemble mean is run as an extra member; dM, dD are deviations from it;
      - K = dM Vd diag(w / (w^2 + a)) Ud^T on the TSVD of dD (tsvd_cut of the singular-value sum),
        a = lambda sum(w^2) / p;  m_j <- m_j - K (g_j - d_j);
      - inner loop: a step that raises the mean objective is rejected and lambda *= increment
        (up to max_inner tries); an accepted step makes lambda *= reduction;
      - stop at max_outer, mean objective <= beta^2 n_d, or a relative drop < min_rn_change %.
    Objective per member: sum((g_j - d_obs)^2 / sd^2) (funcGetDataMismatch)."""
    rng = np.random.default_rng(seed)
    d_obs, Cd = np.asarray(d_obs, float), np.asarray(Cd_diag, float)
    sd = np.sqrt(Cd)
    nd = d_obs.size
    meas = d_obs / sd
    X = np.array(prior, float)  # (N, n_m)
    N = X.shape[0]
    pert = meas[None] + (rng.standard_normal((N, nd)) if pert_unit is None else np.asarray(pert_unit).T)  # normalised perturbed data, (N, n_d)

    def aug(Xe):
        return np.vstack([Xe, Xe.mean(0, keepdims=True)])

    def run(Xa):
        return forward(Xa) / sd  # (N+1, n_d) normalised

    def mismatch(Gn):
        r = np.sum((Gn[:N] - meas) ** 2, axis=1)
        return float(r.mean()), float(r.std(ddof=1))

    res = HMResult([X.copy()], [], [], [], [])
    Xa = aug(X)
    Gn = run(Xa)
    _record(res, Gn[:N] * sd, d_obs, Cd)
    obj, obj_std = mismatch(Gn)
    threshold = beta ** 2 * nd
    lam = init_lambda
    it = 0
    if callback:
        callback(0, f"iES2 start: obj={obj:.5g}  objStd={obj_std:.5g}  objThreshold={threshold:.5g}", X, Gn[:N] * sd)
    # max_steps: a cap on the trial steps (each one forward of the ensemble), accepted or rejected,
    # so iES2 costs the same number of forwards as the other entrants (None: no cap, as iES.m)
    n_steps = 0
    _room = lambda: max_steps is None or n_steps < int(max_steps)  # noqa: E731
    while it < max_outer and obj > threshold and _room():
        dM = Xa[:N] - Xa[N]  # (N, n_m)
        dD = Gn[:N] - Gn[N]  # (N, n_d)
        U, w, Vt = _svd(dD.T)  # dD^T = U diag(w) Vt
        p = int(np.searchsorted(np.cumsum(w) / w.sum(), tsvd_cut, side="right")) + 1
        p = min(p, w.size)
        U, w, Vt = U[:, :p], w[:p], Vt[:p]
        small_change = False
        inner = 1
        while inner < max_inner and _room():
            n_steps += 1
            a = lam * np.sum(w ** 2) / p
            # rows: (g_j - d_j)^T U diag(w/(w^2+a)) Vt dM  ==  (K (g_j - d_j))^T
            step = _mm(_mm(Gn[:N] - pert, U) * (w / (w ** 2 + a)), Vt, dM)
            Xn = post(Xa[:N] - step, Xa[:N])
            if bounds is not None:
                Xn = np.clip(Xn, bounds[0], bounds[1])
            Xan = aug(Xn)
            change = float(np.sqrt(np.mean((Xan[N] - Xa[N]) ** 2)))
            Gnn = run(Xan)
            obj_new, obj_std_new = mismatch(Gnn)
            if obj_new > obj:
                lam *= lambda_increment
                msg = (f"iter {it} inner {inner}: rejected (obj {obj_new:.5g} > {obj:.5g}), "
                       f"lambda -> {lam:.3g}, mean change {change:.3g}")
                inner += 1
            else:
                lam *= lambda_reduction
                small_change = abs(obj_new - obj) / abs(obj) * 100 < min_rn_change
                msg = (f"iter {it}: accepted, obj {obj:.5g} -> {obj_new:.5g} (objStd {obj_std_new:.5g}), "
                       f"TSVD {p}/{N}, lambda -> {lam:.3g}, mean change {change:.3g}")
                Xa, Gn, obj, obj_std = Xan, Gnn, obj_new, obj_std_new
                X = Xa[:N]
                _record(res, Gn[:N] * sd, d_obs, Cd)
                res.ensembles.append(X.copy())
            res.alphas.append(lam)
            res.log.append(msg)
            if callback:
                callback(it, msg, X, Gn[:N] * sd)
            if obj_new <= obj:
                break
        if inner >= max_inner:
            lam = max(lam * lambda_increment, init_lambda)
            msg = f"iter {it}: terminating inner iterations (inner >= {max_inner}), lambda -> {lam:.3g}"
            res.log.append(msg)
            if callback:
                callback(it, msg, X, Gn[:N] * sd)
        it += 1
        if small_change:
            msg = f"terminating: objective reduction below {min_rn_change}%"
            res.log.append(msg)
            if callback:
                callback(it, msg, X, Gn[:N] * sd)
            break
    if obj <= threshold and callback:
        callback(it, f"terminating: obj {obj:.5g} <= objThreshold {threshold:.5g}", X, Gn[:N] * sd)
    return res
