"""Ensemble history matching: alpha-REKI and ES-MDA (same update, different alpha rule).

    m_j <- m_j + C_md (C_dd + alpha C_d)^{-1} (d_obs + sqrt(alpha) C_d^{1/2} xi_j - g(m_j))

alpha-REKI (Iglesias & Yang 2021):
    1/alpha_i = min( max(n_d/(2 Phi_bar), sqrt(n_d/(2 Var Phi))), 1 - t_i ),  t_i = sum_{l<i} 1/alpha_l,
    stopping when t reaches 1 (the last step is cut so the sum is exactly 1).
    Note: norne/README.md section 4.2 prints alpha = min(n_d/(2 Phi_bar), rho alpha), which is the
    reciprocal; the logged alphas there (65 -> 11 as misfit falls) follow the correct rule.
ES-MDA (Emerick & Reynolds 2013): alpha_i = N_a for all N_a steps (sum 1/alpha = 1).

The update is solved in ensemble space with an SVD of the scaled data anomalies,
so n_d may be large.  Optional Gaspari-Cohn localisation multiplies the Kalman
gain by a taper rho(dist(parameter cell, observation well)).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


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
    U, s, Vt = np.linalg.svd(S.T, full_matrices=False)  # n_d x N
    keep = s > 1e-10 * s.max()
    U, s = U[:, keep], s[keep]
    E = rng.standard_normal(G.shape) * np.sqrt(alpha) * sd
    R = (d_obs + E - G) / sd  # (N, n_d) scaled innovations
    # (S^T S + alpha I)^{-1} R^T via the SVD of S^T
    W = U @ np.diag(1.0 / (s**2 + alpha)) @ U.T @ R.T  # (n_d, N)
    if taper is None:
        return M + (dM.T @ (S @ W)).T
    K = dM.T @ S / 1.0  # (n_m, n_d) un-normalised gain numerator
    K = K * taper
    return M + (K @ W).T


def history_match(prior: np.ndarray, forward: Callable[[np.ndarray], np.ndarray], d_obs, Cd_diag,
                  method="aREKI", n_assim=4, max_iter=20, rho=0.9, taper=None,
                  bounds: tuple[np.ndarray, np.ndarray] | None = None, seed=0,
                  callback=None) -> HMResult:
    """``forward(M) -> G`` maps an (N, n_m) ensemble to (N, n_d) predictions (batched,
    so it can fan out over GPUs).  Returns the ensemble at every iteration."""
    rng = np.random.default_rng(seed)
    d_obs = np.asarray(d_obs, float)
    Cd = np.asarray(Cd_diag, float)
    nd = d_obs.size
    M = np.array(prior, float)
    res = HMResult([M.copy()], [], [], [], [])
    alpha_prev, inv_sum = np.inf, 0.0
    iters = n_assim if method.upper() == "ESMDA" else max_iter
    for it in range(iters):
        G = forward(M)
        res.predictions.append(G)
        phi = 0.5 * np.sum((G - d_obs) ** 2 / Cd, axis=1)
        res.misfit_mean.append(float(phi.mean()))
        res.misfit_best.append(float(phi.min()))
        if method.upper() == "ESMDA":
            alpha = float(n_assim)
        else:
            # Iglesias & Yang (2021):
            #   1/alpha = min( max(n_d/(2 mean Phi), sqrt(n_d/(2 var Phi))), 1 - t )
            # so alpha grows with the misfit (cautious steps far from the data).
            inv = max(nd / (2 * phi.mean()), np.sqrt(nd / (2 * phi.var() + 1e-300)))
            inv = min(inv, 1 - inv_sum)
            alpha = 1 / inv
        inv_sum += 1 / alpha
        alpha_prev = alpha
        M = _update(M, G, d_obs, Cd, alpha, rng, taper)
        if bounds is not None:
            M = np.clip(M, bounds[0], bounds[1])
        res.ensembles.append(M.copy())
        res.alphas.append(alpha)
        msg = f"iter {it}: alpha={alpha:.3g}  sum 1/alpha={inv_sum:.3f}  mean misfit={phi.mean():.4g}"
        res.log.append(msg)
        if callback:
            callback(it, msg, M, G)
        if inv_sum >= 1 - 1e-12:
            break
    G = forward(M)
    res.predictions.append(G)
    phi = 0.5 * np.sum((G - d_obs) ** 2 / Cd, axis=1)
    res.misfit_mean.append(float(phi.mean()))
    res.misfit_best.append(float(phi.min()))
    return res
