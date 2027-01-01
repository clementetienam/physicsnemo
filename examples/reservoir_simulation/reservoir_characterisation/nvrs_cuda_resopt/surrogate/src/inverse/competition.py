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
"""History-matching competition on the Norne surrogate.

1. Entrants, all from the same prior ensemble, the same forward model (the trained surrogate and
   its well model) and the same data (WOPR, WWPR, WGPR; zero points removed; Norne's row scaling
   and Cd):
       aREKI and ES-MDA exactly as the Norne code runs them (inverse/history_matching.py loop),
       and on top EnRML and IES2 (resopt.hm.ensemble) (resopt.hm.refine, from
       the prior mean).
   Parameters are the rock as aREKI updates it (PERM, PORO, FAULT), no new parameterisation.
   Every ensemble iteration and refiner step runs on the surrogate: NVRS-CUDA is never inside a loop.
2. The best member of each (lowest surrogate data misfit) gets ONE NVRS-CUDA run (9 runs);
   the lowest NVRS misfit is the best of the best.
3. The best of the best starts L-BFGS (torch.optim.LBFGS, at most 100 iterations) on the surrogate;
   its result gets ONE NVRS-CUDA run.  The champion is the lower NVRS misfit of the L-BFGS result and
   the best of the best.  9 + 1 = 10 NVRS-CUDA runs at most.  No pCN-MCMC, no SMC.
4. Saved under RESULTS/HM_RESULTS:
       COMPETITION/<method>_ensemble.npz   every ensemble (prior and each method's posterior)
       COMPETITION/refine_<method>.npz     each refiner's point and sample
       COMPETITION/competition.json        the tables
       CHAMPION_RESERVOIR_MODEL/CHAMPION_RESERVOIR_MODEL.pkl.gz   the champion (PERM, PORO, FAULT)
       POSTERIOR_ENSEMBLE/posterior_ensemble.npz   the best-of-best method's ensemble, for EnOpt
   runs/norne_wf/hm_to_deck.py --which CHAMPION writes the champion as the deck for well placement.
"""
from __future__ import annotations

import gzip
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

_R = Path(__file__).resolve().parents[3]          # nvrs_cuda_resopt
if str(_R) not in sys.path:
    sys.path.insert(0, str(_R))

ENSEMBLE_METHODS = ("EnRML", "IES2")
# 2026-12-17 (user): Bayesian samplers from the prior (resopt.hm.sampling); run alone or when named in entrants
SAMPLERS = ("SMC", "pCN", "MCMC")
_SFULL = {"SMC": "Sequential Monte Carlo, adaptive tempering with pCN moves",
          "pCN": "preconditioned Crank-Nicolson MCMC", "MCMC": "random-walk Metropolis MCMC"}
_SAMPLER_INFO = {}   # on top of aREKI and ES-MDA; EKI, EnKF, IES removed 2026-12-12
# rule (2026-12-11): the best of the best goes to L-BFGS alone (no pCN-MCMC, no SMC), at most 100 iterations
# REFINERS = ("L-BFGS",)
# rule (2026-12-15, user): L-BFGS removed completely; the champions are the best member and the mean of aREKI
REFINERS = ()


def rock_ssim(z, truth, layout, win=7, parts=False):
    """Mean 3-D SSIM of PERM and PORO in rock vector z against the true fields (synthetic case only),
    on the GPU: both scaled by the truth's range, Gaussian-free box window of win cells, inactive cells
    (truth 0) left out of the mean."""
    import torch
    import torch.nn.functional as F
    dev = "cuda"  # GPU only
    nx, ny, nz = 46, 112, 22
    z = np.asarray(z, float).ravel()
    out, o = [], 0
    _parts = {}
    for key, n in layout:
        if key in truth and n == nx * ny * nz and np.asarray(truth[key]).size == n:
            t = np.asarray(truth[key], float).ravel()
            act = t != 0
            lo, hi = t[act].min(), t[act].max()
            a = torch.tensor(((z[o:o + n] - lo) / max(hi - lo, 1e-12)).reshape((nx, ny, nz), order="F"),
                             dtype=torch.float32, device=dev)[None, None]
            b = torch.tensor(((t - lo) / max(hi - lo, 1e-12)).reshape((nx, ny, nz), order="F"),
                             dtype=torch.float32, device=dev)[None, None]
            p = win // 2
            mu_a, mu_b = F.avg_pool3d(a, win, 1, p), F.avg_pool3d(b, win, 1, p)
            va = F.avg_pool3d(a * a, win, 1, p) - mu_a ** 2
            vb = F.avg_pool3d(b * b, win, 1, p) - mu_b ** 2
            cab = F.avg_pool3d(a * b, win, 1, p) - mu_a * mu_b
            c1, c2 = 0.01 ** 2, 0.03 ** 2
            s = ((2 * mu_a * mu_b + c1) * (2 * cab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
            m = torch.tensor(act.reshape((nx, ny, nz), order="F"), device=dev)[None, None]
            out.append(float(s[m].mean()))
            _parts[key] = out[-1]
        o += n
    # return float(np.mean(out)) if out else float("nan")
    _mean = float(np.mean(out)) if out else float("nan")
    return (_mean, _parts) if parts else _mean  # parts: {"PERM": ssim, "PORO": ssim}


def rank_rmse_ssim(names, misfit, ssim, what, log=print, parts=None):
    """Order names by rank(data misfit) + rank(-SSIM); ties to the lower misfit.  Logged as a table."""
    names = list(names)
    r1 = {k: i for i, k in enumerate(sorted(names, key=misfit))}
    r2 = {k: i for i, k in enumerate(sorted(names, key=lambda k: -ssim(k)))}
    order = sorted(names, key=lambda k: (r1[k] + r2[k], misfit(k)))
    log(f"  champion rule rmse+ssim: each {what} ranked on data RMSE and on rock SSIM to the true model "
        "(SSIM of PERM to the true PERM and of PORO to the true PORO; ranked on their mean)")
    w = max([len(what)] + [len(str(k)) for k in names])
    # head = f"  | {what:<{w}} | {'data RMSE':>10} | {'SSIM':>7} | {'rank sum':>8} | {'pick':>6} |"
    head = (f"  | {what:<{w}} | {'data RMSE':>10} | {'SSIM PERM':>9} | {'SSIM PORO':>9} | {'SSIM mean':>9} "
            f"| {'rank sum':>8} | {'pick':>6} |")
    rule = "  " + "-" * (len(head) - 2)
    log(rule)
    log(head)
    log(rule)
    for k in order:
        _pp = (parts(k) if parts else {}) or {}
        _f = lambda v: f"{v:9.4f}" if v is not None else f"{'-':>9}"  # noqa: E731
        log(f"  | {str(k):<{w}} | {misfit(k):10.4f} | {_f(_pp.get('PERM'))} | {_f(_pp.get('PORO'))} | {ssim(k):9.4f} "
            f"| {r1[k] + r2[k]:8d} | {'<--' if k == order[0] else '':>6} |")
    log(rule)
    return order


def _figures(hm_dir, ph0, ent, champ, bob, ph_ch, z_ch, layout, nd, log=print, mean_phi=None, truth=None):
    """COMPETITION_RMSE.png: two bar plots of data RMSE (normalised by the data noise,
    sqrt(2 misfit / n_data)), one bar per method: (1) its best member, (2) its mean model; the prior
    in grey, the champion's method in red.  CHAMPION_PERM/PORO.png: prior mean, champion, the
    champion method's posterior mean and spread, 3-D on Norne's corner-point grid (jet).  No true
    model is used: for a field case there is none."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ent = dict(ent)
    Zp = ent.pop("_prior_Z", None)  # the prior ensemble (rock figure), not an entrant
    rm = lambda ph: float(np.sqrt(2.0 * float(ph) / max(nd, 1)))  # noqa: E731
    names = ["prior"] + list(ent)
    best = [rm(np.min(ph0))] + [rm(ent[k]["phi"][ent[k]["best"]]) for k in ent]
    panels = [("Best member of each method", best)]
    if mean_phi:
        panels.append(("Mean model of each method", [rm(mean_phi.get(k, np.nan)) for k in names]))
    col = ["#9e9e9e"] + ["#d62728" if k == bob else "#1f77b4" for k in ent]
    fig, axs = plt.subplots(1, len(panels), figsize=(9.5 * len(panels), 6.4), constrained_layout=True,
                            squeeze=False)
    for ax, (ttl, vals) in zip(axs[0], panels):
        x = np.arange(len(names))
        bars = ax.bar(x, vals, color=col, width=0.7)
        for b_, v_ in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v_, f"{v_:.3g}", ha="center", va="bottom", fontsize=12,
                    fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=14, fontweight="bold")
        ax.set_ylabel("data RMSE (noise units)", fontsize=15, fontweight="bold")
        ax.tick_params(axis="y", labelsize=13)
        ax.set_title(ttl, fontsize=18, fontweight="bold")
        ax.grid(axis="y", ls=":", alpha=0.5)
        ax.set_axisbelow(True)
    axs[0][0].axhline(rm(ph_ch), color="#d62728", ls="--", lw=1.6,
                      label=f"champion: {champ} from {bob}, {rm(ph_ch):.3g}")
    axs[0][0].legend(fontsize=13, loc="upper right")
    fig.suptitle("History-matching competition: data RMSE per method (red: the champion's method)",
                 fontsize=21, fontweight="bold")
    fig.savefig(hm_dir / "COMPETITION_RMSE.png", dpi=110)
    plt.close(fig)
    log("  figure: COMPETITION_RMSE.png (best-member and mean-model RMSE per method, champion in red)")

    # rock: prior mean | champion | posterior mean | posterior std, for PERM and PORO
    sl, o = {}, 0
    for key, n in layout:
        sl[key] = slice(o, o + n)
        o += n
    if not ({"PERM", "PORO"} & set(sl)):
        return
    viz = Path(__file__).resolve().parents[3] / "runs" / "norne_wf" / "viz"
    sys.path.insert(0, str(viz))
    import norne3d
    nx, ny, nz = 46, 112, 22
    act = None
    try:
        with gzip.open(Path(__file__).resolve().parents[2] / "data" / "static.pkl.gz", "rb") as f:
            act = np.asarray(pickle.load(f)["ensemble"])[:, 0] != 0
    except Exception:
        pass
    Zb = np.asarray(ent[bob]["Z"], float)
    # for key, unit in (("PERM", "k / maxK"), ("PORO", "porosity")):
    for key, unit in (("PERM", "mD"), ("PORO", "porosity")):
        if key not in sl or sl[key].stop - sl[key].start != nx * ny * nz:
            continue
        fields = []
        prior_mean = Zp[:, sl[key]].mean(0) if Zp is not None else None
        # for lab, v in (("Prior mean", prior_mean), ("Champion", np.asarray(z_ch, float).ravel()[sl[key]]),
        #                (f"Posterior mean ({bob})", Zb[:, sl[key]].mean(0)),
        #                (f"Posterior std ({bob})", Zb[:, sl[key]].std(0))):
        # the true field first when known (synthetic Norne), next to the best history-matched model
        _tv = (np.asarray(truth[key], float).ravel() if truth is not None and key in truth
               and np.asarray(truth[key]).size == nx * ny * nz else None)
        for lab, v in (("True", _tv), ("Champion (best matched)", np.asarray(z_ch, float).ravel()[sl[key]]),
                       (f"Posterior mean ({bob})", Zb[:, sl[key]].mean(0)), ("Prior mean", prior_mean),
                       (f"Posterior std ({bob})", Zb[:, sl[key]].std(0))):
            if v is None:
                continue
            v = np.array(v, float)
            if act is not None and act.size == v.size:
                v[~act] = np.nan
            fields.append((f"{key} {lab}", "jet", v.reshape((nx, ny, nz), order="F")))
        # norne3d.rock_panel(str(hm_dir / f"CHAMPION_{key}.png"),
        #                    f"{key} ({unit}): true, champion, posterior, prior" if _tv is not None
        #                    else f"{key} ({unit}): prior, champion, posterior", fields)
        # 2 x 2, large labels, one shared jet scale for the values; the spread (other units) on its own
        _vals = [f_ for f_ in fields if "std" not in f_[0]]
        _std = [f_ for f_ in fields if "std" in f_[0]]
        norne3d.rock_grid(str(hm_dir / f"CHAMPION_{key}.png"),
                          f"{key} ({unit}): true, champion, posterior mean, prior mean" if _tv is not None
                          else f"{key} ({unit}): champion, posterior mean, prior mean", _vals, ncols=2, shared=True, unit=unit)
        if _std:
            norne3d.rock_grid(str(hm_dir / f"CHAMPION_{key}_STD.png"), f"{key} ({unit}): posterior spread ({bob})",
                              _std, ncols=1, shared=True, unit=unit)
        log(f"  figure: CHAMPION_{key}.png ({'true, ' if _tv is not None else ''}champion, posterior mean, "
            f"prior mean and posterior spread, 3-D corner-point)")


def lbfgs_torch(t, k=30, iters=40, h=0.05, log=print, gradient="central"):
    """torch.optim.LBFGS (strong Wolfe) on the k leading subspace coordinates of the target's
    -log posterior; the gradient by central differences, all 2k+1 runs in one forward batch.
    gradient "forward": k+1 runs give the derivative J of the predictions, and the gradient is
    x + J^T (G - d) / sd^2, so the misfit's curvature does not bias it as it would a one-sided
    difference of the misfit itself."""
    import torch
    from resopt.hm.refine import _embed
    k = min(k, t.sub.r)
    emb = _embed(t, k)
    e = torch.zeros(k, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([e], lr=1.0, max_iter=int(iters), history_size=10, line_search_fn="strong_wolfe")
    hist, best = [], [np.inf, np.zeros(k)]
    best_r = [np.inf]
    import time, os
    _bar = "-" * 57
    _t = [time.time()]
    os.environ["NORNE_HM_QUIET_FWD"] = "1"   # no bare "surrogate forward" lines inside the table
    eye = np.eye(k)

    def closure():
        opt.zero_grad()
        en = e.detach().cpu().numpy()
        # f = t.nlp(emb(np.vstack([en, en + h * eye, en - h * eye])))
        # the same -log posterior as t.nlp, with G kept so each evaluation logs its data RMSE
        X = emb(np.vstack([en, en + h * eye] + ([] if gradient == "forward" else [en - h * eye])))
        G = t.G(X)
        f = 0.5 * np.sum(np.atleast_2d(X) ** 2, 1) + 0.5 * np.sum(((G - t.d) / t.sd) ** 2, axis=1)
        hist.append(float(f[0]))
        _r = float(np.linalg.norm(G[0] - t.d) / t.d.size)
        if f[0] < best[0]:
            best[0], best[1] = float(f[0]), en.copy()
            # best_r[0] = _r
        best_r[0] = min(best_r[0], _r)
        # log(f"    L-BFGS evaluation {len(hist):2d}: data RMSE {_r:.4f} (best so far {best_r[0]:.4f})")
        if len(hist) == 1:
            log("  " + _bar)
            log("  L-BFGS minimises the -log posterior (data misfit + prior penalty), so the step it keeps")
            log("  is the lowest objective; the lowest data RMSE seen is shown beside it")
            log(f"  | {'evaluation':>12} | {'data RMSE':>12} | {'lowest RMSE':>12} | {'time':>8} |")
            log("  " + _bar)
        _n = f"{len(hist)}/{int(opt.param_groups[0]['max_eval'])}"  # line search may take more evaluations than iterations
        log(f"  | {_n:>12} | {_r:12.4f} | {best_r[0]:12.4f} | {time.time() - _t[0]:6.1f} s |")
        _t[0] = time.time()
        if gradient == "forward":
            _g = X[0, :k] + (G[1:] - G[0]) @ ((G[0] - t.d) / t.sd ** 2) / h
        else:
            _g = (f[1:k + 1] - f[k + 1:]) / (2 * h)
        e.grad = torch.as_tensor(_g, dtype=torch.float64)
        return torch.as_tensor(float(f[0]), dtype=torch.float64)
    try:
        opt.step(closure)
    finally:
        os.environ.pop("NORNE_HM_QUIET_FWD", None)
    log("  " + _bar)
    log(f"    L-BFGS (torch): -log posterior {hist[0]:.5g} -> {best[0]:.5g} in {len(hist)} evaluations")
    return emb(best[1][None])[0], None, hist


MAX_NVRS = 10   # the entrants' best members + the L-BFGS result, at most 10


def _model_error_phi(prior, prior_G, forward, clip, d, Cd, nvrs, hm_dir, cfg, log, write, me_pairs=None):
    """Misfit with model error (approximation-error approach): returns phi(G) -> (P,).  Residuals
    r_i = G_nvrs(z_i) - G_sur(z_i) on n prior members (competition_settings.model_error_runs, default 20),
    one NVRS-CUDA run each, cached in RESULTS/MODEL_ERROR/model_error.npz (reused while the prior and the
    data are the same).  With several ranks, rank 0 (the one with NVRS-CUDA) runs them, the others wait for the file."""
    import shutil
    # n = int(cfg.get("model_error_runs", 10))   # prior members run in NVRS-CUDA, on top of the held-out members
    n = int(cfg.get("model_error_runs", 0))   # (user 2026-12-17) default 0: the held-out members alone, no extra NVRS-CUDA runs
    lam = float(cfg.get("model_error_shrink", 0.5))
    seed = int(cfg.get("model_error_seed", 0))
    P = np.atleast_2d(prior)
    key = np.array([P.shape[0], P.shape[1], float(np.round(P.sum(), 6)), d.size, float(np.round(d.sum(), 6)), n, seed])
    cdir = Path(hm_dir).resolve().parent / "MODEL_ERROR"
    cache = cdir / "model_error.npz"
    pick = np.sort(np.random.default_rng(seed).choice(P.shape[0], size=min(max(n, 0), P.shape[0]), replace=False))
    R = None
    if cache.exists():
        z_ = np.load(cache)
        if z_["key"].shape == key.shape and np.allclose(z_["key"], key):
            R = np.asarray(z_["R"], float)
            log(f"  model error: {R.shape[0]} residuals read from {cache}")
        else:
            log(f"  model error: {cache} is for another prior or data set; built again")
    if R is None and nvrs is None:
        # not rank 0: wait for rank 0's file
        t0 = time.time()
        while time.time() - t0 < 4 * 3600:
            if cache.exists():
                try:
                    z_ = np.load(cache)
                    if np.allclose(z_["key"], key):
                        R = np.asarray(z_["R"], float)
                        break
                except Exception:
                    pass
            time.sleep(20)
        if R is None:
            raise RuntimeError("model-error residuals not written by rank 0")
    if R is None:
        # (user 2026-12-17) first the held-out members whose NVRS-CUDA runs are on disk (no new runs), then
        # n prior members (model_error_runs; 0 uses the held-out members alone)
        rows, _info = [], []
        if me_pairs is not None:
            hp = me_pairs()
            if hp is not None:
                Zh, Gn, who = hp
                Gh = np.asarray(forward(clip(Zh)), float)
                for j in range(len(who)):
                    rows.append(Gn[j] - Gh[j])
                    _info.append(dict(source="held-out", member=int(who[j]), nvrs=float(np.linalg.norm(Gn[j] - d) / d.size),
                                      surrogate=float(np.linalg.norm(Gh[j] - d) / d.size),
                                      gap=float(np.linalg.norm(rows[-1]) / d.size)))
                    log(f"    model-error held-out member {who[j]}: data RMSE NVRS-CUDA {np.linalg.norm(Gn[j] - d) / d.size:.4f}, "
                        f"surrogate {np.linalg.norm(Gh[j] - d) / d.size:.4f}, NVRS-CUDA vs surrogate "
                        f"{np.linalg.norm(rows[-1]) / d.size:.4f} (NVRS-CUDA run already on disk)")
        if n <= 0:
            pick = pick[:0]
        Gs = (np.zeros((0, d.size)) if len(pick) == 0 else
              np.asarray(prior_G, float)[pick] if prior_G is not None and np.asarray(prior_G).shape[0] == P.shape[0]
              else np.asarray(forward(clip(P[pick])), float))
        if len(pick):
          log(f"  model error: {len(pick)} prior members (seed {seed}: {', '.join(map(str, pick))}) in NVRS-CUDA, "
            f"one run each, next to their surrogate forward")
        tags = [f"ME_{int(i):03d}" for i in pick]
        many = getattr(nvrs, "many", None)   # several runs side by side where the caller can
        runs = many([clip(P[i])[0] for i in pick], tags) if many and len(pick) else None
        for j, i in enumerate(pick):
            t1, tag = time.time(), tags[j]
            g, secs = next(runs) if runs is not None else (nvrs(clip(P[i])[0], tag), None)
            g, secs = np.asarray(g, float).ravel(), secs or time.time() - t1
            rows.append(g - Gs[j])
            _info.append(dict(source="prior", member=int(i), nvrs=float(np.linalg.norm(g - d) / d.size),
                              surrogate=float(np.linalg.norm(Gs[j] - d) / d.size), gap=float(np.linalg.norm(rows[-1]) / d.size)))
            log(f"    model-error run {j + 1}/{len(pick)} (prior member {int(i)}): data RMSE NVRS-CUDA "
                f"{np.linalg.norm(g - d) / d.size:.4f}, surrogate {np.linalg.norm(Gs[j] - d) / d.size:.4f}, "
                f"NVRS-CUDA vs surrogate {np.linalg.norm(rows[-1]) / d.size:.4f}  ({secs:.0f} s)")
            shutil.rmtree(Path(hm_dir) / "COMPETITION" / "NVRS" / tag, ignore_errors=True)  # the deck and its output, GBs
        R = np.asarray(rows, float)
        if R.shape[0] < 3:
            raise RuntimeError(f"only {R.shape[0]} model-error residuals")
        if write:
            cdir.mkdir(parents=True, exist_ok=True)
            np.savez(cache, R=R, key=key, members=pick, lam=lam)
            with open(cdir / "model_error.json", "w") as _jf:
                json.dump(dict(rows=_info), _jf, indent=1)
            if os.environ.get("NORNE_ME_ONLY") == "1":
                log("  model error: residuals written, stopping here (NORNE_ME_ONLY)")
                os._exit(0)
    b = R.mean(0)
    U = (R - b).T / np.sqrt(max(R.shape[0] - 1, 1))          # (n_d, n)
    var = np.var(R, axis=0, ddof=1) if R.shape[0] > 1 else np.zeros_like(b)
    # (user 2026-12-17) model_error_scale s: C_m -> s C_m (default 1)
    _s = float(cfg.get("model_error_scale", 1.0))
    if _s != 1.0:
        var = _s * var
        U = np.sqrt(_s) * U
        log(f"  model error: C_m scaled by {_s:g} (model_error_scale)")
    Dd = Cd + lam * var                                       # diagonal part of C_d + C_m
    U = np.sqrt(1.0 - lam) * U
    DiU = U / Dd[:, None]
    K = np.linalg.cholesky(np.eye(U.shape[1]) + U.T @ DiU)   # small (n x n)
    # report how much of the misfit scale is model error
    rat = float(np.mean(var) / max(np.mean(Cd), 1e-300))
    log(f"  model error: bias |b| / n_d {np.linalg.norm(b) / b.size:.4f} (data RMSE units), mean residual variance "
        f"{rat:.3g} x the mean C_d; C_m = {lam:.2f} diag + {1 - lam:.2f} rank-{U.shape[1]} (Woodbury)")

    _sv = np.linalg.svd(R - b, compute_uv=False) if R.shape[0] > 1 else np.zeros(1)
    # (user 2026-12-17) model_error_bias "No": C_m only, the mean residual b is not taken off the data
    # (b from 10 held-out members pulled the posterior away from the truth); C_m stays the centred spread
    _use_b = str(cfg.get("model_error_bias", "No")).lower() in ("yes", "true", "1")  # (user 2026-12-17: always C_m) was "Yes"
    b_meas = b
    if not _use_b:
        b = np.zeros_like(b)
        log("  model error: bias not used (model_error_bias No): likelihood N(d | G, C_d + C_m)")

    def phi_me(G):
        r = d[None, :] - np.atleast_2d(G) - b[None, :]
        q1 = np.sum(r * r / Dd[None, :], axis=1)
        w = np.linalg.solve(K, (r @ DiU).T)                   # K^-1 U^T D^-1 r
        return 0.5 * (q1 - np.sum(w * w, axis=0))
    _G0 = np.asarray(prior_G, float) if prior_G is not None else None
    if _G0 is not None and _G0.shape[0] == P.shape[0]:
        _ph0 = 0.5 * np.sum(((_G0 - d) / np.sqrt(Cd)) ** 2, axis=1)
        log(f"  model error: prior misfit Phi, median {np.median(_ph0):.4g} with C_d alone, "
            f"{np.median(phi_me(_G0)):.4g} with C_d + C_m (n_d = {d.size})")
    # (user 2026-12-17) the model error itself, for bayes.html
    if write:
        try:
            jf = cdir / "model_error.json"
            J = json.load(open(jf)) if jf.exists() else {}
            ok0 = _G0 is not None and _G0.shape[0] == P.shape[0]
            J.update(dict(n_residuals=int(R.shape[0]), n_d=int(d.size), shrink=lam,
                          bias_rmse=float(np.linalg.norm(b_meas) / b_meas.size), bias_used=bool(_use_b), var_ratio=rat,
                          resid_rms=float(np.sqrt(np.mean(var))), noise_rms=float(np.sqrt(np.mean(Cd))),
                          sv=[float(x) for x in _sv],
                          phi_prior_cd=(float(np.median(0.5 * np.sum(((_G0 - d) / np.sqrt(Cd)) ** 2, axis=1))) if ok0 else None),
                          phi_prior_me=(float(np.median(phi_me(_G0))) if ok0 else None)))
            cdir.mkdir(parents=True, exist_ok=True)
            json.dump(J, open(jf, "w"), indent=1)
        except Exception as ex:
            log("  model error: json not written (%s: %s)" % (type(ex).__name__, ex))
    return phi_me


def run_competition(prior, norne_posteriors, forward, d, Cd_diag, bounds, t_idx, layout, hm_dir, cfg=None,
                    log=print, write=True, nvrs=None, loc_w=None, truth=None, only=None, prior_G=None, me_pairs=None,
                    norne_best=None, phi_full=None, norne_seconds=0.0):
    """prior: (N, n_m) ensemble (rows = members); norne_posteriors: {name: (N, n_m)} from the Norne
    loop (aREKI, ESMDA); forward(Z (P, n_m)) -> (P, n_d);
    d, Cd_diag: the assimilated data and its variance; t_idx: report step of each datum (EnKF
    windows); layout: [(key, n)] of the parameter vector; nvrs(z, tag) -> (n_d,) the same data
    from one NVRS-CUDA run of rock vector z (None: rank on the surrogate).  Returns (champion z, best-of-best
    method's ensemble, summary dict)."""
    from resopt.hm.ensemble import history_match
    # Norne's covariance localisation (loc_w: (n_m,) per-parameter weight, Gaspari-Cohn on the distance
    # of each cell to the wells for PERM and PORO, 1 for the fault multipliers): the update of every
    # ensemble entrant is multiplied by it, as aREKI does (upd * locmat).  EKI takes it in Norne's gain.
    if loc_w is not None:
        _w = np.asarray(loc_w, float).ravel()[None, :]
        _loc_post = lambda Mn, Mo: Mo + (Mn - Mo) * _w  # noqa: E731
        _loc_kw = lambda m: ({"loc_weights": _w[0]} if m == "EKI" else {"post": _loc_post})  # noqa: E731
        log(f"  localisation on the ensemble entrants: Gaspari-Cohn, {int((_w < 1).sum())} of {_w.size} "
            f"parameters damped")
    else:
        _loc_kw = lambda m: {}  # noqa: E731
    from resopt.hm.refine import Target, rml
    from resopt.hm.sampling import Subspace

    cfg = dict(cfg or {})
    d, Cd = np.asarray(d, float).ravel(), np.asarray(Cd_diag, float).ravel()
    sd = np.sqrt(Cd)
    lo, hi = bounds
    clip = lambda Z: np.clip(np.atleast_2d(Z), lo, hi)  # noqa: E731
    # fwd = lambda Z: forward(clip(Z))  # noqa: E731
    # every full-ensemble forward of the running entrant is scored; its best ensemble so far (lowest
    # best-member data RMSE) is kept, and the entrant is judged on that, not on its last update
    _cur, _bt = [None], {}

    def fwd(Z):
        Zc = clip(Z)
        G = forward(Zc)
        if _cur[0] is not None and Zc.shape[0] == np.atleast_2d(prior).shape[0]:
            try:
                R_ = np.linalg.norm(np.atleast_2d(G) - d[None, :], axis=1) / d.size
                r_, m_ = float(np.min(R_)), float(np.mean(R_))
                b_ = _bt.get(_cur[0])
                n_ = (b_ or {}).get("n", 0) + 1
                saved = b_ is None or r_ < b_["rmse"]
                pm, pb = (b_ or {}).get("pm"), (b_ or {}).get("pb")
                bm = min(m_, (b_ or {}).get("bm", np.inf))
                h_ = (b_ or {}).get("hist", []) + [(n_ - 1, m_, r_)]
                if saved:
                    _bt[_cur[0]] = dict(rmse=r_, Z=np.array(Zc, copy=True), G=np.array(G, copy=True))
                    b_ = _bt[_cur[0]]
                b_.update(n=n_, pm=m_, pb=r_, bm=bm, hist=h_, lastZ=Zc, lastG=G)
                # the same per-iteration table as the aREKI / ES-MDA loop
                _iter_table(_cur[0], n_, pm, pb, m_, r_, bm, b_["rmse"], saved)
            except Exception:
                pass
        return G

    def _iter_table(name, k, pm, pb, cm, cb, bm, bb, saved):
        f = lambda v: f"{float(v):12.4f}" if v is not None else f"{'-':>12s}"  # noqa: E731
        ch = lambda c, p: f"{'prior':>10s}" if p is None else f"{float(c) - float(p):+10.4f}"  # noqa: E731
        # _mx = 1 if name == "EnKF" else int(cfg.get("max_iter", 10))
        _mx = int(cfg.get("max_iter", 10))
        log("\u2500" * 78)
        log(f"  {name} forward {k} of up to {_mx + 1}")
        log("\u2500" * 78)
        rule = "      " + "-" * 76
        log(rule)
        log(f"      | {'Data RMSE':14s} | {'previous':>12s} | {'this iter':>12s} | {'change':>10s} | {'best so far':>12s} |")
        log(rule)
        log(f"      | {'ensemble mean':14s} | {f(pm)} | {f(cm)} | {ch(cm, pm)} | {f(bm)} |")
        log(f"      | {'best member':14s} | {f(pb)} | {f(cb)} | {ch(cb, pb)} | {f(bb)} |")
        log(rule)
        if pb is None:
            log("      best so far saved: the starting ensemble (the only one scored yet)")
        else:
            log("      best so far saved: " + ("yes, this ensemble has the best member so far" if saved
                                               else "no, kept the earlier best (the update still goes on)"))
    phi = lambda G: 0.5 * np.sum(((np.atleast_2d(G) - d) / sd) ** 2, axis=1)  # noqa: E731
    out = Path(hm_dir) / "COMPETITION"
    if write:
        out.mkdir(parents=True, exist_ok=True)

    def save(name, Z, ph):
        # only the champion is saved (CHAMPION_RESERVOIR_MODEL + POSTERIOR_ENSEMBLE below); each
        # entrant's ensemble is kept in memory for the ranking, not written (NORNE_HM_SAVE_ENTRANTS=1 to write)
        if write and os.environ.get("NORNE_HM_SAVE_ENTRANTS", "0") == "1":
            np.savez_compressed(out / f"{name}_ensemble.npz", Z=np.asarray(Z, np.float32),
                                phi=np.asarray(ph, float), layout=np.array(json.dumps(layout)))

    # the Data RMSE of the iteration tables (compute_data_mismatch): ||g - d|| / n per member;
    # the raw misfit phi (noise-weighted sum of squares) still drives the methods and the ranking
    rmse = lambda G: np.linalg.norm(np.atleast_2d(G) - d.ravel(), axis=1) / d.size  # noqa: E731

    def _score_table(title, R, j, note):
        w = 78
        log("  " + "-" * w)
        log(f"  | {title:<{w - 4}} |")
        log("  " + "-" * w)
        for k_, v_ in (("best member", f"{R[j]:.4f}  (member {j})"), ("ensemble mean", f"{R.mean():.4f}"),
                       ("note", note)):
            log(f"  | {k_:<14s} | {v_:<{w - 21}} |")
        log("  " + "-" * w)

    prior = np.asarray(prior, float)
    t0 = time.time()
    # prior_G: the prior's forward from the main loop (same members, same data), not run again
    _G0 = fwd(prior) if prior_G is None else np.asarray(prior_G, float)
    ph0 = phi(_G0)
    _R0 = rmse(_G0)  # the prior's data RMSE per member (the HM page shows RMSE, not misfit)
    save("prior", prior, ph0)
    # log(f"  competition: prior best misfit {ph0.min():.5g}, mean {ph0.mean():.5g} ({len(prior)} members, "
    #     f"{d.size} data, {prior.shape[1]} parameters)")
    _R0 = rmse(_G0)
    _score_table("Data RMSE: shared prior of all entrants", _R0, int(np.argmin(_R0)),
                 f"{len(prior)} members, {d.size} data, {prior.shape[1]} parameters")
    ent = {}
    _prior_keep = np.asarray(prior, float)  # for the rock figure (prior mean); not an entrant

    def enter(name, Z, secs):
        Z = clip(Z)
        # _G = fwd(Z)
        _cur[0] = None
        _lz = (_bt.get(name) or {}).get("lastZ")
        _same = _lz is not None and np.shape(_lz) == np.shape(Z) and np.array_equal(_lz, Z)
        _nb = (norne_best or {}).get(name) or {}
        _nfz = _nb.get("finalZ")
        _nsame = _nfz is not None and np.shape(_nfz) == np.shape(Z) and np.array_equal(clip(_nfz), Z)
        # the method's last forward was this ensemble already: no second surrogate run
        # _G = np.asarray(_bt[name]["lastG"]) if _same else forward(Z)
        _G = (np.asarray(_bt[name]["lastG"]) if _same else
              np.asarray(_nb["finalG"]) if _nsame else forward(Z))
        _same = _same or _nsame
        # the best ensemble the method produced (its forwards above, or the Norne loop's iterations)
        b_ = _bt.get(name) or (norne_best or {}).get(name)
        _note = None
        # every forward of the method (0 = its starting ensemble, k = after update k) and the ensemble
        # after its last update, in one table; the best (lowest best-member RMSE) is the one entered
        _Rl = rmse(_G)
        _rows = list((b_ or {}).get("hist", []))
        if not _same:  # (when it is the method's last forward, that row is already in the history)
            _rows += [("after last update", float(np.mean(_Rl)), float(np.min(_Rl)))]
        if len(_rows) > 1 and not _nb.get("printed"):  # (the Norne loops print theirs at their end)
            _ib = int(np.argmin([r[2] for r in _rows]))
            log("")
            log(f"  {name}: every iteration against the ensemble after the last update (data RMSE)")
            rule = "  " + "-" * 62
            log(rule)
            log(f"  | {'ensemble':<20s} | {'mean':>12s} | {'best member':>12s} | {'':<6s} |")
            log(rule)
            for i_, (lab, mm, bb) in enumerate(_rows):
                lab = lab if isinstance(lab, str) else ("start (prior)" if lab == 0 else f"after update {lab}")
                log(f"  | {lab:<20s} | {mm:12.4f} | {bb:12.4f} | {'BEST' if i_ == _ib else '':<6s} |")
            log(rule)
        if b_ is not None and np.asarray(b_["G"]).shape == np.asarray(_G).shape \
                and b_["rmse"] < float(np.min(rmse(_G))):
            _note = f"its best ensemble (the last update gave {float(np.min(rmse(_G))):.4f})"
            Z, _G = np.asarray(b_["Z"], float), np.asarray(b_["G"], float)
        ph = phi(_G)
        save(name, Z, ph)
        # j = int(np.argmin(ph))
        _rm = rmse(_G)  # data RMSE ||g - d|| / n, the unit of every table (user 2026-12-12: no raw misfit)
        j = int(np.argmin(_rm))
        ent[name] = dict(Z=Z, phi=ph, rm=_rm, best=j, s=round(secs, 1))
        # log(f"  [{name}] best member {j}: misfit {ph[j]:.5g}, ensemble mean misfit {ph.mean():.5g} ({secs:.0f} s)")
        # _score_table(f"Data RMSE: {name} posterior", rmse(_G), j,
        #              "taken from the run above (no re-run)" if secs < 1 else f"run took {secs:.0f} s")
        _score_table(f"Data RMSE: {name} posterior", rmse(_G), j,
                     _note or ("its last update (the best it produced)" if secs < 1 else
                               f"run took {secs:.0f} s; its last update is its best"))

    def _head(title, rows):
        """One section per entrant: its method and settings (same forward and data for all), as a
        boxed table under an uppercase title so the reader sees which entrant is running."""
        # log("-" * 78)
        # log(f"  Entrant: {title}")
        # log("-" * 78)
        # for k_, v_ in rows:
        #     log(f"  {k_:<26}{v_}")
        rows = [(str(k_), str(v_)) for k_, v_ in rows]
        w0 = max([7] + [len(k_) for k_, _ in rows]); w1 = max([5] + [len(v_) for _, v_ in rows])
        rule = "  " + "-" * (w0 + w1 + 7)
        log("")
        log("\u2550" * 78)
        log(f"  COMPETITION ENTRANT: {title.upper()} NOW RUNNING")
        log("\u2550" * 78)
        log(rule); log(f"  | {'Setting':<{w0}} | {'Value':<{w1}} |"); log(rule)
        for k_, v_ in rows:
            log(f"  | {k_:<{w0}} | {v_:<{w1}} |")
        log(rule)

    _nd = int(np.asarray(d).size)
    _loc_txt = "on (Gaspari-Cohn)" if loc_w is not None else "off"
    # only: one method alone (INVERSE_PROBLEM.assimilation with competition "No"): no other entrant,
    # no refiner; its best member is the champion
    for name, Z in norne_posteriors.items():
        enter(name, Z, norne_seconds)
    order = np.argsort(np.asarray(t_idx), kind="stable")  # EnKF: data in report-step order
    _FULL = {"EKI": "Ensemble Kalman Inversion", "EnKF": "Ensemble Kalman Filter",
             "EnRML": "Ensemble Randomised Maximum Likelihood", "IES2": "Iterative Ensemble Smoother (variant 2)"}
    _ents = str(cfg.get("entrants", "aREKI"))  # competition_settings.entrants: "aREKI" (default) or "all" or a list
    _ents = None if _ents.strip().lower() == "all" else [e.strip() for e in _ents.replace(";", ",").split(",") if e.strip()]
    for m in ENSEMBLE_METHODS:
        if only is not None and m != only:
            continue
        if only is None and _ents is not None and m not in _ents:
            continue
        # EKI is aREKI with α = 1 (no adaptive step): off in the competition unless
        # competition_settings.run_eki is "Yes" (user 2026-12-12); chosen alone it still runs
        # if m == "EKI" and only is None and str(cfg.get("run_eki", "No")) != "Yes":
        #     continue
        t1 = time.time()
        _head(f"{m} ({_FULL.get(m, m)})", [
            ("data assimilation method", m),
            ("iterations", (f"not iterative: 1 forward, then an update of u = [m, S] per time step "
                            f"({cfg.get('enkf_windows', 'all')})"
                            if m == "EnKF" else int(cfg.get("max_iter", 10)))),
            ("ensemble size", len(prior)),
            ("data points in D", _nd),
            ("localisation", _loc_txt),
            ("forward", "surrogate (all report steps)"),
        ])
        _tk = [time.time(), 0]

        def _it_time(k, msg, *_a, _m=m):
            # one line per iteration (EnKF: per window; IES2: per trial step and its start): its time,
            # forward + update; counted here, as IES2 calls back more than once per outer iteration
            now = time.time()
            if "terminating" in str(msg):  # a stop message, no forward behind it
                return
            if str(msg).startswith("iES2 start"):
                log(f"    {_m} start (prior forward): {now - _tk[0]:.0f} s")
            else:
                _tk[1] += 1
                if _m == "EnKF" and _tk[1] > 1 and _tk[1] % 25:  # every 25th step (200 report steps)
                    return
                if _m == "EnKF":
                    _a0 = 1 if _tk[1] == 1 else max(2, _tk[1] - 24)
                    _span = f"time step {_tk[1]}" if _a0 == _tk[1] else f"time steps {_a0}-{_tk[1]}"
                    _what = "the one surrogate forward + update" if _tk[1] == 1 else "updates only, no forward"
                    log(f"    EnKF {_span}: {now - _tk[0]:.0f} s ({_what})")
                else:
                    _w = "step" if _m == "IES2" else "iteration"
                    # log(f"    {_m} {_w} {_tk[1]}: {now - _tk[0]:.0f} s (surrogate forward + update)")
                    log(f"      iteration time: {now - _tk[0]:.0f} s (surrogate forward + update, {_m} {_w} {_tk[1]})")
            _tk[0] = now
        # Norne: covariance localisation only (Gaspari-Cohn, _loc_kw), no inflation (history_match's
        # default RTPS 0.5 is switched off for every ensemble entrant)
        _cur[0] = m
        try:
            if m == "EnKF":
                # one assimilation window per report step (rule 2026-12-11: EnKF assimilates every
                # step, 10 for Norne); enkf_windows: a number merges steps into that many windows
                ts = np.asarray(t_idx)[order]
                nw = cfg.get("enkf_windows", "all")
                nw = len(np.unique(ts)) if str(nw).lower() == "all" else int(nw)
                r = history_match(prior, lambda Z: fwd(Z)[:, order], d[order], Cd[order], method=m,
                                  n_assim=nw, n_times=ts, bounds=(lo, hi), seed=0, callback=_it_time,
                                  enkf_one_forward=True, inflation=None, **_loc_kw(m))  # one forward, windows in a roll
            else:
                # IES2 runs its own outer/inner loop (iES.m): capped at max_iter trial steps (forwards)
                _x = {"ies2": {"max_steps": int(cfg.get("max_iter", 10))}} if m == "IES2" else {}
                r = history_match(prior, fwd, d, Cd, method=m, max_iter=int(cfg.get("max_iter", 10)),
                                  bounds=(lo, hi), seed=0, callback=_it_time, inflation=None, **_x, **_loc_kw(m))
            for line in r.log[-3:]:
                log(f"    {m}: {line}")
            enter(m, r.ensembles[-1], time.time() - t1)
        except Exception as ex:  # one method failing does not stop the competition
            log(f"  [{m}] failed: {type(ex).__name__}: {ex}")
    # 2026-12-17 (user): Bayesian samplers from the prior, alone (assimilation SMC, pCN or MCMC with competition
    # "No") or named in competition_settings.entrants: tempered SMC with pCN moves (Kantas, Beskos & Jasra; Beskos,
    # Jasra, Law et al.), pCN-MCMC and random-walk MCMC, in the prior-ensemble subspace (prior = N(0, I)), each
    # on the same surrogate forward, data and Cd as aREKI.  Budgets: competition_settings smc_temps (12; user 2026-12-17: 25 tried, reached t = 1 but the mean was worse in NVRS-CUDA, 0.121 vs 0.060),
    # smc_moves (2), mcmc_steps (25); about 25 surrogate forwards each (user).  The final particles are the posterior (not the best forwarded ensemble).
    # (user 2026-12-17) model error for the samplers: the Bayesian approximation-error approach (Kaipio &
    # Somersalo).  d = G_sur(m) + e_model + eps, e_model ~ N(b, C_m), eps ~ N(0, C_d), so
    #   Phi(m) = 1/2 (d - G_sur(m) - b)^T (C_d + C_m)^-1 (d - G_sur(m) - b).
    # b and C_m come from residuals r = G_nvrs - G_sur on prior members (one NVRS-CUDA run each, cached in
    # RESULTS/MODEL_ERROR); C_m = lam diag(var r) + (1 - lam) U U^T (U the centred residuals / sqrt(n - 1)),
    # inverted by Woodbury.  Off unless competition_settings.model_error is "Yes".  The samplers use it; the
    # tables, champion picks and NVRS-CUDA checks keep the plain data RMSE.
    phi_s = phi
    _me_on = str(cfg.get("model_error", "Yes")).lower() in ("yes", "true", "1")  # (user 2026-12-17: always C_m) was "No"
    if phi_full is not None:
        # the same C_d + C_m as aREKI's update; the mean residual is already in the forward
        phi_s = phi_full
        log("  samplers: misfit with aREKI's error covariance C_d + C_m")
    elif _me_on and any((only == m_) or (only is None and _ents is not None and m_ in _ents) for m_ in SAMPLERS):
        try:
            phi_s = _model_error_phi(prior, prior_G, forward, clip, d, Cd, nvrs, hm_dir, cfg, log, write, me_pairs)
        except Exception as ex:
            import traceback
            log(f"  model error not built ({type(ex).__name__}: {ex}); the samplers use C_d alone")
            log(traceback.format_exc())
            phi_s = phi
    for m in SAMPLERS:
        if only is not None and m != only:
            continue
        if only is None and (_ents is None or m not in _ents):
            continue
        from resopt.hm.sampling import smc_pcn_from_prior, chains_from_prior
        _sub = Subspace(prior)
        _X0 = _sub.coords(prior)
        _nf = [0]
        _hist = []

        def _g(Xi, _s=_sub):
            _nf[0] += 1
            return np.asarray(forward(clip(_s.z(Xi))), float)

        def _cb(msg, _m=m):
            log(f"    {_m}: {msg}  [{time.time() - t1:.0f} s]")
        t1 = time.time()
        _head(f"{m} ({_SFULL[m]})", [
            ("method", _SFULL[m]), ("starts from", "the prior ensemble (its members are N(0, I) draws in the subspace)"),
            ("subspace", f"{_sub.r} prior-ensemble directions"), ("particles / chains", len(prior)),
            ("budget", (f"up to {int(cfg.get('smc_temps', 12))} temperatures x {int(cfg.get('smc_moves', 2))} pCN moves"
                        if m == "SMC" else f"{int(cfg.get('mcmc_steps', 25))} steps")),
            ("data points in D", _nd), ("forward", "surrogate (all report steps)")])
        try:
            G0 = np.asarray(prior_G, float) if prior_G is not None else None
            if m == "SMC":
                # r_ = smc_pcn_from_prior(_g, phi_s, _X0, max_temps=int(cfg.get("smc_temps", 12)),
                #                         n_mutate=int(cfg.get("smc_moves", 2)), callback=_cb, G0=G0)
                # (user 2026-12-17) smc_target (pCN acceptance the step adapts to) and smc_beta_min (step floor)
                r_ = smc_pcn_from_prior(_g, phi_s, _X0, max_temps=int(cfg.get("smc_temps", 12)),
                                        n_mutate=int(cfg.get("smc_moves", 2)), callback=_cb, G0=G0,
                                        target=float(cfg.get("smc_target", 0.25)),
                                        beta_min=float(cfg.get("smc_beta_min", 0.002)))
                _txt = (f"reached t = 1 (the posterior) after {len(r_.temps) - 1} temperatures" if r_.t_final >= 1
                        else f"stopped at t = {r_.t_final:.3e} after {len(r_.temps) - 1} temperatures: the tempered "
                             f"posterior N(0, I) exp(-t Phi), not yet the full posterior")
                _extra = dict(temps=r_.temps, accept=r_.accept, ess=r_.ess, t_final=r_.t_final)
            else:
                r_ = chains_from_prior(_g, phi_s, _X0, kind=("pCN" if m == "pCN" else "RW"),
                                       n_steps=int(cfg.get("mcmc_steps", 25)), callback=_cb, G0=G0)
                _txt = f"{len(r_.accept)} steps, mean acceptance {np.mean(r_.accept):.2f}"
                _extra = dict(accept=r_.accept)
            log(f"    {m}: {_txt}; {_nf[0]} surrogate forwards of {len(prior)} members, {time.time() - t1:.0f} s")
            _Zf = clip(_sub.z(r_.Xi))
            # the final particles and their data: enter() uses them without another forward
            _bt[m] = dict(rmse=np.inf, Z=None, G=None, hist=[], lastZ=_Zf, lastG=r_.G)
            if write:
                np.savez_compressed(out / f"{m}_particles.npz", G=np.asarray(r_.G, np.float32), Phi=r_.Phi, Xi=np.asarray(r_.Xi, np.float32),
                                    ancestor=np.asarray(getattr(r_, "anc", [])), n_ancestors=np.asarray(getattr(r_, "n_anc", [])),
                                    temps=np.asarray(getattr(r_, "temps", [])))
            _SAMPLER_INFO[m] = dict(note=_txt, n_forward=_nf[0], secs=round(time.time() - t1, 1),
                                    mean_phi=r_.history, **_extra)
            enter(m, _Zf, time.time() - t1)
            if write:
                json.dump(_SAMPLER_INFO[m], open(out / f"{m}_trace.json", "w"), indent=1, default=float)
        except Exception as ex:
            import traceback
            log(f"  [{m}] failed: {type(ex).__name__}: {ex}")
            log(traceback.format_exc())
    sub = Subspace(prior)
    t1 = time.time()
    # _run_rml = only is None or only == "RML"
    # RML (per-sample L-BFGS, ~80 padded forwards on Norne) is off in the competition unless
    # competition_settings.run_rml is "Yes"; chosen alone (assimilation: RML) it still runs
    # _run_rml = (only is None and str(cfg.get("run_rml", "No")) == "Yes") or only == "RML"
    _run_rml = False  # RML removed everywhere (user 2026-12-12); its code stays below, never run
    if _run_rml:
        _head("RML (Randomised Maximum Likelihood, Gauss-Newton per sample)", [
            ("samples", int(cfg.get("rml_samples", 10))), ("iterations", int(cfg.get("rml_iters", 6))),
            ("subspace size k", int(cfg.get("k", 30))), ("data points in D", _nd),
            ("forward", "surrogate (all report steps)")])
        try:
            t = Target(sub, prior.mean(0), fwd, d, sd)
            _, S, _ = rml(t, k=int(cfg.get("k", 30)), n=int(cfg.get("rml_samples", 10)),
                          iters=int(cfg.get("rml_iters", 6)), log=log)
            enter("RML", t.z(S), time.time() - t1)
        except Exception as ex:
            log(f"  [RML] failed: {type(ex).__name__}: {ex}")
    n_nvrs = [0]

    def _check_local(z, tag):
        if nvrs is None or n_nvrs[0] >= MAX_NVRS:
            return None
        n_nvrs[0] += 1
        t1 = time.time()
        try:
            g = np.asarray(nvrs(clip(z)[0], tag), float).ravel()
            v = float(phi(g[None])[0])
            # log(f"  NVRS-CUDA run {n_nvrs[0]}/{MAX_NVRS} [{tag}]: misfit {v:.5g} ({time.time() - t1:.0f} s)")
            # the data RMSE of the tables (||g - d|| / n) next to the raw misfit
            _rn = float(np.linalg.norm(g - np.asarray(d).ravel()) / np.asarray(d).size)
            log(f"  NVRS-CUDA run {n_nvrs[0]}/{MAX_NVRS} [{tag}]: data RMSE {_rn:.4f} ({time.time() - t1:.0f} s)")
            # return v
            return _rn  # ranked on the data RMSE it prints
        except Exception as ex:
            log(f"  NVRS-CUDA run {n_nvrs[0]}/{MAX_NVRS} [{tag}] failed: {type(ex).__name__}: {ex}")
            return None

    def check(z, tag):
        """One NVRS-CUDA run of z: its data misfit, or None (no NVRS, a failure or the budget spent).
        Under torchrun only rank 0 runs NVRS (nvrs is None elsewhere); its answer is broadcast so every
        rank picks the same best of the best and runs the same L-BFGS (the forward is collective)."""
        v = _check_local(z, tag)
        try:
            import torch.distributed as _td
            if _td.is_available() and _td.is_initialized() and _td.get_world_size() > 1:
                box = [v, n_nvrs[0]]
                _td.broadcast_object_list(box, src=0)
                v, n_nvrs[0] = box
        except ImportError:
            pass
        return v

    for k, v in ent.items():  # one NVRS run per method: its best member
        v["nvrs"] = check(v["Z"][v["best"]], k)
    # key = lambda k: (ent[k]["nvrs"] is None, ent[k]["nvrs"] if ent[k]["nvrs"] is not None else ent[k]["phi"][ent[k]["best"]])  # noqa: E731
    key = lambda k: (ent[k]["nvrs"] is None, ent[k]["nvrs"] if ent[k]["nvrs"] is not None else ent[k]["rm"][ent[k]["best"]])  # noqa: E731
    order_m = sorted(ent, key=key)
    if truth is not None:  # synthetic case: data RMSE and rock SSIM to the true model, by summed rank
        for k in ent:
            ent[k]["ssim"], ent[k]["ssim_parts"] = rock_ssim(ent[k]["Z"][ent[k]["best"]], truth, layout, parts=True)
        order_m = rank_rmse_ssim(order_m, lambda k: key(k)[1], lambda k: ent[k]["ssim"], "method", log,
                                 parts=lambda k: ent[k]["ssim_parts"])
    bob = order_m[0]
    z_bob = ent[bob]["Z"][ent[bob]["best"]]
    rows = [(ent[bob]["rm"][ent[bob]["best"]], bob)]
    log("  best member of each method (data RMSE: surrogate | NVRS-CUDA):")
    for k in order_m:
        nv = ent[k]["nvrs"]
        log(f"    {k:6s} {ent[k]['rm'][ent[k]['best']]:.4f} | {'-' if nv is None else f'{nv:.4f}'}")
    _nvb = ent[bob]["nvrs"]
    # log(f"  best of the best: {bob} (NVRS-CUDA data RMSE {'-' if _nvb is None else f'{_nvb:.4f}'}); refining it with L-BFGS "
    #     f"(at most {int(cfg.get('lbfgs_iters', 100))} iterations)")
    log(f"  best of the best: {bob} (NVRS-CUDA data RMSE {'-' if _nvb is None else f'{_nvb:.4f}'})")

    t = Target(sub, z_bob, fwd, d, sd)
    ens_xi = sub.coords(ent[bob]["Z"])
    ref = {}
    runs = {"L-BFGS": lambda: lbfgs_torch(t, int(cfg.get("k", 30)), int(cfg.get("lbfgs_iters", 100)), log=log, gradient=str(cfg.get("lbfgs_gradient", "central")))}
    for m in (REFINERS if only is None else ()):  # a method alone is not refined
        t1, n0 = time.time(), t.n_fwd
        try:
            x, S, h = runs[m]()
            z = clip(t.z(x))[0]
            _gz = fwd(z[None])
            ph = float(phi(_gz)[0])
            ref[m] = dict(z=z, phi=ph, rm=float(rmse(_gz)[0]), s=round(time.time() - t1, 1),
                          n_forward=t.n_fwd - n0, nvrs=None)
            if write and os.environ.get("NORNE_HM_SAVE_ENTRANTS", "0") == "1":  # champion only by default
                np.savez_compressed(out / f"refine_{m.replace('-', '')}.npz", z=z.astype(np.float32),
                                    sample=np.zeros(0) if S is None else clip(t.z(S)).astype(np.float32),
                                    history=np.asarray(h, float))
            log(f"  [{m}] surrogate data RMSE {ref[m]['rm']:.4f} ({ref[m]['n_forward']} forward runs, {ref[m]['s']:.0f} s)")
        except Exception as ex:
            log(f"  [{m}] failed: {type(ex).__name__}: {ex}")
    for m in ref:  # one NVRS run per refiner
        ref[m]["nvrs"] = check(ref[m]["z"][None], m)
    # cand = {m: (ref[m]["nvrs"], ref[m]["phi"], ref[m]["z"]) for m in ref}
    # cand["best of the best"] = (ent[bob]["nvrs"], rows[0][0], z_bob)
    # (NVRS-CUDA data RMSE, surrogate data RMSE, z); the raw misfit is kept apart for the figures
    cand = {m: (ref[m]["nvrs"], ref[m]["rm"], ref[m]["z"]) for m in ref}
    cand["best of the best"] = (ent[bob]["nvrs"], rows[0][0], z_bob)
    _cphi = {m: ref[m]["phi"] for m in ref}
    _cphi["best of the best"] = float(ent[bob]["phi"][ent[bob]["best"]])
    # champ = min(cand, key=lambda m: (cand[m][0] is None, cand[m][0] if cand[m][0] is not None else cand[m][1]))
    _mis = lambda m: cand[m][0] if cand[m][0] is not None else cand[m][1]  # noqa: E731
    champ = min(cand, key=lambda m: (cand[m][0] is None, _mis(m)))
    if truth is not None:
        _ssp = {m: rock_ssim(cand[m][2], truth, layout, parts=True) for m in cand}
        _ss = {m: _ssp[m][0] for m in cand}
        champ = rank_rmse_ssim(list(cand), _mis, lambda m: _ss[m], "candidate", log,
                               parts=lambda m: _ssp[m][1])[0]
    nv_ch, rm_ch, z_ch = cand[champ]
    ph_ch = _cphi[champ]
    log(f"  champion: {champ} (from the {bob} best member): data RMSE NVRS-CUDA "
        f"{'-' if nv_ch is None else f'{nv_ch:.4f}'}, surrogate {rm_ch:.4f}; "
        f"{n_nvrs[0]} NVRS-CUDA runs, {time.time() - t0:.0f} s in all")

    # ── the second champion (user 2026-12-13): the ensemble mean of the best method, and the mean refined by
    #    L-BFGS; the lower NVRS-CUDA data RMSE of the two wins (2 more NVRS-CUDA runs). It is the HM's MEAN.
    z_mean = clip(np.asarray(ent[bob]["Z"], float).mean(0)[None])[0]
    rm_mean = float(rmse(fwd(z_mean[None]))[0])
    candm = {"mean": (check(z_mean[None], f"{bob} mean"), rm_mean, z_mean)}
    if only is None and "L-BFGS" in REFINERS:
        try:
            tm = Target(sub, z_mean, fwd, d, sd)
            log(f"  refining the {bob} ensemble mean with L-BFGS (at most {int(cfg.get('lbfgs_iters', 100))} iterations)")
            xm, _, _ = lbfgs_torch(tm, int(cfg.get("k", 30)), int(cfg.get("lbfgs_iters", 100)), log=log,
                                   gradient=str(cfg.get("lbfgs_gradient", "central")))
            zm = clip(tm.z(xm))[0]
            candm["mean + L-BFGS"] = (check(zm[None], "mean L-BFGS"), float(rmse(fwd(zm[None]))[0]), zm)
        except Exception as ex:
            log(f"  [mean + L-BFGS] failed: {type(ex).__name__}: {ex}")
    _mism = lambda m: candm[m][0] if candm[m][0] is not None else candm[m][1]  # noqa: E731
    champ_m = min(candm, key=lambda m: (candm[m][0] is None, _mism(m)))
    nv_m, rm_m, z_m = candm[champ_m]
    _f = lambda v: "-" if v is None else f"{v:.4f}"  # noqa: E731
    log("  " + "-" * 66)
    log(f"  | {'champion pair':<16} | {'candidate':<18} | {'surrogate RMSE':>14} | {'NVRS-CUDA RMSE':>14} |")
    log("  " + "-" * 66)
    for lab, cd, win in (("BEST", cand, champ), ("MEAN", candm, champ_m)):
        for m in cd:
            log(f"  | {lab:<16} | {m + (' *' if m == win else ''):<18} | {_f(cd[m][1]):>14} | {_f(cd[m][0]):>14} |")
    log("  " + "-" * 66)
    log(f"  two champions: BEST = {champ}, MEAN = {champ_m} (* the winner of each pair, by NVRS-CUDA data RMSE)")
    # (2026-12-16) the two champions against each other on NVRS-CUDA: the 12-16 run kept the surrogate's best
    # member as BEST (NVRS-CUDA RMSE 0.187, 128 completions at 0 mD) while the MEAN was 3 times better (0.058)
    _ov = {"BEST": nv_ch, "MEAN": nv_m}
    _ov = {k: v for k, v in _ov.items() if v is not None}
    overall = min(_ov, key=_ov.get) if _ov else "BEST"
    log(f"  overall champion by NVRS-CUDA data RMSE: {overall} "
        + ", ".join(f"{k} {v:.4f}" for k, v in _ov.items()))

    # each method's mean model (and the prior's), one batched surrogate forward on every rank
    _mn = ["prior"] + list(ent)
    _phm = phi(fwd(np.vstack([np.asarray(prior, float).mean(0)] + [np.asarray(ent[k]["Z"], float).mean(0)
                                                                   for k in ent])))
    mean_phi = dict(zip(_mn, map(float, _phm)))
    summary = dict(prior=dict(best=float(ph0.min()), mean=float(ph0.mean())), nvrs_runs=n_nvrs[0],
                   methods={k: dict(best_member=v["best"], best=float(v["phi"][v["best"]]), nvrs=v["nvrs"],
                                    mean=float(v["phi"].mean()), s=v["s"]) for k, v in ent.items()},
                   best_of_best=dict(method=bob, rmse=float(rows[0][0]), nvrs_rmse=ent[bob]["nvrs"]),
                   refiners={k: dict(misfit=v["phi"], nvrs=v["nvrs"], s=v["s"], n_forward=v["n_forward"])
                             for k, v in ref.items()},
                   champion=dict(method=champ, misfit=float(ph_ch), nvrs=nv_ch),
                   overall_champion=dict(pick=overall, nvrs={k: float(v) for k, v in _ov.items()}),
                   champion_mean=dict(method=champ_m, nvrs=nv_m, surrogate=float(rm_m),
                                      candidates={m: dict(nvrs=v[0], surrogate=v[1]) for m, v in candm.items()}),
                   # data RMSE ||g - d|| / n everywhere (NVRS-CUDA values above are RMSE already)
                   rmse=dict(prior=dict(best=float(_R0.min()), mean=float(_R0.mean())),
                             methods={k: dict(best=float(v["rm"][v["best"]]), mean=float(np.mean(v["rm"])),
                                              nvrs=v["nvrs"]) for k, v in ent.items()},
                             refiners={k: dict(surrogate=v["rm"], nvrs=v["nvrs"]) for k, v in ref.items()},
                             champion=dict(method=champ, surrogate=float(rm_ch), nvrs=nv_ch)))
    if write:
        (out / "competition.json").write_text(json.dumps(summary, indent=1, default=float))
        try:  # figures for the HM page: RMSE per method and the champion's rock (no truth: a field case has none)
            _figures(Path(hm_dir), ph0, {**ent, "_prior_Z": _prior_keep}, champ, bob, float(ph_ch), z_ch, layout,
                     int(np.asarray(d).size), log, mean_phi=mean_phi, truth=truth)
        except Exception as _ex:  # a figure never stops the history match
            log(f"  competition figures skipped: {type(_ex).__name__}: {_ex}")
        model, o = {}, 0
        # (2026-12-16, user: "the worse champion is being picked") CHAMPION_RESERVOIR_MODEL is the overall
        # winner by NVRS-CUDA data RMSE, the mean when it beats the best member; BEST stays the best member
        z_save = z_m if overall == "MEAN" else z_ch
        for key, n in layout:
            # model[key] = z_ch[o:o + n].reshape(-1, 1)
            model[key] = z_save[o:o + n].reshape(-1, 1)
            o += n
        cdir = Path(hm_dir) / "CHAMPION_RESERVOIR_MODEL"
        cdir.mkdir(parents=True, exist_ok=True)
        with gzip.open(cdir / "CHAMPION_RESERVOIR_MODEL.pkl.gz", "wb") as f:
            pickle.dump(model, f)
        post, o = {}, 0
        for key, n in layout:  # (n_cells, members), as the HM keeps its ensembles
            post[key] = ent[bob]["Z"][:, o:o + n].T.astype(np.float32)
            o += n
        pdir = Path(hm_dir) / "POSTERIOR_ENSEMBLE"
        pdir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pdir / "posterior_ensemble.npz", method=np.array(bob), **post)
        model_m, o = {}, 0
        for key, n in layout:
            model_m[key] = z_m[o:o + n].reshape(-1, 1)
            o += n
        mdir = Path(hm_dir) / "MEAN_CHAMPION_RESERVOIR_MODEL"
        mdir.mkdir(parents=True, exist_ok=True)
        with gzip.open(mdir / "MEAN_CHAMPION_RESERVOIR_MODEL.pkl.gz", "wb") as f:
            pickle.dump(model_m, f)
    summary["_z_mean_champion"] = z_m   # not in competition.json (written above); the HM's MEAN
    summary["_overall"] = overall        # BEST or MEAN: which one CHAMPION_RESERVOIR_MODEL holds
    summary["_prior_G"] = _G0            # (2026-12-17) the prior's forward, for the prior panel when a sampler runs alone
    return z_ch, ent[bob]["Z"], summary
