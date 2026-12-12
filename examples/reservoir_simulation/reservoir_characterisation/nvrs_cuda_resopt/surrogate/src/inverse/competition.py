# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: Clement Etienam
"""History-matching competition on the Norne surrogate.

1. Entrants, all from the same prior ensemble, the same forward model (the trained surrogate and
   its well model) and the same data (WOPR, WWPR, WGPR; zero points removed; Norne's row scaling
   and Cd):
       aREKI and ES-MDA exactly as the Norne code runs them (inverse/history_matching.py loop),
       and on top EKI, EnKF, EnRML, IES, IES2 (resopt.hm.ensemble), RML and DGN (resopt.hm.refine, from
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

ENSEMBLE_METHODS = ("EKI", "EnKF", "EnRML", "IES", "IES2")   # on top of Norne's aREKI and ES-MDA
# rule (2026-12-11): the best of the best goes to L-BFGS alone (no pCN-MCMC, no SMC), at most 100 iterations
REFINERS = ("L-BFGS",)


def lbfgs_torch(t, k=30, iters=40, h=0.05, log=print):
    """torch.optim.LBFGS (strong Wolfe) on the k leading subspace coordinates of the target's
    -log posterior; the gradient by central differences, all 2k+1 runs in one forward batch."""
    import torch
    from resopt.hm.refine import _embed
    k = min(k, t.sub.r)
    emb = _embed(t, k)
    e = torch.zeros(k, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([e], lr=1.0, max_iter=int(iters), history_size=10, line_search_fn="strong_wolfe")
    hist, best = [], [np.inf, np.zeros(k)]
    eye = np.eye(k)

    def closure():
        opt.zero_grad()
        en = e.detach().cpu().numpy()
        f = t.nlp(emb(np.vstack([en, en + h * eye, en - h * eye])))
        hist.append(float(f[0]))
        if f[0] < best[0]:
            best[0], best[1] = float(f[0]), en.copy()
        e.grad = torch.as_tensor((f[1:k + 1] - f[k + 1:]) / (2 * h), dtype=torch.float64)
        return torch.as_tensor(float(f[0]), dtype=torch.float64)
    opt.step(closure)
    log(f"    L-BFGS (torch): -log posterior {hist[0]:.5g} -> {best[0]:.5g} in {len(hist)} evaluations")
    return emb(best[1][None])[0], None, hist


MAX_NVRS = 10   # 9 entrants' best members (7 ensemble methods, RML, DGN) + the L-BFGS result


def run_competition(prior, norne_posteriors, forward, d, Cd_diag, bounds, t_idx, layout, hm_dir, cfg=None,
                    log=print, write=True, nvrs=None, loc_w=None):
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
    from resopt.hm.refine import Target, rml, dgn
    from resopt.hm.sampling import Subspace

    cfg = dict(cfg or {})
    d, Cd = np.asarray(d, float).ravel(), np.asarray(Cd_diag, float).ravel()
    sd = np.sqrt(Cd)
    lo, hi = bounds
    clip = lambda Z: np.clip(np.atleast_2d(Z), lo, hi)  # noqa: E731
    fwd = lambda Z: forward(clip(Z))  # noqa: E731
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

    prior = np.asarray(prior, float)
    t0 = time.time()
    ph0 = phi(fwd(prior))
    save("prior", prior, ph0)
    log(f"  competition: prior best misfit {ph0.min():.5g}, mean {ph0.mean():.5g} ({len(prior)} members, "
        f"{d.size} data, {prior.shape[1]} parameters)")
    ent = {}

    def enter(name, Z, secs):
        Z = clip(Z)
        ph = phi(fwd(Z))
        save(name, Z, ph)
        j = int(np.argmin(ph))
        ent[name] = dict(Z=Z, phi=ph, best=j, s=round(secs, 1))
        log(f"  [{name}] best member {j}: misfit {ph[j]:.5g}, ensemble mean misfit {ph.mean():.5g} ({secs:.0f} s)")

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
    for name, Z in norne_posteriors.items():
        enter(name, Z, 0.0)
    order = np.argsort(np.asarray(t_idx), kind="stable")  # EnKF: data in report-step order
    _FULL = {"EKI": "Ensemble Kalman Inversion", "EnKF": "Ensemble Kalman Filter",
             "EnRML": "Ensemble Randomised Maximum Likelihood", "IES": "Iterative Ensemble Smoother",
             "IES2": "Iterative Ensemble Smoother (variant 2)"}
    for m in ENSEMBLE_METHODS:
        t1 = time.time()
        _head(f"{m} ({_FULL.get(m, m)})", [
            ("data assimilation method", m),
            ("iterations", (f"one update per assimilation window ({cfg.get('enkf_windows', 'all')})"
                            if m == "EnKF" else int(cfg.get("max_iter", 10)))),
            ("ensemble size", len(prior)),
            ("data points in D", _nd),
            ("localisation", _loc_txt),
            ("forward", "surrogate (all report steps)"),
        ])
        try:
            if m == "EnKF":
                # one assimilation window per report step (rule 2026-12-11: EnKF assimilates every
                # step, 10 for Norne); enkf_windows: a number merges steps into that many windows
                ts = np.asarray(t_idx)[order]
                nw = cfg.get("enkf_windows", "all")
                nw = len(np.unique(ts)) if str(nw).lower() == "all" else int(nw)
                r = history_match(prior, lambda Z: fwd(Z)[:, order], d[order], Cd[order], method=m,
                                  n_assim=nw, n_times=ts, bounds=(lo, hi), seed=0, **_loc_kw(m))
            else:
                r = history_match(prior, fwd, d, Cd, method=m, max_iter=int(cfg.get("max_iter", 10)),
                                  bounds=(lo, hi), seed=0, **_loc_kw(m))
            for line in r.log[-3:]:
                log(f"    {m}: {line}")
            enter(m, r.ensembles[-1], time.time() - t1)
        except Exception as ex:  # one method failing does not stop the competition
            log(f"  [{m}] failed: {type(ex).__name__}: {ex}")
    sub = Subspace(prior)
    t1 = time.time()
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
    t1 = time.time()
    _head("DGN (Distributed Gauss-Newton, Gao et al. 2017)", [
        ("samples", int(cfg.get("dgn_samples", 10))), ("iterations", int(cfg.get("dgn_iters", 6))),
        ("subspace size k", int(cfg.get("k", 30))), ("data points in D", _nd),
        ("forward", "surrogate (all report steps)")])
    try:  # Distributed Gauss-Newton (Gao et al. 2017) on the same RML objectives
        t = Target(sub, prior.mean(0), fwd, d, sd)
        _, S, _ = dgn(t, k=int(cfg.get("k", 30)), n=int(cfg.get("dgn_samples", 10)),
                      iters=int(cfg.get("dgn_iters", 6)), log=log)
        enter("DGN", t.z(S), time.time() - t1)
    except Exception as ex:
        log(f"  [DGN] failed: {type(ex).__name__}: {ex}")

    n_nvrs = [0]

    def _check_local(z, tag):
        if nvrs is None or n_nvrs[0] >= MAX_NVRS:
            return None
        n_nvrs[0] += 1
        t1 = time.time()
        try:
            g = np.asarray(nvrs(clip(z)[0], tag), float).ravel()
            v = float(phi(g[None])[0])
            log(f"  NVRS-CUDA run {n_nvrs[0]}/{MAX_NVRS} [{tag}]: misfit {v:.5g} ({time.time() - t1:.0f} s)")
            return v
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
    key = lambda k: (ent[k]["nvrs"] is None, ent[k]["nvrs"] if ent[k]["nvrs"] is not None else ent[k]["phi"][ent[k]["best"]])  # noqa: E731
    order_m = sorted(ent, key=key)
    bob = order_m[0]
    z_bob = ent[bob]["Z"][ent[bob]["best"]]
    rows = [(ent[bob]["phi"][ent[bob]["best"]], bob)]
    log("  best member of each method (data misfit: surrogate | NVRS-CUDA):")
    for k in order_m:
        nv = ent[k]["nvrs"]
        log(f"    {k:6s} {ent[k]['phi'][ent[k]['best']]:.5g} | {'-' if nv is None else f'{nv:.5g}'}")
    log(f"  best of the best: {bob} (NVRS {ent[bob]['nvrs']}); refining it with L-BFGS "
        f"(at most {int(cfg.get('lbfgs_iters', 100))} iterations)")

    t = Target(sub, z_bob, fwd, d, sd)
    ens_xi = sub.coords(ent[bob]["Z"])
    ref = {}
    runs = {"L-BFGS": lambda: lbfgs_torch(t, int(cfg.get("k", 30)), int(cfg.get("lbfgs_iters", 100)), log=log)}
    for m in REFINERS:
        t1, n0 = time.time(), t.n_fwd
        try:
            x, S, h = runs[m]()
            z = clip(t.z(x))[0]
            ph = float(phi(fwd(z[None]))[0])
            ref[m] = dict(z=z, phi=ph, s=round(time.time() - t1, 1), n_forward=t.n_fwd - n0, nvrs=None)
            if write and os.environ.get("NORNE_HM_SAVE_ENTRANTS", "0") == "1":  # champion only by default
                np.savez_compressed(out / f"refine_{m.replace('-', '')}.npz", z=z.astype(np.float32),
                                    sample=np.zeros(0) if S is None else clip(t.z(S)).astype(np.float32),
                                    history=np.asarray(h, float))
            log(f"  [{m}] misfit {ph:.5g} ({ref[m]['n_forward']} forward runs, {ref[m]['s']:.0f} s)")
        except Exception as ex:
            log(f"  [{m}] failed: {type(ex).__name__}: {ex}")
    for m in ref:  # one NVRS run per refiner
        ref[m]["nvrs"] = check(ref[m]["z"][None], m)
    cand = {m: (ref[m]["nvrs"], ref[m]["phi"], ref[m]["z"]) for m in ref}
    cand["best of the best"] = (ent[bob]["nvrs"], rows[0][0], z_bob)
    champ = min(cand, key=lambda m: (cand[m][0] is None, cand[m][0] if cand[m][0] is not None else cand[m][1]))
    nv_ch, ph_ch, z_ch = cand[champ]
    log(f"  champion: {champ} (from the {bob} best member): NVRS misfit {nv_ch}, surrogate {ph_ch:.5g}; "
        f"{n_nvrs[0]} NVRS-CUDA runs, {time.time() - t0:.0f} s in all")

    summary = dict(prior=dict(best=float(ph0.min()), mean=float(ph0.mean())), nvrs_runs=n_nvrs[0],
                   methods={k: dict(best_member=v["best"], best=float(v["phi"][v["best"]]), nvrs=v["nvrs"],
                                    mean=float(v["phi"].mean()), s=v["s"]) for k, v in ent.items()},
                   best_of_best=dict(method=bob, misfit=float(rows[0][0]), nvrs=ent[bob]["nvrs"]),
                   refiners={k: dict(misfit=v["phi"], nvrs=v["nvrs"], s=v["s"], n_forward=v["n_forward"])
                             for k, v in ref.items()},
                   champion=dict(method=champ, misfit=float(ph_ch), nvrs=nv_ch))
    if write:
        (out / "competition.json").write_text(json.dumps(summary, indent=1))
        model, o = {}, 0
        for key, n in layout:
            model[key] = z_ch[o:o + n].reshape(-1, 1)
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
    return z_ch, ent[bob]["Z"], summary
