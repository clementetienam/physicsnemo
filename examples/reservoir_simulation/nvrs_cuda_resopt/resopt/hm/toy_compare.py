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

"""Every history-matching method of resopt on one small channel problem, with maps.

    python -m resopt.hm.toy_compare --out runs/toy_hm

Problem
  ln k on a 24 x 24 grid; prior: 2-3 sinuous sand channels (ln k ~ 5) in shale (ln k ~ 1), a
  non-Gaussian, bimodal density.  Forward model: steady single-phase Darcy flow (two-point
  fluxes, harmonic transmissibility), p = 0 on the left and right edges, no flow top and bottom;
  16 wells on a 4 x 4 pattern, each injected in turn (unit rate) while the pressure is read at all
  16: 256 data, nonlinear in ln k.  Noise 2 % of each datum plus a floor.  Solved in torch
  (float64), so reverse mode gives the exact adjoint gradient.

Methods (the resopt code itself)
  ensemble, in the VCAE latent space:  EKI, aREKI, ES-MDA, IES (Evensen 2019), IES2 (Luo 2015),
                                        EnRML, DGN
  sampling, prior-ensemble subspace of the latent space:  pCN-MCMC, SMC
  gradient, grid space (ln k in every cell):  RML (perturbed data, prior term from the ensemble
                                              std), ADJOINT (deterministic, TV + discrepancy)
  HYBRID: IES2 -> pCN -> SMC -> ADJOINT, each stage started from the previous stage's MAP
MAP of an ensemble: the member of highest posterior density in the prior-ensemble subspace,
-0.5 |xi|^2 - Phi (RML: the member of lowest data misfit).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from resopt.hm.ensemble import history_match
from resopt.hm.gradient import deterministic_adjoint
from resopt.hm.param import make
from resopt.hm.sampling import Subspace, pcn, smc
from resopt.hm.surrogate_hm import dgn

N_GRID = 24
WELL_IJ = [(i, j) for j in (3, 9, 14, 20) for i in (3, 9, 14, 20)]
SAND, SHALE, LO, HI = 5.0, 1.0, -1.0, 7.0


def channel_fields(n_real, n=N_GRID, seed=0):
    rng = np.random.default_rng(seed)
    I, J = np.meshgrid(np.arange(n), np.arange(n))
    out = np.empty((n_real, n * n))
    for r in range(n_real):
        f = SHALE + 0.3 * rng.standard_normal((n, n))
        for _ in range(rng.integers(2, 4)):
            y0, amp = rng.uniform(2, n - 2), rng.uniform(1, 4)
            lam, ph, w = rng.uniform(10, 25), rng.uniform(0, 2 * np.pi), rng.uniform(1.2, 2.5)
            sand = np.abs(J - (y0 + amp * np.sin(2 * np.pi * I / lam + ph))) < w
            f[sand] = SAND + 0.3 * rng.standard_normal(sand.sum())
        out[r] = f.ravel()  # natural order: i fastest
    return out


class Darcy:
    def __init__(self, n=N_GRID):
        self.n = n
        N = n * n
        c = np.arange(N).reshape(n, n)  # [j, i]
        self.ha, self.hb = torch.tensor(c[:, :-1].ravel()), torch.tensor(c[:, 1:].ravel())
        self.va, self.vb = torch.tensor(c[:-1, :].ravel()), torch.tensor(c[1:, :].ravel())
        self.bnd = torch.tensor(np.concatenate([c[:, 0], c[:, -1]]))
        self.wells = torch.tensor([c[j, i] for i, j in WELL_IJ])
        self.Q = torch.zeros(N, len(WELL_IJ), dtype=torch.float64)
        self.Q[self.wells, torch.arange(len(WELL_IJ))] = 1.0
        self.runs = 0

    def data_t(self, X):
        """X (B, n^2) ln k (torch) -> (B, 256) pressures."""
        B, N = X.shape
        k = torch.exp(X)
        th = 2 * k[:, self.ha] * k[:, self.hb] / (k[:, self.ha] + k[:, self.hb])
        tv = 2 * k[:, self.va] * k[:, self.vb] / (k[:, self.va] + k[:, self.vb])
        D = torch.zeros(B, N, dtype=X.dtype)
        D = D.index_add(1, self.ha, th).index_add(1, self.hb, th).index_add(1, self.va, tv).index_add(1, self.vb, tv)
        D = D.index_add(1, self.bnd, 2 * k[:, self.bnd])
        A = torch.diag_embed(D)
        bi = torch.arange(B)[:, None]
        ha, hb, va, vb = self.ha[None], self.hb[None], self.va[None], self.vb[None]
        A = A.index_put((bi, ha, hb), -th).index_put((bi, hb, ha), -th)
        A = A.index_put((bi, va, vb), -tv).index_put((bi, vb, va), -tv)
        P = torch.linalg.solve(A, self.Q.expand(B, N, self.Q.shape[1]))
        self.runs += B
        return P[:, self.wells, :].reshape(B, -1)

    def __call__(self, X):
        with torch.no_grad():
            return self.data_t(torch.tensor(np.atleast_2d(X), dtype=torch.float64)).numpy()

    def misfit_grad(self, d, Cd):
        dt, w = torch.tensor(d), torch.tensor(1.0 / Cd)

        def f(x):
            xt = torch.tensor(x[None], dtype=torch.float64, requires_grad=True)
            J = 0.5 * torch.sum((self.data_t(xt)[0] - dt) ** 2 * w)
            J.backward()
            return float(J.detach()), xt.grad[0].numpy().copy()
        return f


def run_case(seed=7, members=40, infl=0.5, out=None, methods=None, tag=""):
    """One truth (``seed``): every method (or those in ``methods``); returns {name: result}."""
    torch.manual_seed(0)
    n, dims = N_GRID, (N_GRID, N_GRID, 1)
    fwd = Darcy()
    want = (lambda name: True) if methods is None else (lambda name: name in methods)  # noqa: E731
    truth = channel_fields(1, seed=seed + 1000)[0]
    d_true = fwd(truth)[0]
    sd = 0.02 * np.abs(d_true) + 1e-3 * np.abs(d_true).mean()
    Cd = sd ** 2
    d = d_true + sd * np.random.default_rng(seed).standard_normal(d_true.size)
    nd = d.size
    M0 = channel_fields(members, seed=seed)
    lib = channel_fields(2000, seed=seed + 1)
    print(f"toy{tag} (truth seed {seed}): {n}x{n} channel field, {nd} data, {members} members, RTPS {infl}; "
          f"fitting the VCAE on 2000 prior fields", flush=True)
    P = make("vcae", dims, LO, HI, latent_dim=32, epochs=150).fit(lib)
    Z0 = P.encode(M0)
    sub = Subspace(Z0)
    fz = lambda Z: fwd(P.decode(Z))  # noqa: E731

    def phi_of(G):
        return 0.5 * np.sum((np.atleast_2d(G) - d) ** 2 / Cd, axis=1)

    def map_in_subspace(Z, G):
        xi = sub.coords(Z)
        return int(np.argmax(-0.5 * np.sum(xi ** 2, 1) - phi_of(G)))

    results = {}

    def record(name, M, G, hist, t0, runs0, map_idx, group):
        M = np.atleast_2d(M)
        tk = truth
        mp = M[map_idx]
        # samplers carry their MAP as an extra last row: the posterior sample is the rest
        ens = M[:-1] if (group == "sampling" or name.startswith(("HYBRID 2", "HYBRID 3"))) else M
        if len(ens) > 2:  # UQ: how often the truth lies in the posterior P10-P90 band, cell by cell
            lo_, hi_ = np.percentile(ens, 10, 0), np.percentile(ens, 90, 0)
            cov, spread = float(np.mean((tk >= lo_) & (tk <= hi_))), float(ens.std(0).mean())
        else:
            cov, spread = float("nan"), 0.0
        rec = {"group": group, "members": len(M), "wall_s": round(time.time() - t0, 1), "forward_runs": fwd.runs - runs0,
               "map_logk_rmse": float(np.sqrt(np.mean((mp - tk) ** 2))),
               "map_facies_correct": float(np.mean((mp > 3) == (tk > 3))),
               "mean_logk_rmse": float(np.sqrt(np.mean((M.mean(0) - tk) ** 2))),
               "map_data_nrmse": float(np.sqrt(np.mean(((np.atleast_2d(G)[map_idx] - d) / sd) ** 2))),
               "p10p90_coverage": cov, "spread": spread,
               "misfit_history": [float(v) for v in hist]}
        results[name] = dict(rec, M=M, map=mp)
        print(f"{name:28s} MAP ln k RMSE {rec['map_logk_rmse']:.3f}  facies {rec['map_facies_correct']:.3f}  "
              f"mean ln k RMSE {rec['mean_logk_rmse']:.3f}  MAP data NRMSE {rec['map_data_nrmse']:.2f}  "
              f"coverage {cov:.2f}  spread {spread:.2f}  {rec['forward_runs']} runs  {rec['wall_s']}s", flush=True)

    G0 = fz(Z0)
    record("Prior", P.decode(Z0), G0, [float(phi_of(G0).mean())], time.time(), fwd.runs, map_in_subspace(Z0, G0), "prior")

    ens_kw = dict(kalman="norne", inflation=("rtps", infl) if infl > 0 else None, seed=0, n_assim=4)
    for name, m, it in (("EKI", "EKI", 10), ("aREKI", "aREKI", 20), ("ES-MDA", "ESMDA", 4), ("IES", "IES", 10),
                        ("IES2", "IES2", 20), ("EnRML", "EnRML", 10)):
        if not want(name):
            continue
        t0, r0 = time.time(), fwd.runs
        res = history_match(Z0, fz, d, Cd, method=m, max_iter=it, **ens_kw)
        Z = res.ensembles[-1]
        G = fz(Z)
        record(name, P.decode(Z), G, res.misfit_mean, t0, r0, map_in_subspace(Z, G), "ensemble")

    rng = np.random.default_rng(0)
    if want("DGN"):
        t0, r0 = time.time(), fwd.runs
        mu, s_ = Z0.mean(0), Z0.std(0) + 1e-9
        Dst = d + rng.standard_normal((len(Z0), nd)) * sd
        Xs, Gs, hist, _ = dgn(lambda X: fz(mu + X * s_), (Z0 - mu) / s_, (Z0 - mu) / s_, Dst, Cd, iters=12)
        Z = mu + Xs * s_
        G = fz(Z)
        record("DGN", P.decode(Z), G, hist, t0, r0, map_in_subspace(Z, G), "ensemble")

    # sampling alone, from the prior
    phi_xi = lambda Xi: phi_of(fz(sub.z(Xi)))  # noqa: E731
    xi0 = sub.coords(Z0)
    if want("pCN"):
        t0, r0 = time.time(), fwd.runs
        rp = pcn(phi_xi, xi0[:20], n_steps=200, beta=0.2)
        Z = sub.z(rp.Xi)
        M = np.vstack([P.decode(Z), P.decode(sub.z(rp.map_xi))])
        record("pCN", M, np.vstack([fz(Z), fz(sub.z(rp.map_xi))]), rp.history, t0, r0, len(M) - 1, "sampling")
    if want("SMC"):
        t0, r0 = time.time(), fwd.runs
        rs = smc(phi_xi, xi0, n_particles=200, n_mutate=5, max_temps=30, center=np.zeros(sub.r))
        Z = sub.z(rs.Xi)
        M = np.vstack([P.decode(Z), P.decode(sub.z(rs.map_xi))])
        record("SMC", M, np.vstack([fz(Z), fz(sub.z(rs.map_xi))]), rs.history, t0, r0, len(M) - 1, "sampling")

    # gradient methods, grid space
    mg = fwd.misfit_grad(d, Cd)
    if want("RML (grid)"):
        t0, r0 = time.time(), fwd.runs
        s0 = np.maximum(M0.std(0), 1e-3)
        from scipy.optimize import minimize
        X, hist = [], []
        for j in range(10):
            dj = d + rng.standard_normal(nd) * sd
            mgj = fwd.misfit_grad(dj, Cd)

            def fj(x, mj=M0[j], mgj=mgj):
                J, g = mgj(x)
                return J + 0.5 * np.sum(((x - mj) / s0) ** 2), g + (x - mj) / s0 ** 2
            r = minimize(fj, M0[j], jac=True, method="L-BFGS-B", bounds=[(LO, HI)] * M0.shape[1],
                         options={"maxiter": 100})
            X.append(r.x)
            hist.append(float(r.fun))
        X = np.array(X)
        G = fwd(X)
        record("RML (grid)", X, G, hist, t0, r0, int(np.argmin(phi_of(G))), "gradient")
    quiet = lambda m: None  # noqa: E731
    if want("ADJOINT (grid, TV)"):
        t0, r0 = time.time(), fwd.runs
        ra = deterministic_adjoint(mg, M0.mean(0), LO, HI, dims, nd, reg="tv", max_iter=150, max_stages=6, callback=quiet)
        record("ADJOINT (grid, TV)", ra.x, fwd(ra.x), ra.history, t0, r0, 0, "gradient")

    # HYBRID: IES2 -> pCN -> SMC -> ADJOINT, MAP to MAP
    if want("HYBRID"):
        t0, r0 = time.time(), fwd.runs
        res = history_match(Z0, fz, d, Cd, method="IES2", **ens_kw)
        Zi = res.ensembles[-1]
        Gi = fz(Zi)
        k = map_in_subspace(Zi, Gi)
        record("HYBRID 1: IES2", P.decode(Zi), Gi, res.misfit_mean, t0, r0, k, "hybrid")
        t0, r0 = time.time(), fwd.runs
        xi_i = sub.coords(Zi)
        rp = pcn(phi_xi, np.repeat(xi_i[k:k + 1], 20, 0), n_steps=200, beta=0.2)
        M = np.vstack([P.decode(sub.z(rp.Xi)), P.decode(sub.z(rp.map_xi))])
        record("HYBRID 2: +pCN", M, np.vstack([fz(sub.z(rp.Xi)), fz(sub.z(rp.map_xi))]), rp.history, t0, r0,
               len(M) - 1, "hybrid")
        t0, r0 = time.time(), fwd.runs
        rs = smc(phi_xi, rp.Xi, n_particles=200, n_mutate=5, max_temps=30, center=rp.map_xi)
        M = np.vstack([P.decode(sub.z(rs.Xi)), P.decode(sub.z(rs.map_xi))])
        record("HYBRID 3: +SMC", M, np.vstack([fz(sub.z(rs.Xi)), fz(sub.z(rs.map_xi))]), rs.history, t0, r0,
               len(M) - 1, "hybrid")
        t0, r0 = time.time(), fwd.runs
        x0 = P.decode(sub.z(rs.map_xi))[0]
        ra = deterministic_adjoint(mg, x0, LO, HI, dims, nd, reg="tv", max_iter=150, max_stages=6, callback=quiet)
        record("HYBRID 4: +ADJOINT", ra.x, fwd(ra.x), ra.history, t0, r0, 0, "hybrid")

    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        plot(out, truth, results, n)
        (out / "toy_results.json").write_text(json.dumps(
            {k: {kk: vv for kk, vv in v.items() if kk not in ("M", "map")} for k, v in results.items()}, indent=1))
        np.savez_compressed(out / "toy_fields.npz", truth=truth,
                            **{k.replace(" ", "_"): v["map"] for k, v in results.items()})
    return results


SCORES = ("map_logk_rmse", "map_facies_correct", "mean_logk_rmse", "map_data_nrmse", "p10p90_coverage", "spread",
          "forward_runs")


def aggregate(per_seed):
    """{seed: {method: rec}} -> {method: {score: [mean, sd]}}."""
    names = list(next(iter(per_seed.values())))
    agg = {}
    for m in names:
        agg[m] = {"group": per_seed[next(iter(per_seed))][m]["group"]}
        for s in SCORES:
            v = np.array([per_seed[k][m][s] for k in per_seed if m in per_seed[k]], float)
            agg[m][s] = [float(np.nanmean(v)), float(np.nanstd(v))] if np.isfinite(v).any() else [float("nan")] * 2
    return agg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/toy_hm")
    ap.add_argument("--members", type=int, default=40)
    ap.add_argument("--seeds", default="7,11,23,42,99")
    ap.add_argument("--infl", type=float, default=0.5, help="RTPS factor for the ensemble methods")
    ap.add_argument("--infl-sweep", default="0,0.3,0.5,0.7,0.9")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(",")]
    strip = lambda R: {k: {kk: vv for kk, vv in v.items() if kk not in ("M", "map", "misfit_history")}  # noqa: E731
                       for k, v in R.items()}
    per_seed = {}
    for i, s in enumerate(seeds):
        R = run_case(s, a.members, a.infl, out if i == 0 else None, tag=f" [{i + 1}/{len(seeds)}]")
        per_seed[s] = strip(R)
    agg = aggregate(per_seed)
    # inflation sweep for the ensemble methods (collapse vs fit)
    sweep = {}
    ens = ("EKI", "aREKI", "ES-MDA", "IES", "IES2", "EnRML")
    for f in [float(v) for v in a.infl_sweep.split(",")]:
        ps = {s: strip(run_case(s, a.members, f, None, methods=ens, tag=f" [RTPS {f}]")) for s in seeds}
        sweep[str(f)] = aggregate({k: {m: r for m, r in v.items() if m != "Prior"} for k, v in ps.items()})
    (out / "toy_multiseed.json").write_text(json.dumps({"seeds": seeds, "per_seed": per_seed, "aggregate": agg,
                                                        "inflation_sweep": sweep}, indent=1))
    rank = sorted((m for m in agg if m != "Prior"), key=lambda m: (agg[m]["map_logk_rmse"][0],
                                                                   -np.nan_to_num(agg[m]["p10p90_coverage"][0])))
    print("ranking by mean MAP ln k RMSE over truths " + str(seeds) + ":")
    for m in rank:
        r = agg[m]
        print(f"  {m:24s} {r['map_logk_rmse'][0]:.3f} +- {r['map_logk_rmse'][1]:.3f}  facies {r['map_facies_correct'][0]:.3f}"
              f"  coverage {r['p10p90_coverage'][0]:.2f}  runs {r['forward_runs'][0]:.0f}")
    print(f"figures and results in {out}")


def plot(out, truth, results, n):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(results)
    wi, wj = np.array(WELL_IJ).T

    def grid_fig(fname, title, getter, cmap="viridis", vmin=LO + 0.5, vmax=HI - 1, with_truth=True):
        panels = ([("Truth", truth)] if with_truth else []) + [(nm, getter(results[nm])) for nm in names]
        panels = [(t, f) for t, f in panels if f is not None]
        cols = 6
        rows = int(np.ceil(len(panels) / cols))
        fig, axs = plt.subplots(rows, cols, figsize=(3.1 * cols, 3.3 * rows))
        for ax in axs.ravel():
            ax.axis("off")
        for ax, (t, f) in zip(axs.ravel(), panels):
            im = ax.imshow(f.reshape(n, n), origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
            ax.plot(wi, wj, "k^", ms=3.5, mfc="w", mew=0.6)
            sub = ""
            if t in results:
                r = results[t]
                sub = (f"\nMAP RMSE {r['map_logk_rmse']:.2f}, facies {r['map_facies_correct']:.2f}"
                       if "MAP" in title else f"\nmean RMSE {r['mean_logk_rmse']:.2f}" if "mean" in title else "")
            ax.set_title(t + sub, fontsize=9)
        fig.colorbar(im, ax=axs.ravel().tolist(), shrink=0.6, label="ln k" if "std" not in title else "std of ln k")
        fig.suptitle(title, fontsize=13)
        fig.savefig(out / fname, dpi=110, bbox_inches="tight")
        plt.close(fig)

    grid_fig("toy_map_fields.png", "MAP estimate of ln k, every method (triangles: wells)", lambda r: r["map"])
    grid_fig("toy_mean_fields.png", "Posterior mean of ln k, every method", lambda r: r["M"].mean(0))
    grid_fig("toy_std_fields.png", "Posterior std of ln k (ensembles and samplers)",
             lambda r: r["M"].std(0) if len(r["M"]) > 2 else None, cmap="magma", vmin=0, vmax=2.5, with_truth=False)

    fig, axs = plt.subplots(1, 3, figsize=(18, 5.5))
    colors = {"prior": "#9e9e9e", "ensemble": "#2471A3", "sampling": "#8E44AD", "gradient": "#C0392B", "hybrid": "#1E8449"}
    c = [colors[results[k]["group"]] for k in names]
    for ax, key, lab in zip(axs, ("map_logk_rmse", "map_facies_correct", "map_data_nrmse"),
                            ("MAP ln k RMSE vs truth (lower is better)", "MAP facies correct (sand/shale, higher is better)",
                             "MAP data NRMSE (1 = noise level)")):
        v = [results[k][key] for k in names]
        ax.barh(names, v, color=c)
        ax.invert_yaxis()
        ax.set_title(lab, fontsize=11)
        if key == "map_data_nrmse":
            ax.set_xscale("log")
            ax.axvline(1.0, color="k", lw=0.8, ls="--")
        for y, val in enumerate(v):
            ax.text(val, y, f" {val:.2f}", va="center", fontsize=8)
        ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "toy_scores.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for k in names:
        h = results[k]["misfit_history"]
        if len(h) > 1:
            ax.semilogy(h, label=k, color=colors[results[k]["group"]], alpha=0.85)
    ax.set_xlabel("iteration / step")
    ax.set_ylabel("data misfit (mean over the ensemble, or the objective)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3, which="both")
    fig.savefig(out / "toy_misfit.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def write_html(out):
    """One self-contained page (figures embedded) from toy_results.json and the PNGs."""
    import base64
    out = Path(out)
    R = json.loads((out / "toy_results.json").read_text())

    def img(name, alt):
        p = out / name
        if not p.exists():
            return ""
        b = base64.b64encode(p.read_bytes()).decode()
        return f'<figure><img alt="{alt}" src="data:image/png;base64,{b}"><figcaption>{alt}</figcaption></figure>'
    best = min((k for k in R if k != "Prior"), key=lambda k: R[k]["map_logk_rmse"])
    rows = []
    for k, r in R.items():
        cls = ' class="best"' if k == best else ""
        rows.append(f"<tr{cls}><td>{k}</td><td>{r['group']}</td><td>{r['map_logk_rmse']:.3f}</td>"
                    f"<td>{r['map_facies_correct']:.3f}</td><td>{r['mean_logk_rmse']:.3f}</td>"
                    f"<td>{r['map_data_nrmse']:.2f}</td><td>{r['members']}</td><td>{r['forward_runs']}</td>"
                    f"<td>{r['wall_s']}</td></tr>")
    multi = ""
    ms = out / "toy_multiseed.json"
    if ms.exists():  # the tuning run: every method over several truths, and the inflation sweep
        Mj = json.loads(ms.read_text())
        Ag = {k: v for k, v in Mj["aggregate"].items() if k != "Prior"}
        order = sorted(Ag, key=lambda k: Ag[k]["map_logk_rmse"][0])

        def pm(v, f="{:.3f}"):
            return f"{f.format(v[0])} &plusmn; {f.format(v[1])}" if v and np.isfinite(v[0]) else "&ndash;"
        mrows = []
        for i, k in enumerate(order):
            a = Ag[k]
            cls = ' class="best"' if i == 0 else ""
            mrows.append(f"<tr{cls}><td>{i + 1}. {k}</td><td>{a['group']}</td><td>{pm(a['map_logk_rmse'])}</td>"
                         f"<td>{pm(a['map_facies_correct'])}</td><td>{pm(a['mean_logk_rmse'])}</td>"
                         f"<td>{pm(a['map_data_nrmse'], '{:.2f}')}</td><td>{pm(a['p10p90_coverage'], '{:.2f}')}</td>"
                         f"<td>{a['forward_runs'][0]:.0f}</td></tr>")
        sw = Mj.get("inflation_sweep", {})
        meths = [m for m in ("EKI", "aREKI", "ES-MDA", "IES", "IES2", "EnRML") if sw and m in next(iter(sw.values()))]
        srows = []
        for m in meths:
            vals = {f: sw[f][m]["map_logk_rmse"][0] for f in sw}
            bestf = min(vals, key=vals.get)
            cells = "".join((f"<td class=\"hi\">" if f == bestf else "<td>")
                            + f"{vals[f]:.3f} <span class=\"mute\">/ {sw[f][m]['p10p90_coverage'][0]:.2f}</span></td>" for f in sw)
            srows.append(f"<tr><td>{m}</td>{cells}</tr>")
        multi = f"""<h2>Tuning: {len(Mj['seeds'])} truths</h2>
<p>Every method on {len(Mj['seeds'])} different true fields (truth seeds {', '.join(map(str, Mj['seeds']))}), mean &plusmn; sd over the truths,
ranked by MAP ln k RMSE. Winner: <b>{order[0]}</b>. Defaults set from this: forward NVRS &rarr; ADJOINT (NVRS's own discrete adjoint),
surrogate &rarr; HYBRID; ensemble inflation RTPS 0.7.</p>
<div class="wrap"><table><thead><tr><th>Method</th><th>Group</th><th>MAP ln k RMSE</th><th>MAP facies correct</th>
<th>Mean ln k RMSE</th><th>MAP data NRMSE</th><th>P10-P90 coverage</th><th>Forward runs</th></tr></thead>
<tbody>{''.join(mrows)}</tbody></table></div>
<h3>Inflation (RTPS factor) for the ensemble methods</h3>
<p class="mute">MAP ln k RMSE / P10-P90 coverage of the truth, mean over the truths; the best factor per method highlighted.
IES2 does not use inflation (Luo's LM step), so it is flat.</p>
<div class="wrap"><table><thead><tr><th>Method</th>{''.join(f'<th>RTPS {f}</th>' for f in sw)}</tr></thead>
<tbody>{''.join(srows)}</tbody></table></div>
<h2>One truth in detail</h2>"""
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Toy HM Comparison</title>
<style>
:root{{--bg:#fff;--fg:#1c1c1c;--mute:#666;--line:#ddd;--hi:#e8f5e9;--acc:#1E8449}}
@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]){{--bg:#16181a;--fg:#e6e6e6;--mute:#9a9a9a;--line:#333;--hi:#1d3323;--acc:#58d68d}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1400px;padding:16px}}
h1{{font-size:1.6em;margin:.2em 0}} h2{{margin-top:1.6em;border-bottom:1px solid var(--line);padding-bottom:.2em}}
p,li{{color:var(--fg)}} .mute{{color:var(--mute)}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}}
th,td{{border-bottom:1px solid var(--line);padding:6px 8px;text-align:right}} th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){{text-align:left}}
tr.best td,td.hi{{background:var(--hi);font-weight:600}}
.wrap{{overflow-x:auto}} figure{{margin:12px 0}} img{{max-width:100%;height:auto;background:#fff;border-radius:6px}}
figcaption{{color:var(--mute);font-size:13px}}
</style></head><body>
<h1>History matching on a channel toy: every method</h1>
<p class="mute">24 x 24 ln k field, 2-3 sinuous sand channels (ln k ~ 5) in shale (ln k ~ 1): a non-Gaussian, bimodal prior.
Forward model: steady single-phase Darcy flow, 16 wells each pulsed in turn, pressure read at all 16 (256 nonlinear data, 2 % noise).
The resopt code itself: ensemble methods (EKI, aREKI, ES-MDA, IES, IES2, EnRML, DGN) and the samplers (pCN, SMC) in the VCAE latent space;
RML and ADJOINT (deterministic, total variation + discrepancy principle) on ln k in every cell; HYBRID = IES2 -> pCN -> SMC -> ADJOINT, each stage
started from the previous stage's MAP. MAP: the member of highest posterior density (RML: lowest data misfit).</p>
{multi}
<h2>Scores</h2>
<p>Best MAP: <b>{best}</b> (ln k RMSE {R[best]['map_logk_rmse']:.3f}, facies {R[best]['map_facies_correct']:.3f}).
Data NRMSE 1 means fitted to the noise level.</p>
<div class="wrap"><table><thead><tr><th>Method</th><th>Group</th><th>MAP ln k RMSE</th><th>MAP facies correct</th>
<th>Mean ln k RMSE</th><th>MAP data NRMSE</th><th>Members</th><th>Forward runs</th><th>Time (s)</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
{img("toy_scores.png", "MAP scores per method (grey prior, blue ensemble, purple sampling, red gradient, green hybrid)")}
<h2>MAP maps</h2>{img("toy_map_fields.png", "MAP estimate of ln k for every method; triangles are the wells")}
<h2>Posterior mean maps</h2>{img("toy_mean_fields.png", "Posterior mean of ln k")}
<h2>Posterior spread</h2>{img("toy_std_fields.png", "Posterior standard deviation of ln k (ensembles and samplers)")}
<h2>Convergence</h2>{img("toy_misfit.png", "Data misfit per iteration or step (log scale)")}
</body></html>"""
    (out / "toy_hm_report.html").write_text(html, encoding="utf-8")
    return out / "toy_hm_report.html"


if __name__ == "__main__":
    import sys
    if "--html-only" in sys.argv:
        print(write_html(sys.argv[sys.argv.index("--html-only") + 1]))
    else:
        main()
        write_html(next((sys.argv[i + 1] for i, v in enumerate(sys.argv) if v == "--out"), "runs/toy_hm"))
