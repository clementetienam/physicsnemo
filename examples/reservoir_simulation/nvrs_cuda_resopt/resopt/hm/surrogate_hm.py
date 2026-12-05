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

"""History matching through the autoregressive surrogate: alpha-REKI vs adjoint-RML vs DGN.

    python -m resopt.hm.surrogate_hm --model runs/norne_ar/new.pt --truth 99 --gpu 1

All three methods use the same forward map: the flow-map FNO of resopt.generic_ar, rolled
out from the day-8 state with the truth's controls.  The adjoint gradient is exact for
that map: reverse-mode differentiation through the whole rollout is the discrete adjoint
of the surrogate (one forward and one backward pass per gradient).

Problem (unknowns: permeability, porosity and the 53 fault multipliers)
  x = [z ; f]    z: r PCA coefficients of the standardised joint field [log10 k ; phi] on the
                 active cells (prior realisations, truth excluded), z ~ N(0, I);
                 f: the 53 fault multipliers, standardised by the prior ensemble's mean/std.
                 The per-cell fault field is rebuilt from f through the cell -> fault map
                 recovered from norne/data (each fault cell tracks one multiplier).
  d      pressure and S_w at every well-connected cell at the 9 snapshots after day 8,
         from the truth realisation's simulation, plus noise (sigma_p = 2 bar, sigma_Sw = 0.02)
  C_d    noise variance + surrogate error variance, per data type and time, measured by
         running the surrogate with the TRUE parameters of held-out realisations.  Without
         this term an inversion bends the rock to absorb surrogate error.
  Phi(x) = 1/2 || C_d^{-1/2} (G(x) - d) ||^2

alpha-REKI   ensemble N_e, adaptive alpha (Iglesias & Yang 2021), batched forward runs
Adjoint-RML  randomised maximum likelihood (Oliver, He & Reynolds 1996; Kitanidis 1995):
             x_j = argmin 1/2||C_d^{-1/2}(G(x) - d*_j)||^2 + 1/2||x - x*_j||^2,
             d*_j ~ N(d, C_d), x*_j ~ N(0, I); L-BFGS with exact surrogate-adjoint gradients,
             all samples in one batch (the objective is separable)
DGN          Distributed Gauss-Newton (Gao et al. 2017): the same RML objectives advanced in
             parallel by Gauss-Newton trust-region steps, each with a sensitivity matrix from a
             least-squares linear fit to its nearest previously simulated points (no
             derivatives of the forward map); every simulation joins the shared training set.
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from resopt.generic_ar.model import build_flowmap, initial_state, substeps
from resopt.generic_ar.norne_experiment import NORNE_DATA, load
from resopt.hm.ensemble import history_match

ROOT = Path(__file__).resolve().parents[2]


def fault_map(static: np.ndarray):
    """cell -> fault index (-1 = not a fault cell) and the 53 x N prior multipliers."""
    E = np.asarray(pickle.load(gzip.open(NORNE_DATA / "static.pkl.gz", "rb"))["ensemblefault"])  # (53, N)
    F = 10 ** static[:, 2].reshape(static.shape[0], -1)  # back from log10
    var = np.flatnonzero(F.std(0) > 1e-6)
    C = np.corrcoef(np.vstack([np.log10(np.clip(F[:, var], 1e-4, 1e2)).T, np.log10(np.clip(E, 1e-4, 1e2))]))
    C = C[: var.size, var.size:]
    fid = np.full(F.shape[1], -1, int)
    fid[var] = np.abs(C).argmax(1)
    return fid, E


def dgn(forward_np, X0, Xstar, Dstar, Cd, iters=12, radius=1.0, k_near=None):
    """Distributed Gauss-Newton with trust regions for N RML objectives (Gao et al. 2017)."""
    N, n = X0.shape
    isd = 1 / np.sqrt(Cd)
    X, G = X0.copy(), forward_np(X0)
    TX, TG = [X.copy()], [G.copy()]
    obj = lambda x, g, j: 0.5 * np.sum(((g - Dstar[j]) * isd) ** 2) + 0.5 * np.sum((x - Xstar[j]) ** 2)  # noqa: E731
    f = np.array([obj(X[j], G[j], j) for j in range(N)])
    R = np.full(N, radius)
    hist, nfwd = [float(f.mean())], N
    k_near = k_near or min(3 * n, 400)
    for _ in range(iters):
        AX, AG = np.concatenate(TX), np.concatenate(TG)
        steps = np.zeros_like(X)
        for j in range(N):
            dist = np.linalg.norm(AX - X[j], axis=1)
            nb = np.argsort(dist)[1:k_near + 1]
            dX, dG = AX[nb] - X[j], AG[nb] - G[j]
            Sj = np.linalg.lstsq(dX, dG, rcond=1e-6)[0].T  # (n_d, n) linear-interpolation sensitivity
            A = (Sj * isd[:, None] ** 2).T @ Sj + np.eye(n)
            gr = (Sj * isd[:, None] ** 2).T @ (G[j] - Dstar[j]) + (X[j] - Xstar[j])
            s = -np.linalg.solve(A, gr)
            nrm = np.linalg.norm(s)
            steps[j] = s if nrm <= R[j] else s * (R[j] / nrm)
        Xn = X + steps
        Gn = forward_np(Xn)
        nfwd += N
        TX.append(Xn.copy())
        TG.append(Gn.copy())
        for j in range(N):
            fn = obj(Xn[j], Gn[j], j)
            if fn < f[j]:
                X[j], G[j], f[j] = Xn[j], Gn[j], fn
                R[j] = min(R[j] * 2.0, 10.0)
            else:
                R[j] = max(R[j] * 0.5, 1e-3)
        hist.append(float(f.mean()))
    return X, G, hist, nfwd


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "runs" / "norne_ar" / "new.pt"))
    ap.add_argument("--truth", type=int, default=99)
    ap.add_argument("--rank", type=int, default=30)
    ap.add_argument("--ne", type=int, default=100, help="alpha-REKI ensemble size")
    ap.add_argument("--ns", type=int, default=20, help="RML samples (adjoint and DGN)")
    ap.add_argument("--lbfgs-iters", type=int, default=40)
    ap.add_argument("--dgn-iters", type=int, default=12)
    ap.add_argument("--n-err", type=int, default=20, help="held-out realisations used to measure surrogate error")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=20)
    ap.add_argument("--out", default=str(ROOT / "runs" / "hm_compare"))
    a = ap.parse_args(argv)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    dev = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")

    ck = torch.load(a.model, map_location=dev, weights_only=False)
    net = build_flowmap(ck, dev).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    static, state, ctrl, t = load()
    if static.shape[1] != ck["n_static"]:
        raise SystemExit(f"model expects {ck['n_static']} static channels, data has {static.shape[1]}: retrain")
    T = state.shape[1]
    tr = a.truth
    act = static[tr, -1] > 0
    p_ref, p_scale, dt_max = ck["p_ref"], ck["p_scale"], ck["dt_max"]
    ntrain = ck.get("ntrain", 40)

    # ---------------- parameterisation: joint PCA of [log10 k ; phi], plus 53 fault multipliers
    others = [i for i in range(static.shape[0]) if i != tr]
    K = np.stack([static[i, 0][act] for i in others])
    P = np.stack([static[i, 1][act] for i in others])
    k_mu, k_sd, p_mu, p_sd = K.mean(), K.std(), P.mean(), P.std()
    Y = np.concatenate([(K - k_mu) / k_sd, (P - p_mu) / p_sd], 1)
    y_bar = Y.mean(0)
    U, S, _ = np.linalg.svd((Y - y_bar).T / np.sqrt(len(Y) - 1), full_matrices=False)
    r = a.rank
    B = U[:, :r] * S[:r]  # (2 n_act, r)
    fid, E = fault_map(static)
    nf = E.shape[0]
    lE = np.log10(np.clip(E, 1e-4, 1e2))
    f_mu, f_sd = lE[:, others].mean(1), lE[:, others].std(1) + 1e-6
    n_act = int(act.sum())

    def x_true():
        y = np.concatenate([(static[tr, 0][act] - k_mu) / k_sd, (static[tr, 1][act] - p_mu) / p_sd])
        z = np.linalg.lstsq(B, y - y_bar, rcond=None)[0]
        return np.concatenate([z, (lE[:, tr] - f_mu) / f_sd])

    xt = x_true()
    Bt = torch.tensor(B, device=dev, dtype=torch.float32)
    ybar_t = torch.tensor(y_bar, device=dev, dtype=torch.float32)
    act_t = torch.tensor(act, device=dev)
    fid_t = torch.tensor(fid.reshape(act.shape), device=dev)
    fmu_t, fsd_t = (torch.tensor(v, device=dev, dtype=torch.float32) for v in (f_mu, f_sd))

    def fields(X):
        """(B, r+53) -> log10 k, phi, log10 fault fields (B, Z, X, Y)."""
        Bn = X.shape[0]
        y = ybar_t[None] + X[:, :r] @ Bt.T
        lk = torch.zeros(Bn, *act.shape, device=dev)
        ph = torch.zeros(Bn, *act.shape, device=dev)
        lk[:, act_t] = y[:, :n_act] * k_sd + k_mu
        ph[:, act_t] = y[:, n_act:] * p_sd + p_mu
        lf_mult = X[:, r:] * fsd_t + fmu_t  # (B, 53) log10 multipliers
        lf = torch.zeros(Bn, *act.shape, device=dev)  # log10 1 = 0 off-fault
        on = fid_t >= 0
        lf[:, on] = lf_mult[:, fid_t[on]]
        return lk, ph, lf * act_t

    # ---------------- observation operator and the surrogate run
    wellmask = (np.abs(ctrl[tr]).sum(axis=(0, 1)) > 0) & act
    widx = torch.tensor(np.flatnonzero(wellmask.reshape(-1)), device=dev)
    n_eval = {"forward": 0, "backward": 0}

    def rollout(st, u0, q_all):
        Bn = st.shape[0]
        v = u0
        P_, W_ = [], []
        M = st[:, -1:]
        for k in range(T - 1):
            q = q_all[:, min(k + 1, T - 1)]
            for h in substeps(float(t[k + 1] - t[k]), dt_max, t0=t[k]):
                v = net.step(st, v, q, torch.full((Bn,), h, device=dev), M)
            P_.append(v[:, 0].reshape(Bn, -1)[:, widx] * p_scale + p_ref)
            W_.append(v[:, 1].reshape(Bn, -1)[:, widx])
        n_eval["forward"] += Bn
        return torch.cat([torch.stack(P_, 1).reshape(Bn, -1), torch.stack(W_, 1).reshape(Bn, -1)], 1)

    u0 = state[tr, 0].copy()
    u0[0] = (u0[0] - p_ref) / p_scale * act
    U0 = torch.tensor(u0, device=dev)
    Q = torch.tensor(ctrl[tr], device=dev)
    st_tr = torch.tensor(static[tr], device=dev)

    def forward(X):
        lk, ph, lf = fields(X)
        st = st_tr[None].repeat(X.shape[0], 1, 1, 1, 1)
        st[:, 0], st[:, 1], st[:, 2] = lk, ph, lf
        # t = 0 from each member's own rock (initial-state model), else the truth run's
        u0_ = initial_state(net, st, U0[None].expand(X.shape[0], -1, -1, -1, -1))
        return rollout(st, u0_, Q[None].expand(X.shape[0], *Q.shape))

    def forward_np(X):
        out = []
        with torch.no_grad():
            for c in range(0, len(X), a.chunk):
                out.append(forward(torch.tensor(X[c:c + a.chunk], device=dev, dtype=torch.float32)).cpu().numpy())
        return np.concatenate(out)

    # ---------------- data, and surrogate error measured with TRUE parameters of held-out runs
    def sim_data(i):
        m = wellmask.reshape(-1)
        return np.concatenate([state[i, 1:, 0].reshape(T - 1, -1)[:, m].ravel(), state[i, 1:, 1].reshape(T - 1, -1)[:, m].ravel()])

    d_clean = sim_data(tr)
    nwc = int(wellmask.sum())
    sig = np.concatenate([np.full((T - 1) * nwc, 2.0), np.full((T - 1) * nwc, 0.02)])
    d_obs = d_clean + sig * rng.standard_normal(d_clean.size)
    held = [i for i in range(ntrain, static.shape[0]) if i != tr][: a.n_err]
    errs = []
    with torch.no_grad():
        for i in held:
            ui = state[i, 0].copy()
            ui[0] = (ui[0] - p_ref) / p_scale * (static[i, -1] > 0)
            g = rollout(torch.tensor(static[i:i + 1], device=dev), torch.tensor(ui[None], device=dev),
                        torch.tensor(ctrl[i:i + 1], device=dev)).cpu().numpy()[0]
            m_i = (np.abs(ctrl[i]).sum(axis=(0, 1)) > 0) & (static[i, -1] > 0)
            if m_i.sum() != nwc or not np.array_equal(m_i, wellmask):
                continue  # same wells needed for a like-for-like error
            errs.append(g - sim_data(i))
    errs = np.array(errs)
    model_var = (errs**2).mean(0) if len(errs) else np.zeros_like(sig)
    # pool per data type and time (smooths the estimate over cells)
    blk = model_var.reshape(2, T - 1, nwc).mean(2, keepdims=True).repeat(nwc, 2).reshape(-1)
    Cd = sig**2 + blk
    n_eval["forward"] = 0
    phi = lambda G: 0.5 * np.sum((G - d_obs) ** 2 / Cd, axis=1)  # noqa: E731
    res = {"truth": tr, "n_d": int(d_obs.size), "n_x": int(r + nf), "rank": r,
           "surrogate_error_rms": {"pressure_bar": float(np.sqrt(blk[: blk.size // 2].mean())),
                                   "Sw": float(np.sqrt(blk[blk.size // 2:].mean()))},
           "held_out_used_for_error": len(errs)}
    g_true = forward_np(xt[None])
    res["misfit_at_true_parameters"] = float(phi(g_true)[0])
    print(f"  truth {tr}: n_d = {d_obs.size}, n_x = {r + nf} (PCA {r} of [log10 k; phi] + {nf} faults)", flush=True)
    print(f"  surrogate error with true rock (from {len(errs)} held-out runs): pressure "
          f"{res['surrogate_error_rms']['pressure_bar']:.1f} bar, Sw {res['surrogate_error_rms']['Sw']:.3f}", flush=True)
    print(f"  misfit at the true parameters {res['misfit_at_true_parameters']:.4g}  (noise level n_d/2 = {d_obs.size / 2:.0f})", flush=True)

    def score(X):
        lk, ph, lf = fields(torch.tensor(X, device=dev, dtype=torch.float32))
        lk, ph, lf = lk.cpu().numpy(), ph.cpu().numpy(), lf.cpu().numpy()
        out = {}
        for name, F, truth in (("log10k", lk, static[tr, 0]), ("poro", ph, static[tr, 1]), ("log10fault", lf, static[tr, 2])):
            mask = act if name != "log10fault" else (fid.reshape(act.shape) >= 0) & act
            out[name + "_rmse"] = float(np.sqrt(np.mean((F.mean(0)[mask] - truth[mask]) ** 2)))
            out[name + "_sd"] = float(F.std(0)[mask].mean())
        return out

    def report(name, X, extra):
        G = forward_np(X)
        r_ = {"misfit_mean": float(phi(G).mean()), **score(X), **extra}
        res[name] = r_
        print(f"  {name:12s}: misfit {r_['misfit_mean']:.4g}  RMSE log10k {r_['log10k_rmse']:.3f}  poro {r_['poro_rmse']:.4f}  "
              f"log10fault {r_['log10fault_rmse']:.3f}  | " + "  ".join(f"{k} {v}" for k, v in extra.items() if k in ("forward_evals", "adjoint_evals", "iterations"))
              + f"  {extra.get('wall_s', 0):.0f}s", flush=True)

    Xp = rng.standard_normal((a.ne, r + nf))
    report("prior", Xp, {})

    # ---------------- alpha-REKI
    n_eval["forward"] = 0
    t0 = time.time()
    hm = history_match(Xp, forward_np, d_obs, Cd, method="aREKI", max_iter=30)
    report("aREKI", hm.ensembles[-1], {"iterations": len(hm.alphas), "forward_evals": n_eval["forward"],
                                      "wall_s": time.time() - t0, "alphas": hm.alphas, "misfit_history": hm.misfit_mean})

    # ---------------- RML targets shared by adjoint and DGN
    Dstar = d_obs[None] + np.sqrt(Cd)[None] * rng.standard_normal((a.ns, d_obs.size))
    Xstar = rng.standard_normal((a.ns, r + nf))

    # ---------------- adjoint RML
    n_eval["forward"] = n_eval["backward"] = 0
    t0 = time.time()
    ds_t = torch.tensor(Dstar, device=dev, dtype=torch.float32)
    xs_t = torch.tensor(Xstar, device=dev, dtype=torch.float32)
    isd = torch.tensor(1 / np.sqrt(Cd), device=dev, dtype=torch.float32)
    Z = xs_t.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([Z], lr=1.0, max_iter=a.lbfgs_iters, history_size=20, line_search_fn="strong_wolfe")
    hist = []

    def closure():
        opt.zero_grad()
        J = 0.5 * (((forward(Z) - ds_t) * isd) ** 2).sum() + 0.5 * ((Z - xs_t) ** 2).sum()
        J.backward()
        n_eval["backward"] += Z.shape[0]
        hist.append(float(J.detach()) / a.ns)
        return J

    opt.step(closure)
    report("adjoint_RML", Z.detach().cpu().numpy(), {"forward_evals": n_eval["forward"], "adjoint_evals": n_eval["backward"],
                                                     "wall_s": time.time() - t0, "objective_history": hist})

    # ---------------- DGN
    n_eval["forward"] = 0
    t0 = time.time()
    Xd, _, dh, nf_ = dgn(forward_np, Xstar.copy(), Xstar, Dstar, Cd, iters=a.dgn_iters)
    report("DGN", Xd, {"forward_evals": nf_, "iterations": a.dgn_iters, "wall_s": time.time() - t0, "objective_history": dh})

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(f"  written {out / 'result.json'}")


if __name__ == "__main__":
    main()
