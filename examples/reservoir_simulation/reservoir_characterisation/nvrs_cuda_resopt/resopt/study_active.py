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

"""Active learning for the autoregressive surrogate, with the black-oil physics loss.

  1. train a small ensemble (``ensemble`` maps, different seeds) on ``initial`` NVRS runs,
     with the physics residual on labelled states and on unlabelled "virtual" inputs
     (new rocks from the prior, new wells and rates) -- generic_ar/physics.py
  2. draw ``candidates`` new rock + scenario inputs (free: no simulation), roll every
     ensemble map out on each, and score it by
        disagreement   std across the maps of the field rates and final saturations
        physics        black-oil residual of a short step along the rollout
     (rank-averaged)
  3. run NVRS-CUDA on the ``batch`` highest-scoring candidates (one MPS batch on the GPU),
     warm-start the maps on the enlarged set, and repeat until ``max_runs`` NVRS runs or
     the held-out error stops improving by ``tol``

Every round is scored on the same held-out test runs (stage ``surrogate_test``: new rocks
and new wells, never trained on), and so is the passive baseline (stage ``surrogate``),
so the learning curve answers how many simulations the surrogate actually needs.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
from resopt import permspace as ps  # m <-> k: ln k or k / maxK
import torch


# ------------------------------------------------------------------ inputs without NVRS
def static_of(template, perm, poro, kv_kh=0.1):
    """The surrogate's static channels for a new rock on the template run's grid."""
    s = template.static.copy()
    nz, nx, ny = s.shape[1:]
    k = np.asarray(perm, float).reshape(nz, ny, nx).transpose(0, 2, 1)
    f = np.asarray(poro, float).reshape(nz, ny, nx).transpose(0, 2, 1)
    act = s[-1]
    s[0] = np.log10(np.maximum(k, 1e-3)) * (act > 0)
    s[1] = np.log10(np.maximum(k * kv_kh, 1e-3)) * (act > 0)
    s[2] = f * (act > 0)
    return s.astype(np.float32)


def plan_wells(st, plan):
    rates = {**plan.get("inj", {}), **plan.get("lrat", {}), **plan.get("new_rate", {})}
    return [(n, i, j, k, float(rates.get(n, 0.0))) for n, i, j, k in list(st.syn.WELLS) + list(plan.get("new", []))]


def controls(template, wells, act, s, t_hist):
    """Scaled controls per report interval: the template run's realised controls through
    the history (its producers are on BHP there), the plan's rates after."""
    from resopt.generic_ar.dataset import bhp_limits, control_map, ctl_from_rates, scale_controls, scaled
    _, q = scaled(template, s)
    q = q.copy()
    nz, nx, ny = act.shape
    cells = {}
    for name, i, j, kind, rate in wells:
        cl = [z for z in range(nz) if 0 <= i - 1 < nx and 0 <= j - 1 < ny and act[z, i - 1, j - 1]]
        cells[name] = [(z, i - 1, j - 1) for z in cl]
    # the plan's rates as TARGETS with the template's BHP limits
    ctl = ctl_from_rates([(n, k, r) for n, _, _, k, r in wells], *bhp_limits(template))
    cq = scale_controls(control_map(list(cells.items()), ctl, act.shape), s)
    for k in range(len(template.t) - 1):
        if template.t[k] >= t_hist - 1e-6:
            q[k] = cq
    return q, cells


@torch.no_grad()
def rollout(net, head, s, dt_max, static, q, times, wells, u0, dev, phys=None, phys_every=10):
    """States are not kept; returns field production (n, 3) per step, final Sw, and the mean
    physics residual of 5-day steps taken every ``phys_every`` report steps."""
    from resopt.generic_ar.model import substeps
    from resopt.generic_ar.train import head_physical, well_features
    st = torch.tensor(static, device=dev)[None]
    m = st[:, -1:]
    qt = torch.tensor(q, device=dev)
    from resopt.generic_ar.model import initial_state
    v = initial_state(net, st, torch.tensor(u0, device=dev)[None])  # t = 0 from the rock
    rates, res = [], []
    prod = [(n, c) for n, c in wells.items() if c and not n.startswith("I")]
    for k in range(len(times) - 1):
        if phys is not None and k % phys_every == 0:
            h = torch.tensor([5.0], device=dev)
            sc, mk = phys.residual(st, v, net.step(st, v, qt[k:k + 1], h, m), qt[k:k + 1], h)
            res.append(float(sum(x.abs().sum() for x in sc.values()) / mk.sum().clamp(min=1)))
        for dt in substeps(float(times[k + 1] - times[k]), dt_max, t0=times[k]):
            v = net.step(st, v, qt[k:k + 1], torch.tensor([dt], device=dev), m)
        if len(prod):
            rates.append(well_features(v[0], st[0], prod, qt[k], s, float(times[k + 1]),
                                       float(times[k + 1] - times[k]), pm=head.pm))
    # the well model over the whole schedule at once (Norne's 1D FNO is sequence to sequence)
    rates = (head_physical(head, torch.stack(rates), s)[..., :3].clamp(min=0).sum(1).cpu().numpy() if rates
             else np.zeros((len(times) - 1, 3)))
    return rates, v[0, 1].cpu().numpy(), (float(np.mean(res)) if res else 0.0)


@torch.no_grad()
def test_error(model, runs, dev, t_hist):
    """Rollout error of one surrogate on held-out NVRS runs, from t = 0 with each run's own
    controls: state RMSE (scaled, all times and after t_hist) and well-rate error after
    t_hist (relative to the run's own mean rate)."""
    from resopt.generic_ar.dataset import scaled
    from resopt.generic_ar.infer import load
    from resopt.generic_ar.model import substeps
    from resopt.generic_ar.train import head_physical, well_features
    net, head, s, dt_max = load(model, dev)
    out = {"state_rmse": [], "state_rmse_forecast": [], "rate_err_forecast": []}
    for r in runs:
        u, q = scaled(r, s)
        st = torch.tensor(r.static, device=dev)[None]
        m = st[:, -1:]
        U, Q = torch.tensor(u, device=dev), torch.tensor(q, device=dev)
        from resopt.generic_ar.model import initial_state
        v = initial_state(net, st, U[:1])  # t = 0 from the rock, as in use
        e_all, e_f, re = [], [], []
        prod = [(w, c) for w, c in r.wells if not r.inj.get(w)]
        Fs, kf = [], []
        for k in range(len(r.t) - 1):
            for dt in substeps(float(r.t[k + 1] - r.t[k]), dt_max, t0=r.t[k]):
                v = net.step(st, v, Q[k:k + 1], torch.tensor([dt], device=dev), m)
            e = float(torch.sqrt((((v - U[k + 1:k + 2]) * m) ** 2).sum() / (m.sum() * 3)))
            e_all.append(e)
            if r.t[k + 1] > t_hist + 1e-6:
                e_f.append(e)
            if prod:
                Fs.append(well_features(v[0], st[0], prod, Q[k], s, float(r.t[k + 1]),
                                        float(r.t[k + 1] - r.t[k]), pm=head.pm))
                if r.t[k + 1] > t_hist + 1e-6:
                    kf.append(k)
        if Fs and kf:  # the well model over the whole schedule at once, scored after t_hist
            P_all = head_physical(head, torch.stack(Fs), s)[..., :3].cpu().numpy()
            # per phase over every producer and step: a well that makes almost no water must not
            # turn a few stb/day of error into a relative error of thousands
            ref = np.abs(np.stack([r.rates[w] for w, _ in prod])).mean((0, 1))[None] + 1.0
            for k in kf:
                T = np.stack([r.rates[w][k] for w, _ in prod])
                re.append(float(np.mean(np.abs(P_all[k] - T) / ref)))
        out["state_rmse"].append(np.mean(e_all))
        out["state_rmse_forecast"].append(np.mean(e_f) if e_f else np.nan)
        out["rate_err_forecast"].append(np.mean(re) if re else np.nan)
    return {k: float(np.nanmean(v)) for k, v in out.items()}


# ------------------------------------------------------------------ stages
def _runs(paths_):
    from resopt.generic_ar.dataset import load_run
    out = []
    for p in paths_:
        if p:
            try:
                out.append(load_run(Path(p), Path(p).parent / "FIELD.DATA"))
            except Exception as e:  # noqa: BLE001
                print(f"  skip {p}: {e}")
    return out


def stage_surrogate_test(st, n=4, seed=9000):
    """Held-out NVRS runs for scoring every surrogate: new rocks, new scenarios, and at
    least one new well in each."""
    if st.state.get("test_outputs"):
        return st.state["test_outputs"]
    rng = np.random.default_rng(seed)
    M, _ = st.prior_rock(n, seed)
    plans = []
    while len(plans) < n:
        p = st.random_scenario(rng)
        if p["new"]:
            plans.append(p)
    st.log(f"surrogate test set: {n} held-out NVRS runs (new rocks, new wells) to {st.t_fore:g} days")
    outs = st.run("surrogate_test", [(ps.to_k(m), st.poro_of(m)) for m in M], [st.forecast_schedule(p) for p in plans],
                  tend=st.t_fore)
    st.state["test_outputs"] = [str(o) if o else None for o in outs]
    st._save_state()
    return st.state["test_outputs"]


def _train(st, runs, val, out, epochs, seed, a, init=None, virtual=None, w_phys=0.0):
    import importlib

    from resopt.generic_ar import train
    train = importlib.reload(train)  # a long study picks up the current training code
    from resopt.hm.param import _device
    args = ["--runs", *runs, "--deck", "auto", "--out", str(out), "--epochs", str(epochs),
            "--width", str(a.get("width", 32)), "--J", str(a.get("J", 3)), "--K", str(a.get("K", 4)),
            "--device", str(_device()), "--seed", str(seed), "--val-runs", *val]
    if w_phys > 0:
        args += ["--w-phys", str(w_phys)]
        if virtual:
            args += ["--virtual", str(virtual)]
    if str(a.get("mlflow", "Yes")).lower() in ("yes", "true", "1", "on"):  # every epoch to MLflow (offline)
        args += ["--mlflow"]
    if init:
        args += ["--init", str(init)]
    train.main(args)


def make_virtual(st, template, nv, path):
    """Unlabelled inputs for the physics loss: nv prior rocks with random post-history well plans
    on the template's grid (no simulation -- only mass balance constrains them)."""
    Mv, _ = st.prior_rock(nv, 3000)
    rng = np.random.default_rng(3000)
    vplans = [st.random_scenario(rng) for _ in range(nv)]
    tmp = Path(str(path) + ".tmp.npz")  # written whole, then renamed: a stopped run leaves no empty file
    np.savez_compressed(tmp, static=np.stack([static_of(template, ps.to_k(m), st.poro_of(m)) for m in Mv]),
                        wells=json.dumps([plan_wells(st, p) for p in vplans]), t_switch=st.t_hist)
    os.replace(tmp, path)
    return path


def stage_surrogate_al(st):
    from resopt.generic_ar.infer import load
    from resopt.generic_ar.physics import Physics
    from resopt.hm.param import _device
    a = st.c.get("ar_surrogate", {})
    al = a.get("active", {})
    n0, batch, max_runs = int(al.get("initial", 5)), int(al.get("batch", 3)), int(al.get("max_runs", 20))
    E, C, w_phys = int(al.get("ensemble", 3)), int(al.get("candidates", 100)), float(al.get("w_phys", a.get("w_phys", 1.0)))
    ep0, ep1, tol = int(al.get("epochs_initial", a.get("epochs", 150))), int(al.get("epochs_round", 50)), float(al.get("tol", 0.02))
    out = st.out / "surrogate_al"
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(str(_device()))
    test = [p for p in stage_surrogate_test(st) if p]
    test_runs = _runs(test)
    val = test  # all held-out test runs validate
    pool = [p for p in st.state["prior_outputs"] if p][:n0]
    template = _runs(pool[:1])[0]
    act = template.static[-1] > 0
    # unlabelled inputs for the physics loss
    nv = int(al.get("virtual", 100))
    vfile = make_virtual(st, template, nv, out / "virtual.npz")
    st.log(f"active learning: {n0} initial NVRS runs, +{batch} per round to {max_runs}; ensemble of {E}, "
           f"{C} candidates per round, physics loss w={w_phys} on labelled states and {nv} virtual inputs")
    curve = st.state.get("al_curve", [])
    rnd = len(curve)
    prev = None
    while True:
        rd = out / f"round{rnd:02d}"
        rd.mkdir(exist_ok=True)
        t0 = time.time()
        for e in range(E):
            init = (out / f"round{rnd - 1:02d}" / f"m{e}.pt") if rnd > 0 else None
            _train(st, pool, val, rd / f"m{e}.pt", ep1 if init else ep0, 100 * rnd + e, a, init, vfile, w_phys)
        err = test_error(rd / "m0.pt", test_runs, dev, st.t_hist)
        curve.append({"round": rnd, "nvrs_runs": len(pool), "train_s": round(time.time() - t0), **err})
        st.state["al_curve"] = curve
        st._save_state()
        st.log(f"  round {rnd}: {len(pool)} NVRS runs -> held-out state RMSE {err['state_rmse']:.4f} "
               f"(forecast {err['state_rmse_forecast']:.4f}), forecast well-rate error {err['rate_err_forecast']:.3f}")
        if len(pool) >= max_runs or (prev is not None and prev - err["state_rmse"] < tol * prev):
            break
        prev = err["state_rmse"]
        # acquisition on free candidates
        models = [load(rd / f"m{e}.pt", dev) for e in range(E)]
        phys = Physics(Path(pool[0]).parent / "FIELD.DATA", Path(pool[0]).parent / "CASE.DATA", models[0][2])
        Mc, _ = st.prior_rock(C, 5000 + rnd)
        rngc = np.random.default_rng(5000 + rnd)
        plans = [st.random_scenario(rngc) for _ in range(C)]
        dis, res = np.zeros(C), np.zeros(C)
        t1 = time.time()
        for c in range(C):
            stat = static_of(template, ps.to_k(Mc[c]), st.poro_of(Mc[c]))
            R, S = [], []
            for e, (net, head, s, dtm) in enumerate(models):
                from resopt.generic_ar.dataset import scaled
                q, cells = controls(template, plan_wells(st, plans[c]), act, s, st.t_hist)
                u0 = scaled(template, s)[0][0]
                r_, sw, ph = rollout(net, head, s, dtm, stat, q, template.t, cells, u0, dev,
                                     phys if e == 0 else None)
                R.append(r_ / s.r_scale)
                S.append(sw)
                if e == 0:
                    res[c] = ph
            dis[c] = float(np.std(R, 0).mean() + np.std(S, 0)[act].mean())
        score = (np.argsort(np.argsort(dis)) + np.argsort(np.argsort(res))) / 2.0
        pick = np.argsort(-score)[:min(batch, max_runs - len(pool))]
        st.log(f"  acquisition over {C} candidates in {time.time() - t1:.0f}s: picked {pick.tolist()} "
               f"(disagreement {dis[pick].round(3).tolist()}, residual {res[pick].round(4).tolist()}; "
               f"pool median {np.median(dis):.3f}, {np.median(res):.4f})")
        outs = st.run(f"surrogate_al/nvrs{rnd:02d}", [(ps.to_k(Mc[i]), st.poro_of(Mc[i])) for i in pick],
                      [st.forecast_schedule(plans[i]) for i in pick], tend=st.t_fore)
        pool += [str(o) for o in outs if o]
        rnd += 1
    final = out / "generic_ar.pt"
    import shutil
    shutil.copy2(rd / "m0.pt", final)
    st.state["surrogate_al"] = {"model": str(final), "nvrs_runs": len(pool), "runs": pool}
    st._save_state()
    return curve


def score_baseline(st):
    """The passive surrogate on the same held-out runs (for the comparison)."""
    from resopt.hm.param import _device
    test_runs = _runs([p for p in stage_surrogate_test(st) if p])
    err = test_error(st.out / "surrogate" / "generic_ar.pt", test_runs, torch.device(str(_device())), st.t_hist)
    n = len([o for o in st.state.get("prior_outputs", []) if o])
    st.state["baseline_score"] = {"nvrs_runs": n, **err}
    st._save_state()
    st.log(f"  passive baseline ({n} NVRS runs, physics loss on): held-out state RMSE {err['state_rmse']:.4f} "
           f"(forecast {err['state_rmse_forecast']:.4f}), forecast well-rate error {err['rate_err_forecast']:.3f}")
    return err
