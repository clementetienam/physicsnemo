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

"""Forecast optimisation for the study: from history_end to forecast_end on the matched model.

Decision vector (all in [0, 1]):
  controls   the injection rate of each existing injector and the liquid-rate target of
             each existing producer
  new wells  per slot: kind (producer / injector), I, J, rate
``target`` restricts it to the controls, the new-well locations, or both.

Questions it answers:
  * does re-allocating the existing wells' rates raise NPV and cut the water cut?
  * do new wells pay -- the same optimisation with 0, 1, ..., max_new_wells new wells
  * where would a new well go -- NPV of one new producer (and injector) over an IJK grid
  * at which rates -- NPV over the injection rate and the producers' liquid rate

The objective is the mean NPV over ``realisations`` matched members (robust optimisation);
the best plans are confirmed with NVRS-CUDA on the same members.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from resopt import permspace as ps  # m <-> k: ln k or k / maxK

from resopt.optim.npv import Economics, Profile, npv


def place_well(i, j, taken, nx, ny, gap=3):
    """(i, j) moved to the nearest cell at least ``gap`` cells (Chebyshev) from every well in
    ``taken``, inside 2..nx-1 x 2..ny-1.  A random new producer once landed on I1's own cells
    (prior M0001: PN2 at 25,25): producer and injector in the same completions, the well
    model flipped and the field collapsed to 700 psi."""
    def ok(a, b):
        return all(max(abs(a - p), abs(b - q)) >= gap for p, q in taken)
    if ok(i, j):
        return i, j
    best = None
    for a in range(2, nx):
        for b in range(2, ny):
            if ok(a, b):
                d = (a - i) ** 2 + (b - j) ** 2
                if best is None or d < best[0]:
                    best = (d, a, b)
    return (best[1], best[2]) if best else (i, j)


class ForecastSpace:
    def __init__(self, st, n_new: int, target: str = "both"):
        o = st.c["optimisation"]
        self.st, self.n_new, self.target = st, int(n_new), target
        self.existing = list(st.syn.WELLS)
        self.inj_lim = (float(o["inj_rate_min"]), float(o["inj_rate_max"]))
        self.prod_lim = (float(o["prod_rate_min"]), float(o["prod_rate_max"]))
        nx, ny, _ = st.dims
        self.nx, self.ny = nx, ny
        self.gap = int(o.get("min_well_spacing", 3))
        self.n_ctrl = len(self.existing)
        self.base_u = None  # controls held when target == locations

    @property
    def dim(self):
        if self.target == "controls":
            return self.n_ctrl
        if self.target == "locations":
            return 3 * self.n_new  # kind, I, J (rate at mid-range)
        return self.n_ctrl + 4 * self.n_new

    def rate_indices(self):
        if self.target == "locations":
            return np.array([], int)
        idx = list(range(self.n_ctrl)) + [self.n_ctrl + 4 * s + 3 for s in range(self.n_new)]
        return np.array([i for i in idx if i < self.dim], int)

    def _r(self, u, kind):
        lo, hi = self.inj_lim if kind == "INJ" else self.prod_lim
        return lo + float(np.clip(u, 0, 1)) * (hi - lo)

    def decode(self, x) -> dict:
        x = np.clip(np.asarray(x, float), 0, 1)
        if self.target == "locations":
            ctrl = self.base_u if self.base_u is not None else np.full(self.n_ctrl, 0.5)
            slots = [np.r_[x[3 * s:3 * s + 3], 0.5] for s in range(self.n_new)]
        elif self.target == "controls":
            ctrl, slots = x, []
        else:
            ctrl = x[:self.n_ctrl]
            slots = [x[self.n_ctrl + 4 * s:self.n_ctrl + 4 * s + 4] for s in range(self.n_new)]
        plan = {"inj": {}, "lrat": {}, "new": [], "new_rate": {}}
        for u, (n, _, _, kind) in zip(ctrl, self.existing):
            (plan["inj"] if kind == "INJ" else plan["lrat"])[n] = self._r(u, kind)
        taken = {(i, j) for _, i, j, _ in self.existing}
        for s, (uk, ui, uj, ur) in enumerate(slots):
            kind = "PROD" if uk < 0.5 else "INJ"
            i = int(round(2 + ui * (self.nx - 3)))
            j = int(round(2 + uj * (self.ny - 3)))
            i, j = place_well(i, j, taken, self.nx, self.ny, self.gap)
            taken.add((i, j))
            name = f"{'P' if kind == 'PROD' else 'I'}N{s + 1}"
            plan["new"].append((name, i, j, kind))
            plan["new_rate"][name] = self._r(ur, kind)
        return plan

    def encode_controls(self, plan) -> np.ndarray:
        u = []
        for n, _, _, kind in self.existing:
            lo, hi = self.inj_lim if kind == "INJ" else self.prod_lim
            v = plan["inj" if kind == "INJ" else "lrat"].get(n, 0.5 * (lo + hi))
            u.append((v - lo) / (hi - lo))
        return np.clip(np.array(u), 0, 1)


class Forward:
    """A plan -> mean field Profile over the matched realisations (surrogate or NVRS)."""

    def __init__(self, st, kind, hist_outputs, logks):
        self.st, self.kind = st, kind
        self.hist_outputs, self.logks = hist_outputs, logks
        self.n_evals = 0
        if kind == "surrogate":
            from resopt.generic_ar.dataset import load_run
            self.sur = st.surrogate()
            self.runs = [load_run(Path(o), Path(o).parent / "FIELD.DATA") for o in hist_outputs]

    def profile_one(self, plan, j) -> Profile:
        st = self.st
        if self.kind == "surrogate":
            wells = list(st.syn.WELLS) + list(plan["new"])
            rates = {**plan["inj"], **plan["lrat"], **plan["new_rate"]}
            t, R, names, inj = self.sur.forecast(self.runs[j], wells, rates, st.t_hist, st.t_fore, st.step)
            prod = ~inj
            qwi = np.full(len(t), sum(rates[n] for n, k in zip(names, inj) if k))
            return _profile(t - st.t_hist, R[:, prod, 0].clip(0).sum(1), R[:, prod, 2].clip(0).sum(1),
                            R[:, prod, 1].clip(0).sum(1), qwi, plan)
        raise RuntimeError("NVRS forecasts are run in batches: confirm()")

    def __call__(self, plan) -> Profile:
        self.n_evals += 1
        ps = [self.profile_one(plan, j) for j in range(len(self.runs))]
        return _mean_profile(ps, plan)


class ProxyForward(Forward):
    """A plan -> mean field Profile from the rock-and-controls rate proxy (resopt.generic_ar.
    rate_proxy): no states, no simulator.  For matched member j: its rock (the NVRS run of the
    member), its history controls to history_end, then the plan's controls (existing and new
    wells, new wells completed in every active layer of their column) to forecast_end; the
    proxy runs the whole schedule from t = 0 and the forecast part is kept."""

    def __init__(self, st, hist_outputs, logks, model="lstm_ar"):
        import torch
        from resopt.generic_ar import rate_proxy as rp
        from resopt.generic_ar.dataset import load_run
        from resopt.hm.param import _device
        self.st, self.kind, self.hist_outputs, self.logks, self.n_evals = st, "rate_proxy", hist_outputs, logks, 0
        self.runs = [load_run(Path(o), Path(o).parent / "FIELD.DATA") for o in hist_outputs]
        dev = torch.device(str(_device()))
        if model == "best":  # the proxy with the lowest held-out oil + gas relative error (rate_proxy.py test)
            import json as _json
            rel = _json.loads((st.out / "rate_proxy" / "metrics.json").read_text())["relative_error"]
            cand = {k: 0.5 * (v["WOPR"] + v["WGPR"]) for k, v in rel.items()
                    if k in ("lstm", "fno1d", "lstm_ar", "ccr_ar")}
            model = min(cand, key=cand.get)
            st.log(f"  rate proxy picked on the held-out runs (mean of WOPR and WGPR relative error): "
                   + ", ".join(f"{k} {v:.3f}" for k, v in sorted(cand.items(), key=lambda kv: kv[1])) + f" -> {model}")
        m, src = rp.load_proxy(st.surrogate_path(), st.out / "rate_proxy", model, dev)
        self.model, self.rp = m.to(dev).eval(), rp
        st.log(f"  forward: rate proxy {model} from {src}")

    def profile_one(self, plan, j) -> Profile:
        from resopt.generic_ar.dataset import bhp_limits, ctl_from_rates
        st, r = self.st, self.runs[j]
        act = r.static[-1] > 0
        nz, nx, ny = act.shape
        wells = list(st.syn.WELLS) + list(plan["new"])
        rates = {**plan["inj"], **plan["lrat"], **plan["new_rate"]}
        wl, inj, kr = [], {}, []
        for name, i, jj, kind in wells:
            cells = [(k, i - 1, jj - 1) for k in range(nz) if 0 <= i - 1 < nx and 0 <= jj - 1 < ny and act[k, i - 1, jj - 1]]
            if not cells:
                continue
            wl.append((name, cells)); inj[name] = kind == "INJ"
            kr.append((name, kind, float(rates.get(name, 0.0))))
        pb, _ib = bhp_limits(r)
        cap = float(st.c["optimisation"].get("inj_bhp_max", 6000.0))
        ctl_f = ctl_from_rates(kr, pb, cap)
        th = np.asarray(r.t, float)
        tf = np.arange(st.t_hist, st.t_fore + 1e-6, st.step)
        if tf[-1] < st.t_fore - 1e-6:
            tf = np.append(tf, st.t_fore)
        times = np.r_[th[th < st.t_hist - 1e-6], tf]
        n_h = int((th < st.t_hist - 1e-6).sum())
        ctls = list(r.ctl[:n_h]) + [ctl_f] * (len(times) - 1 - n_h)
        P = self.rp.infer(self.model, r.static, wl, inj, ctls, times)
        qo = sum(v[n_h:, 0] for v in P.values()); qw = sum(v[n_h:, 1] for v in P.values())
        qg = sum(v[n_h:, 2] for v in P.values())
        qwi = np.full(len(times) - 1 - n_h, sum(q for n, k, q in kr if k == "INJ"))
        return _profile(times[n_h + 1:] - st.t_hist, qo, qg, qw, qwi, plan)


def _profile(t, qo, qg, qw, qwi, plan):
    n_p = sum(1 for _, _, _, k in plan["new"] if k == "PROD")
    n_i = sum(1 for _, _, _, k in plan["new"] if k == "INJ")
    p = Profile(np.asarray(t, float), qo, qg, qw, qwi, n_p, n_i)
    p.extra["wct_end"] = float(qw[-1] / max(qo[-1] + qw[-1], 1e-9))
    return p


def _mean_profile(ps, plan):
    p = _profile(ps[0].t, np.mean([x.qo for x in ps], 0), np.mean([x.qg for x in ps], 0),
                 np.mean([x.qwp for x in ps], 0), np.mean([x.qwi for x in ps], 0), plan)
    return p


def econ_of(o) -> Economics:
    c = float(o.get("capex_new_well", 8e6))
    return Economics(oil_price=float(o["oil_price"]), gas_price=float(o["gas_price"]),
                     water_prod_cost=float(o["water_prod_cost"]), water_inj_cost=float(o["water_inj_cost"]),
                     discount_rate=float(o["discount_rate"]), opex_per_well_day=0.0,
                     capex_producer=c, capex_injector=c, water_treatment_capacity=1e12, injection_capacity=1e12)


def base_plan(st, hist_runs) -> dict:
    """Carry on as in the history: the injector's rate, the producers' last liquid rates."""
    plan = {"inj": {}, "lrat": {}, "new": [], "new_rate": {}}
    from resopt.cases.synthetic import INJ_RATE
    for n, _, _, kind in st.syn.WELLS:
        if kind == "INJ":
            plan["inj"][n] = INJ_RATE
        else:
            r = [run.rates[n][-1] for run in hist_runs if n in run.rates]
            plan["lrat"][n] = float(np.mean([x[0] + x[1] for x in r])) if r else 1000.0
    return plan


def _nvrs_profiles(st, plans, logks, tag):
    """NVRS forecasts: every plan on every matched realisation, from t = 0 (history then plan)."""
    from resopt.generic_ar.eclio import read_summary
    rocks, sch, idx = [], [], []
    for a, plan in enumerate(plans):
        for j, m in enumerate(logks):
            rocks.append((ps.to_k(m), st.poro_of(m)))
            sch.append(st.forecast_schedule(plan))
            idx.append((a, j))
    outs = st.run(tag, rocks, sch, tend=st.t_fore)
    per = {}
    for (a, j), o in zip(idx, outs):
        if o is None:
            continue
        S = read_summary(next(Path(o).rglob("*.SMSPEC")), next(Path(o).rglob("*.UNSMRY")))
        k = S.t > st.t_hist + 1e-6
        g = lambda key: np.asarray(S.vectors.get((key, "FIELD"), np.zeros(len(S.t))))[k]  # noqa: E731
        per.setdefault(a, []).append(_profile(S.t[k] - st.t_hist, g("FOPR"), g("FGPR"), g("FWPR"), g("FWIR"), plans[a]))
    return {a: _mean_profile(ps, plans[a]) for a, ps in per.items()}


def _member_runs(st, logks, poros=None):
    """Run records for matched members that were never simulated: the truth run's grid,
    times and history controls, with static channels 0-2 (log10 k_h, log10 k_v, phi) replaced
    by the member's.  ln k is flat in deck order (z, y, x); Run.static is (S, z, x, y).  The
    truth's k_v / k_h ratio is kept cell by cell."""
    import copy
    from resopt.generic_ar.dataset import load_run
    tr = Path(st.state["truth"])
    base = load_run(tr, tr.parent / "FIELD.DATA")
    nz, nx, ny = base.static.shape[1:]
    act = base.static[-1] > 0
    dv = base.static[1] - base.static[0]
    out = []
    for i_, m in enumerate(logks):
        r = copy.copy(base)
        s = base.static.copy()
        lk = np.asarray(m, float).reshape(nz, ny, nx).transpose(0, 2, 1)
        k10 = np.log10(np.maximum(ps.to_k(lk), 1e-3))
        s[0] = np.where(act, k10, s[0])
        s[1] = np.where(act, k10 + dv, s[1])
        ph = st.poro_of(lk) if poros is None else np.asarray(poros[i_], float).reshape(nz, ny, nx).transpose(0, 2, 1)
        s[2] = np.where(act, ph, s[2])
        r.static = s.astype(np.float32)
        out.append(r)
    return out


def _pick_hm(st, hm, which="best"):
    """The history match the optimisation runs on: ``best`` (lowest held-back NRMSE of the
    posterior among the finished runs), ``last``, or a tag."""
    live = {t: r for t, r in hm.items() if (st.out / t / "posterior.npz").exists()}
    if which == "last":
        return list(live.items())[-1]
    if which in live:
        return which, live[which]
    ens = {t: r for t, r in live.items() if int(r.get("members", 1)) > 1} or live  # robust: an ensemble
    def key(t):  # held-back NRMSE; the assimilated one when the whole history is assimilated
        v = float(ens[t]["heldback_nrmse"]["posterior"])
        return v if np.isfinite(v) else float(ens[t]["assim_nrmse"]["posterior"])
    t = min(ens, key=key)
    return t, live[t]


def _member_order(st, tag):
    """Members of a matched ensemble: the best fit first (the user, 2026-12-05: the best model, not
    the MAP), then by assimilated misfit."""
    from resopt.hm import observations as obs
    z = np.load(st.out / tag / "posterior.npz")
    n = len(z["logk"])
    first = [int(z["best_idx"])] if "best_idx" in z.files else [int(z["map_idx"])]
    lay = st.layout()
    d = np.array(st.state["d_obs"], float)
    G = np.asarray(z["G"], float)[:n]
    h = st.c["history_matching"]
    want = [str(q).upper() for q in (h.get("data") or [])]
    kw = np.concatenate([np.full(len(lay.times), q in want) for q, _ in lay.rows]) if want else None
    if G.shape[1] != d.size and kw is not None and G.shape[1] == int(kw.sum()):
        # the matched rows (history_matching.data, e.g. no WGOR)
        lay = obs.Layout(lay.times, [r for r in lay.rows if r[0] in want], lay.producers, lay.injectors)
        d = d[kw]
    elif G.shape[1] != d.size:
        keep = np.concatenate([np.full(len(lay.times), q in obs.PRODUCER_QUANTITIES) for q, _ in lay.rows])
        lay, d = obs.rate_rows(lay), d[keep]
    Cd = obs.noise_variance(d, lay, {k: tuple(v) for k, v in (h.get("noise") or {}).items()}, h.get("data_scaling"))
    A = np.tile(lay.times, len(lay.rows)) <= st.t_assim
    rest = np.argsort(np.sum((G[:, A] - d[A]) ** 2 / Cd[A], axis=1))
    return list(dict.fromkeys(first + [int(i) for i in rest]))


def stage_optimise(st):
    from resopt.generic_ar.dataset import load_run
    from resopt.optim.enopt import enopt
    from resopt.optim.wells import ga, pso
    o = st.c["optimisation"]
    od = str(o.get("out_dir", "optimise"))  # one folder per optimiser when several run at once
    out = st.out / od
    out.mkdir(parents=True, exist_ok=True)
    hm = st.state.get("hm", {})
    if not hm:
        raise RuntimeError("optimisation needs a history match first (stage hm)")
    tag, res = _pick_hm(st, hm, o.get("hm_run", "best"))
    K = int(o.get("realisations", 5))
    order = _member_order(st, tag)[:K]
    z_ = np.load(st.out / tag / "posterior.npz")
    post = z_["logk"].astype(float)[order]
    pf_ = st.out / tag / "porosity.npy"
    poros = np.load(pf_).astype(float).reshape(len(z_["logk"]), -1)[order] if pf_.exists() else None
    hist_out = [p for p in res.get("posterior_outputs", []) if p]
    hist_out = [hist_out[i] for i in order if i < len(hist_out)] if hist_out else []
    st.log(f"  history match used: [{tag}] (held-back NRMSE {res['heldback_nrmse']['posterior']:.3g}); members "
           f"{list(map(int, order))} (best fit first, then by assimilated misfit)")
    kind = str(o.get("forward", "surrogate")).lower()
    st.log(f"optimise: {st.t_hist:g}-{st.t_fore:g} days on {len(post)} matched realisations of [{tag}], "
           f"forward {kind}, optimiser {o['optimiser']}, target {o.get('target', 'both')}")
    if kind == "surrogate":
        st.stage_surrogate(False)
    hist_runs = [load_run(Path(p), Path(p).parent / "FIELD.DATA") for p in hist_out]
    if not hist_out:
        # no NVRS runs of the matched members (verify_with_nvrs off): every member shares the
        # history schedule, so take the truth run's grid and controls and put each member's rock in
        hist_runs = _member_runs(st, post, poros)
        st.log(f"  no NVRS runs of the matched members: {len(hist_runs)} members built from the truth run's "
               "grid and history controls with each member's ln k and porosity")
    econ = econ_of(o)
    if kind == "best":  # the best of the nine well models: a rock proxy, or the surrogate with that head
        b_ = st.best_well_model() or "states"
        kind = "surrogate" if b_.startswith("states") else "rate_proxy"
        if kind == "rate_proxy":
            o = {**o, "rate_proxy_model": b_}
        st.log(f"  forward: best of the nine well models = {b_} -> {kind}")
    if kind == "rate_proxy":  # rock + controls -> rates, no states (resopt.generic_ar.rate_proxy)
        fwd = ProxyForward(st, hist_out, post, model=str(o.get("rate_proxy_model", "lstm_ar")))
    else:
        fwd = Forward(st, "surrogate", hist_out, post) if kind == "surrogate" else None
    if fwd is None:
        raise RuntimeError("optimisation forward 'nvrs' searches with NVRS only for confirm_top; set forward: surrogate")
    if not hist_out:
        fwd.runs = hist_runs
    base = base_plan(st, hist_runs)
    p0 = fwd(base)
    v0, i0 = npv(p0, econ)
    st.log(f"  carry on as now: NPV {v0 / 1e6:8.1f} M$, field water cut at {st.t_fore:g} d {p0.extra['wct_end']:.2f}")
    results = {"base": {"plan": base, "npv": v0, "wct_end": p0.extra["wct_end"], "info": i0}}
    for n_new in range(0, int(o.get("max_new_wells", 2)) + 1):
        target = o.get("target", "both")
        if n_new == 0 and target == "locations":
            continue
        sp = ForecastSpace(st, n_new, "controls" if n_new == 0 else target)
        sp.base_u = sp.encode_controls(base)
        t0 = time.time()
        opt = str(o["optimiser"])
        trace = []  # best plan per GA generation / EnOpt iteration, for the report's 3-D GIFs and NPV movie

        def cb(h, plan, n_new=n_new, trace=trace):
            trace.append({"stage": "GA", "step": int(h["gen"]), "npv": float(h["best"]),
                          "mean": float(h.get("mean", h["best"])), "plan": plan})
            st.log(f"    [{n_new} new] gen {h['gen']:2d} best NPV {h['best'] / 1e6:8.1f} M$")
        if opt in ("GA", "GA+EnOpt"):
            r = ga(sp, fwd, econ, pop=int(o["population"]), gens=int(o["generations"]), workers=1, callback=cb)
        elif opt in ("PSO", "PSO+EnOpt"):  # PSO+EnOpt: PSO places the wells, EnOpt tunes the rates
            r = pso(sp, fwd, econ, swarm=int(o["population"]), iters=int(o["generations"]), workers=1, callback=cb)
        else:
            r = None
        x = r.best_x if r is not None else np.r_[sp.base_u, np.full(sp.dim - len(sp.base_u), 0.5)][:sp.dim]
        if opt in ("EnOpt", "GA+EnOpt", "PSO+EnOpt") and sp.rate_indices().size:
            ri = sp.rate_indices()

            def full(u, x=x, ri=ri):
                z = np.array(x, float)
                z[ri] = u
                return z
            obj = lambda u, j: npv(_profile_j(fwd, sp.decode(full(u)), j), econ)[0]  # noqa: E731
            e = enopt(obj, x[ri], n_real=len(post), N=int(o["population"]), iters=int(o["generations"]), workers=1,
                      callback=lambda h, u: (trace.append({"stage": "EnOpt", "step": int(h["iter"]), "npv": float(h["J"]),
                                                           "mean": float(h["J"]), "plan": sp.decode(full(u))}),
                                             st.log(f"    [{n_new} new] EnOpt iter {h['iter']:2d} E[NPV] {h['J'] / 1e6:8.1f} M$")))
            x = full(e.u)
        plan = sp.decode(x)
        p = fwd(plan)
        v, info = npv(p, econ)
        results[f"new_{n_new}"] = {"plan": plan, "npv": v, "wct_end": p.extra["wct_end"], "info": info,
                                   "seconds": time.time() - t0, "history": r.history if r is not None else [], "trace": trace}
        st.log(f"  {n_new} new well(s): NPV {v / 1e6:8.1f} M$ ({(v - v0) / 1e6:+.1f} vs carry on), water cut at "
               f"{st.t_fore:g} d {p.extra['wct_end']:.2f}; wells {plan['new']}; {time.time() - t0:.0f}s")
    best = max((k for k in results if k != "base"), key=lambda k: results[k]["npv"])
    st.log(f"  best: {best} -> {'new wells pay' if best != 'new_0' else 'no new well pays; re-allocate the rates'}")
    # confirm with NVRS-CUDA
    top = sorted((k for k in results), key=lambda k: -results[k]["npv"])[: int(o.get("confirm_top", 3))]
    if "base" not in top:
        top.append("base")
    prof = _nvrs_profiles(st, [results[k]["plan"] for k in top], post, f"{od}/confirm")
    for a, k in enumerate(top):
        if a in prof:
            v, _ = npv(prof[a], econ)
            results[k]["npv_nvrs"], results[k]["wct_end_nvrs"] = v, prof[a].extra["wct_end"]
            st.log(f"  NVRS check {k:7s}: NPV {v / 1e6:8.1f} M$ ({kind} {results[k]['npv'] / 1e6:8.1f}), "
                   f"water cut {prof[a].extra['wct_end']:.2f}")
    results["sweeps"] = sweeps(st, fwd, econ, base, o)
    (out / "results.json").write_text(json.dumps(results, indent=1, default=float))
    st.state["optimise"] = {"best": best, "file": str(out / "results.json")}
    st._save_state()
    return results


def _profile_j(fwd, plan, j):
    return fwd.profile_one(plan, j)


def sweeps(st, fwd, econ, base, o) -> dict:
    """NPV over a new well's IJK, over the number of new wells (from the scenarios), and rates."""
    nx, ny, _ = st.dims
    s = int(o.get("sweep_spacing", 4))
    I = list(range(3, nx - 1, s))
    J = list(range(3, ny - 1, s))
    st.log(f"  sweeps: one new producer / injector over a {len(I)} x {len(J)} IJK grid; rate grid "
           f"{o.get('sweep_rates', 8)} x {o.get('sweep_rates', 8)}")
    out = {"I": I, "J": J}
    for kind, rate in (("PROD", 0.5 * (float(o["prod_rate_min"]) + float(o["prod_rate_max"]))),
                       ("INJ", 0.5 * (float(o["inj_rate_min"]) + float(o["inj_rate_max"])))):
        G = np.zeros((len(I), len(J)))
        W = np.zeros_like(G)
        name = "PN1" if kind == "PROD" else "IN1"
        for a, i in enumerate(I):
            for b, j in enumerate(J):
                plan = {**base, "new": [(name, i, j, kind)], "new_rate": {name: rate}}
                p = fwd(plan)
                G[a, b], W[a, b] = npv(p, econ)[0], p.extra["wct_end"]
        out[f"npv_new_{kind.lower()}"] = G.tolist()
        out[f"wct_new_{kind.lower()}"] = W.tolist()
    n = int(o.get("sweep_rates", 8))
    qi = np.linspace(float(o["inj_rate_min"]), float(o["inj_rate_max"]), n)
    ql = np.linspace(float(o["prod_rate_min"]), float(o["prod_rate_max"]), n)
    R = np.zeros((n, n))
    Wr = np.zeros((n, n))
    for a, vi in enumerate(qi):
        for b, vl in enumerate(ql):
            plan = {**base, "inj": {k: vi for k in base["inj"]}, "lrat": {k: vl for k in base["lrat"]}}
            p = fwd(plan)
            R[a, b], Wr[a, b] = npv(p, econ)[0], p.extra["wct_end"]
    out.update(inj_rates=qi.tolist(), prod_rates=ql.tolist(), npv_rates=R.tolist(), wct_rates=Wr.tolist())
    return out
