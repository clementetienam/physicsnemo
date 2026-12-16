"""Well placement with NVRS-CUDA as the forward model, in under an hour (user 2026-12-15).

Why: the surrogate's state networks never see producers (their well channels drop the -1 producer flag),
so a surrogate placement scored 16,813 M$ where NVRS-CUDA gave -64,249 M$ for the same plan.

1. Locations: a small GA (placement.yaml population / generations, capped by NORNE_PLACE_GA_MIN minutes),
   every plan run in NVRS-CUDA on the matched deck, the field's history schedule kept and the plan's wells
   added (the case the NVRS check has always run).  Injectors at a fixed rate, producers on the oil target.
2. Rates: constrained SLSQP on the injection rates and the producers' oil targets, NVRS-CUDA forward,
   forward-difference gradients run in parallel, the water limits as hard constraints
   (field water produced <= water_treatment_capacity, injected <= injection_capacity), capped by
   NORNE_PLACE_SLSQP_MIN minutes.  The objective is the NPV without the water penalty.
3. The answer is the best feasible plan seen (best penalised NPV if none is feasible), already an NVRS-CUDA
   result: runs/optimise/result.json, nvrs_check.json, live.json, placement_nvrs.json.

Runs go to both GPUs (NORNE_PLACE_GPUS, default 0,1) with NORNE_PLACE_SLOTS runs per GPU at once (default 2).
Every distinct plan is run once (cache).  The whole search stops at NORNE_PLACE_MAX_MIN (default 55) minutes.

    python runs/norne_wf/placement_nvrs.py        # from nvrs_cuda_resopt, Windows .venv
"""
import json
import os
import queue
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R))
from resopt import paths, pipeline  # noqa: E402

H = R / "runs" / "norne_wf"
YAML = H / "placement.yaml"
T0 = time.time()
MAX_S = 60.0 * float(os.environ.get("NORNE_PLACE_MAX_MIN", "55"))
GA_S = 60.0 * float(os.environ.get("NORNE_PLACE_GA_MIN", "22"))
# (2026-12-16) objective: "field" = NPV of the whole field with the plan minus that of the history wells alone (one
# extra run at the start); "wells" = the new wells' own NPV, as before. The new wells took more oil from the history
# producers than they added (the 15 Dec plan: wells +935.9 M$, field -993.5 M$), so the field's gain is the default.
OBJ = os.environ.get("NORNE_PLACE_OBJECTIVE", "field").strip().lower()
LINE = "-" * 78


def say(msg=""):
    print(msg, flush=True)


def elapsed():
    return time.time() - T0


class Pool:
    """NVRS-CUDA runs of plans, several at once over the GPUs; every distinct plan runs once."""

    def __init__(self, make_forward, econ, gpus, slots):
        from resopt.optim.npv import npv
        self._npv, self.econ = npv, econ
        self.q = queue.Queue()
        for s in range(slots):
            for g in gpus:
                self.q.put(make_forward(g, s))
        self.n_par = len(gpus) * slots
        self.cache, self.lock, self.n_runs, self.run_s = {}, threading.Lock(), 0, []
        self.score = None  # profile -> (J, info); None: the new wells' own NPV

    @staticmethod
    def key(plan):
        return tuple((w.kind, w.i, w.j, w.k1, w.k2, round(w.rate, 1)) for w in plan.wells)

    def _one(self, plan):
        k = self.key(plan)
        with self.lock:
            if k in self.cache:
                return self.cache[k]
        fwd = self.q.get()
        t = time.time()
        try:
            # J, info = self._npv(fwd(plan), self.econ)
            prof = fwd(plan)
            J, info = self.score(prof) if self.score else self._npv(prof, self.econ)
        except Exception as ex:  # a failed run is a bad plan, not the end of the search
            J, info = -1e30, {"error": str(ex)[:300], "feasible": False, "penalty": 0.0}
        finally:
            # each run leaves about 1.4 GB: this forward's own run folders go once the rates are read
            # (each forward has its own workdir and runs one plan at a time)
            if os.environ.get("NORNE_PLACE_KEEP_RUNS", "0") != "1":
                for d in Path(fwd.workdir).glob("*"):
                    shutil.rmtree(d, ignore_errors=True)
            self.q.put(fwd)
        with self.lock:
            self.cache[k] = (J, info)
            self.n_runs += 1
            self.run_s.append(time.time() - t)
        return J, info

    def run(self, plans):
        with ThreadPoolExecutor(max_workers=self.n_par) as ex:
            return list(ex.map(self._one, plans))


def unpenalised(J, info):
    return J + float(info.get("penalty", 0.0))


def main():
    from resopt.optim.forward import NVRSForward
    from resopt.optim.npv import Economics
    from resopt.optim.wells import Plan, Space, SubSpace, Well
    from scipy.optimize import minimize

    pipeline.CONFIG[0] = YAML
    c = pipeline.cfg()["optimisation"]
    econ = Economics(oil_price=c["oil_price"], gas_price=c["gas_price"], water_prod_cost=c["water_prod_cost"],
                     water_inj_cost=c["water_inj_cost"], discount_rate=c["discount_rate"],
                     water_treatment_capacity=c["water_treatment_capacity"],
                     injection_capacity=c["injection_capacity"], capex_producer=c["capex_producer"],
                     capex_injector=c["capex_injector"], penalty_water=c.get("penalty", 1300.0),
                     penalty_inj=c.get("penalty", 1300.0))
    # the producers' oil target and the horizon the earlier NVRS checks used (the per-well forward's control)
    ch = json.loads((paths.NORNE / "MODELS" / "PERWELL" / "perwell_choice.json").read_text())
    ctrl = np.asarray(ch["new_well_ctrl"], float)
    orat0 = float(ctrl[ctrl[:, 0] > 0, 0].mean()) if (ctrl[:, 0] > 0).any() else 1650.0
    t_end = float(np.asarray(ch["t_days"], float)[-1])
    base = Path(c["base_deck"])
    gpus = [int(g) for g in os.environ.get("NORNE_PLACE_GPUS", "0,1").split(",") if g.strip()]
    slots = int(os.environ.get("NORNE_PLACE_SLOTS", "2"))
    wroot = Path(os.environ.get("TEMP", "/tmp")) / "placement_nvrs"
    mk = lambda g, s: NVRSForward(base, nvrs_bin=f"{paths.NVRS_BUILD_CUDA}/nvrs_cuda", t_end=t_end, gpus=[g],  # noqa: E731
                                  keep_history=True, prod_orat=orat0, workdir=wroot / f"gpu{g}_slot{s}")
    pool = Pool(mk, econ, gpus, slots)

    # field-level objective: the history wells alone, once, then each plan scored by what it adds to the field
    import dataclasses
    from resopt.optim.npv import Profile, npv as _npv
    econ_f = dataclasses.replace(econ, water_treatment_capacity=1e30, injection_capacity=1e30,
                                 penalty_water=0.0, penalty_inj=0.0)  # the history alone exceeds the field limits
    base_npv, base_msg = None, ""
    if OBJ == "field":
        empty = Plan([])
        empty.schedule = lambda *a, **k: ""  # the history schedule, nothing added
        f0 = pool.q.get()
        try:
            fb = f0(empty).extra["field"]
        finally:
            pool.q.put(f0)
        base_npv = _npv(Profile(fb["t"], fb["FOPR"], fb["FGPR"], fb["FWPR"], fb["FWIR"], 0, 0), econ_f)[0]
        base_msg = f"  {'field NPV, history wells alone':34s} {base_npv / 1e6:,.1f} M$ (one NVRS-CUDA run, {elapsed() / 60:.1f} min)"

        def score(prof):
            J, info = _npv(prof, econ)  # the new wells: water limits, penalty, feasibility as before
            f = prof.extra["field"]
            fp = Profile(f["t"], f["FOPR"], f["FGPR"], f["FWPR"], f["FWIR"], prof.n_prod, prof.n_inj)
            gain = _npv(fp, econ_f)[0] - base_npv
            info.update(wells_npv=J + info["penalty"], field_gain=gain, field_npv=gain + base_npv,
                        field_oil=float(np.sum(fp.qo * np.diff(np.concatenate([[0.0], fp.t])))))
            return gain - info["penalty"], info
        pool.score = score

    (nx, ny, nz), act, _, perm, _ = pipeline.case_grid()
    act = act.reshape(nz, ny, nx).transpose(2, 1, 0)
    perm = perm.reshape(nz, ny, nx).transpose(2, 1, 0)
    _mp = Path(c["base_deck"]).parent / "matched_perm.npy"  # the matched rock, as the CRM entrant used
    if _mp.exists():
        try:
            perm = np.asarray(np.load(_mp), float).reshape(nx, ny, nz)
        except Exception:
            pass
    space = Space(act, c["n_producers"], c["n_injectors"], c["rate_min"], c["rate_max"])
    inj0 = 0.5 * (c["rate_min"] + c["rate_max"])
    loc = SubSpace(space, target="locations", fixed_rate=inj0)

    opt = paths.RUNS / "optimise"
    if opt.exists():  # earlier results are moved aside, never deleted
        shutil.move(str(opt), str(opt.parent / f"optimise_before_{time.strftime('%Y%m%d_%H%M%S')}"))
    live = pipeline._Live(act, perm, "GA+SLSQP (NVRS-CUDA)")

    say(LINE + f"\n  Well placement, NVRS-CUDA forward   ({time.strftime('%c')})\n" + LINE)
    say(f"  {'GPUs':34s} {', '.join(map(str, gpus))} ({slots} runs per GPU at once)")
    say(f"  {'wells':34s} {c['n_producers']} producers, {c['n_injectors']} injectors")
    say(f"  {'producer oil target / BHP floor':34s} {orat0:.0f} sm3/day / 150 bar")
    say(f"  {'horizon':34s} {t_end:.0f} days, history wells kept")
    # say(f"  {'water limits (prod / inj)':34s} {econ.water_treatment_capacity:.0f} / {econ.injection_capacity:.0f} sm3/day")
    say(f"  {'water limits, new wells (prod / inj)':34s} {econ.water_treatment_capacity:.0f} / {econ.injection_capacity:.0f} sm3/day")
    say(f"  {'objective':34s} " + ("field NPV gain over the history wells alone" if OBJ == "field" else "the new wells' own NPV"))
    # say(f"  {'time cap (GA / total)':34s} {GA_S / 60:.0f} / {MAX_S / 60:.0f} min\n" + LINE)
    say(f"  {'time cap (GA / total)':34s} {GA_S / 60:.0f} / {MAX_S / 60:.0f} min")
    if base_msg:
        say(base_msg)
    say(LINE)

    best = {"J": -1e30, "plan": None, "info": None, "feasible": False, "stage": ""}

    def consider(plan, J, info, stage):
        f = bool(info.get("feasible", False))
        better = (f and not best["feasible"]) or (f == best["feasible"] and J > best["J"])
        if better:
            best.update(J=J, plan=plan, info=info, feasible=f, stage=stage)

    # ── 1. locations: GA, every plan in NVRS-CUDA ────────────────────────────────────────────────────
    pop = int(os.environ.get("NORNE_PLACE_POP", c.get("population", 12)))
    pop = min(pop, 12)
    gens = int(os.environ.get("NORNE_PLACE_GENS", "5"))
    rng = np.random.default_rng(0)
    D = loc.dim
    X = rng.random((pop, D))
    say(f"  Stage 1, locations: GA, population {pop}, up to {gens} generations")
    say(f"  {'gen':>4s} {'best NPV M$':>12s} {'mean M$':>10s} {'feasible':>9s} {'runs':>5s} {'min':>6s}")
    hist = []
    for g in range(gens):
        plans = [loc.decode(x) for x in X]
        out = pool.run(plans)
        f = np.array([J for J, _ in out])
        for p, (J, info) in zip(plans, out):
            consider(p, J, info, "GA")
        o = np.argsort(-f)
        nfeas = sum(bool(i.get("feasible")) for _, i in out)
        hist.append({"stage": "GA", "gen": g, "best": float(f[o[0]]), "mean": float(np.mean(f[f > -1e29]))})
        live.add("GA", g + 1, float(f[o[0]]), plans[o[0]])
        say(f"  {g + 1:4d} {f[o[0]] / 1e6:12.1f} {hist[-1]['mean'] / 1e6:10.1f} {nfeas:4d}/{len(f):<4d} "
            f"{pool.n_runs:5d} {elapsed() / 60:6.1f}")
        if g == gens - 1 or elapsed() > GA_S:
            break
        # next generation: elites kept, tournament + SBX + polynomial mutation (as resopt.optim.wells.ga)
        kids = [X[o[e]].copy() for e in range(2)]
        pm = 1.0 / D
        while len(kids) < pop:
            a, b = (X[max(rng.integers(pop, size=2), key=lambda z: f[z])] for _ in range(2))
            c1, c2 = a.copy(), b.copy()
            if rng.random() < 0.9:
                u = rng.random(D)
                beta = np.where(u <= 0.5, (2 * u) ** (1 / 16), (1 / (2 * (1 - u))) ** (1 / 16))
                c1, c2 = 0.5 * ((1 + beta) * a + (1 - beta) * b), 0.5 * ((1 - beta) * a + (1 + beta) * b)
            for cc in (c1, c2):
                m = rng.random(D) < pm
                u = rng.random(D)
                d = np.where(u < 0.5, (2 * u) ** (1 / 21) - 1, 1 - (2 * (1 - u)) ** (1 / 21))
                cc[m] += d[m]
                kids.append(np.clip(cc, 0, 1))
        X = np.array(kids[:pop])
    ga_best = best["plan"]
    say(f"  GA best: {best['J'] / 1e6:.1f} M$ ({'feasible' if best['feasible'] else 'over the water limits'}), "
        f"{pool.n_runs} NVRS-CUDA runs, {elapsed() / 60:.1f} min\n" + LINE)

    # ── 2. rates: SLSQP, NVRS-CUDA forward, water limits as hard constraints ───────────────────────────
    prods = [w for w in ga_best.wells if w.kind == "PROD"]
    injs = [w for w in ga_best.wells if w.kind == "INJ"]
    lo = np.array([c["rate_min"]] * len(injs) + [0.2 * orat0] * len(prods))
    hi = np.array([c["rate_max"]] * len(injs) + [2.5 * orat0] * len(prods))
    r0 = np.array([w.rate for w in injs] + [orat0] * len(prods))

    def plan_of(u):
        r = lo + np.clip(u, 0, 1) * (hi - lo)
        ws, k = [], 0
        for w in ga_best.wells:
            if w.kind == "INJ":
                ws.append(Well(w.name, w.kind, w.i, w.j, w.k1, w.k2, float(r[k])))
                k += 1
        for n, w in enumerate(prods):
            ws.append(Well(w.name, w.kind, w.i, w.j, w.k1, w.k2, float(r[len(injs) + n])))
        order = {w.name: n for n, w in enumerate(ga_best.wells)}
        return Plan(sorted(ws, key=lambda w: order[w.name]))

    class _Stop(Exception):
        pass

    H_FD = float(os.environ.get("NORNE_PLACE_FD", "0.04"))
    it = {"n": 0}

    def evals(us):
        if elapsed() > MAX_S:
            raise _Stop
        plans = [plan_of(u) for u in us]
        out = pool.run(plans)
        for p, (J, info) in zip(plans, out):
            consider(p, J, info, "SLSQP")
        return out

    S = 1e9
    capw, capi = econ.water_treatment_capacity, econ.injection_capacity
    fobj = lambda o: -unpenalised(*o) / S  # noqa: E731
    gw = lambda o: (capw - o[1].get("max_water_prod", 1e12)) / capw  # noqa: E731
    gi = lambda o: (capi - o[1].get("max_water_inj", 1e12)) / capi  # noqa: E731

    def at(u):
        return evals([u])[0]

    def grad(u, fn):
        u = np.asarray(u, float)
        steps = [np.clip(u + H_FD * np.eye(len(u))[n], 0, 1) for n in range(len(u))]
        out = evals([u] + steps)
        f0 = fn(out[0])
        return np.array([(fn(o) - f0) / max(s[n] - u[n], 1e-12) for n, (s, o) in enumerate(zip(steps, out[1:]))])

    def cb(u):
        it["n"] += 1
        J, info = at(u)
        live.add("SLSQP", it["n"], J, plan_of(u))
        say(f"  {it['n']:4d} {J / 1e6:12.1f} {unpenalised(J, info) / 1e6:12.1f} "
            f"{info.get('max_water_prod', 0):9.0f} {info.get('max_water_inj', 0):9.0f} "
            f"{'yes' if info.get('feasible') else 'no':>8s} {pool.n_runs:5d} {elapsed() / 60:6.1f}")

    u0 = np.clip((r0 - lo) / (hi - lo), 0, 1)
    say(f"  Stage 2, rates: SLSQP on {len(u0)} controls ({len(injs)} injection rates, {len(prods)} oil targets)")
    say(f"  {'iter':>4s} {'NPV M$':>12s} {'no penalty':>12s} {'max qw prod':>9s} {'max qw inj':>9s} "
        f"{'feasible':>8s} {'runs':>5s} {'min':>6s}")
    try:
        minimize(lambda u: fobj(at(u)), u0, jac=lambda u: grad(u, fobj), method="SLSQP",
                 bounds=[(0.0, 1.0)] * len(u0),
                 constraints=[{"type": "ineq", "fun": lambda u: gw(at(u)), "jac": lambda u: grad(u, gw)},
                              {"type": "ineq", "fun": lambda u: gi(at(u)), "jac": lambda u: grad(u, gi)}],
                 callback=cb, options={"maxiter": int(os.environ.get("NORNE_PLACE_SLSQP_IT", "10")), "ftol": 1e-4})
        stop = "converged or iteration cap"
    except _Stop:
        stop = f"time cap ({MAX_S / 60:.0f} min)"

    # ── answer ────────────────────────────────────────────────────────────────────────────────────────
    J, info, plan = best["J"], best["info"], best["plan"]
    wells = [{"name": w.name, "kind": w.kind, "i": w.i, "j": w.j, "k1": w.k1, "k2": w.k2, "rate": w.rate}
             for w in plan.wells]
    live.done(True)
    opt.mkdir(parents=True, exist_ok=True)
    (opt / "best_schedule.inc").write_text(plan.schedule(150.0, 450.0, orat0))
    res = {"optimiser": "GA+SLSQP (NVRS-CUDA)", "npv": J, "history": hist, "info": info, "wells": wells,
           "stage": best["stage"], "stop": stop}
    (opt / "result.json").write_text(json.dumps(res, indent=1, default=float))
    rs = np.asarray(pool.run_s, float)
    (opt / "nvrs_check.json").write_text(json.dumps(
        {"nvrs_runs": pool.n_runs, "nvrs_npv": J, "nvrs_seconds": round(elapsed(), 1), "nvrs_info": info,
         "optimiser": "GA+SLSQP", "optimiser_npv": J, "wells": wells, "forward": "NVRS-CUDA (every plan)",
         "proxy_npv": None, "perwell_npv": None}, indent=1, default=float))
    (opt / "placement_nvrs.json").write_text(json.dumps(
        {"minutes": round(elapsed() / 60, 1), "nvrs_runs": pool.n_runs, "run_seconds_mean": float(rs.mean()) if len(rs) else None,
         "gpus": gpus, "slots_per_gpu": slots, "stop": stop, "best_stage": best["stage"], "feasible": best["feasible"],
         "npv": J, "npv_without_penalty": unpenalised(J, info), "wells": wells, "ga_history": hist,
         "objective": OBJ, "field_npv_history_alone": base_npv}, indent=1, default=float))
    say(LINE + "\n  Placement answer (an NVRS-CUDA result)\n" + LINE)
    if OBJ == "field":
        for k, v in (("objective", "field NPV gain over the history wells alone"),
                     ("field gain", f"{info.get('field_gain', 0) / 1e6:,.1f} M$"),
                     ("field NPV with / without plan", f"{info.get('field_npv', 0) / 1e6:,.1f} / {(base_npv or 0) / 1e6:,.1f} M$"),
                     ("new wells' own NPV", f"{info.get('wells_npv', 0) / 1e6:,.1f} M$")):
            say(f"  {k:30s} {v}")
    for k, v in (("NPV", f"{J / 1e6:,.1f} M$"), ("within the water limits", "yes" if best["feasible"] else "no"),
                 ("found by", best["stage"]), ("revenue", f"{info.get('revenue', 0) / 1e6:,.1f} M$"),
                 ("water cost", f"{info.get('water_cost', 0) / 1e6:,.1f} M$"),
                 ("penalty", f"{info.get('penalty', 0) / 1e6:,.1f} M$"),
                 ("peak water prod / inj", f"{info.get('max_water_prod', 0):,.0f} / {info.get('max_water_inj', 0):,.0f} sm3/day"),
                 ("NVRS-CUDA runs", f"{pool.n_runs} (mean {rs.mean() if len(rs) else 0:.0f} s each)"),
                 ("wall clock", f"{elapsed() / 60:.1f} min"), ("SLSQP stopped", stop)):
        say(f"  {k:30s} {v}")
    say(f"\n  {'well':5s} {'type':9s} {'i':>4s} {'j':>4s} {'layers':>7s} {'control':>18s}")
    for w in plan.wells:
        ctl = f"{w.rate:.0f} sm3/d inj" if w.kind == "INJ" else f"ORAT {w.rate or orat0:.0f}, BHP 150"
        say(f"  {w.name:5s} {'injector' if w.kind == 'INJ' else 'producer':9s} {w.i:4d} {w.j:4d} {f'{w.k1}-{w.k2}':>7s} {ctl:>18s}")
    say(LINE)


if __name__ == "__main__":
    main()
