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

"""The end-to-end field study: simulate, history match, forecast, optimise.

    python -m resopt.study --config config/small3p.yaml [--stages truth,prior,hm,surrogate,optimise,report]

On a case with a known truth (resopt.cases.synthetic) the study is a closed loop:

  truth      NVRS-CUDA runs the truth over the history (0 .. history_end); its per-well
             data (WOPR WWPR WGPR WWCT WGOR, injector WBHP) are the observations
  prior      the prior ensemble (deck: priors.method, priors.ensemble_size) is simulated to
             forecast_end, each member with a random post-history scenario (new wells at
             random IJK, random rates): the history-matching prior, and the surrogate's
             training design in one batch of runs
  surrogate  the autoregressive surrogate trained on those runs (only if a forward model
             below asks for it and none exists, or retrain is set)
  hm         history matching on the data up to assimilate_until; every method
             (aREKI ESMDA EnKF EnRML IES DGN RML ADJOINT) on the chosen forward (NVRS or
             surrogate) in the chosen parameterisation (resopt.hm.param); the matched
             ensemble is then checked against the history it did not see
             (assimilate_until .. history_end)
  optimise   from history_end to forecast_end on the matched model: controls of the
             existing wells, and whether new wells pay, by EnOpt, GA+EnOpt, GA or PSO;
             NPV, water cut, sweeps of NPV over new-well IJK, well count and rates
  report     a self-contained HTML report, the Excel workbook, CSVs; every NVRS run keeps
             its ECLIPSE (ResInsight), RSM, CSV, VTK and HTML outputs

NVRS runs go through resopt.case.Ensemble: several per GPU, the real-time dt model
(OnlineDt) on by default and the online prior (NVRS's default) on.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

from resopt import paths  # noqa: E402
from resopt import permspace as ps  # m <-> k: ln k or k / maxK (history_matching.perm_space)
from resopt.case import Case, Ensemble, OnlineDt, nvrs_env  # noqa: E402
from resopt.hm import observations as obs  # noqa: E402
from resopt.study_optimise import place_well  # noqa: E402


def yes(v) -> bool:
    return str(v).strip().lower() in ("yes", "true", "1", "on")


def load_cfg(path) -> dict:
    import yaml
    c = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    c.setdefault("_config_path", str(path))  # the post-training steps re-read it
    return c


class Study:
    def __init__(self, cfg: dict, out: Path | None = None, log=print):
        self.c = cfg
        self.log = log
        w = cfg["workflow"]
        self.case = Case(w["case"])
        self.out = Path(out or paths.RUNS / "study" / self.case.name)
        self.out.mkdir(parents=True, exist_ok=True)
        s = cfg.get("simulation", {})
        self.gpus = list(w.get("gpus", [1]))
        self.per_gpu = int(w.get("runs_per_gpu", 2))
        self.mps = yes(w.get("mps", "Yes"))
        self.tc = str(s.get("binary", "nvrs_cuda")).endswith("_tc")
        self.extra = (f"JACOBIAN  TENSORCORE\nTCPRECISION {s.get('tc_precision', 'TF32')}\n" if self.tc else "")
        # The time step and the Newton start are learned ONLINE inside every NVRS run
        # (ONLINEDT and ONLINEPRIOR, both on by default in NVRS-CUDA): no file and no
        # earlier run.  online_dt: No turns the in-run learner off.  The older
        # between-run sequence (case.OnlineDt -> DTSEQFILE) is used only on request.
        self.dt = (OnlineDt.for_case(self.case.name, fallback=int(s.get("ml_timestep_fallback", 3)))
                   if str(s.get("online_dt", "Yes")).lower() == "between_runs" else None)
        if not yes(s.get("online_dt", "Yes")) and str(s.get("online_dt")).lower() != "between_runs":
            self.extra += "ONLINEDT 0\n"
        t = cfg["timeline"]
        self.t_hist, self.t_assim, self.t_fore = float(t["history_end"]), float(t["assimilate_until"]), float(t["forecast_end"])
        self.step = float(t.get("report_step", 120))
        from resopt.cases import synthetic as syn
        self.syn = syn
        self.dims = self.case.dims
        # the HM variable m: ln k (default) or k / maxK (the user, 2026-12-06: the actual permeability,
        # as Norne; maxK the largest permeability of the prior library, else priors.perm_max)
        sp = str(cfg.get("history_matching", {}).get("perm_space", "log")).lower()
        kmx = float(cfg["priors"].get("perm_max", 20000))
        if sp == "kmax" and cfg["priors"].get("file") and Path(cfg["priors"]["file"]).exists():
            with np.load(Path(cfg["priors"]["file"])) as z_:
                kmx = float(z_["perm"].max())
        ps.set_space(sp, kmx)
        self.lo, self.hi = float(ps.to_m(float(cfg["priors"].get("perm_min", 0.1)))), float(ps.to_m(kmx if sp == "kmax" else float(cfg["priors"].get("perm_max", 20000))))
        self.state = self._load_state()
        self._sync_space()

    def _sync_space(self):
        """prior.npz and the porosity fit in the HM variable's space: a prior stage run with another
        perm_space (ln k before 2026-12-06) is converted, not rerun -- the rocks are the same."""
        pf = self.out / "prior.npz"
        if not pf.exists():
            return
        with np.load(pf) as z:
            sp = str(z["space"]) if "space" in z.files else "log"
            M, poro = z["logk"].astype(float), z["poro"].astype(float)
            kx = float(z["k_max"]) if "k_max" in z.files else 1.0
        if sp == ps.mode() and (sp == "log" or abs(kx - ps.k_max()) < 1e-9):
            return
        k = np.exp(M) if sp == "log" else np.maximum(M, ps.EPS) * kx
        M = ps.to_m(k)
        A = np.vstack([np.ones(M.size), M.ravel()]).T
        self.state["poro_fit"] = np.linalg.lstsq(A, poro.ravel(), rcond=None)[0].tolist()
        tmp = self.out / "prior.tmp.npz"
        np.savez_compressed(tmp, logk=M.astype(np.float32), poro=poro.astype(np.float32), space=ps.mode(), k_max=ps.k_max())
        os.replace(tmp, pf)
        self._save_state()
        self.log(f"prior.npz and the porosity fit converted from {sp} to the HM variable {ps.name()} (maxK {ps.k_max():g} mD)")

    # ------------------------------------------------------------------ bookkeeping
    def _load_state(self):
        f = self.out / "state.json"
        return json.loads(f.read_text()) if f.exists() else {}

    def _save_state(self):
        p = self.out / "state.json"  # atomic: a crash mid-write never leaves a truncated state
        if os.environ.get("RESOPT_STATE_WRITE", "Yes").lower() in ("no", "false", "0"):
            return  # a helper process (a second GPU): only the main process writes the case's state
        tmp = p.with_suffix(f".json.{os.getpid()}.tmp")
        # history-matching runs recorded by another process on the same case (two GPUs at once) are
        # kept: merge the "hm" entries on disk before writing ours over them
        try:
            disk = json.loads(p.read_text()) if p.exists() else {}
            if isinstance(disk.get("hm"), dict):
                self.state["hm"] = {**disk["hm"], **self.state.get("hm", {})}
        except (OSError, ValueError):
            pass
        tmp.write_text(json.dumps(self.state, indent=1, default=float))
        os.replace(tmp, p)

    def ensemble(self) -> Ensemble:
        return Ensemble(self.gpus, self.per_gpu, mps=self.mps, online_dt=self.dt, tensorcore=self.tc, env=nvrs_env())

    def run(self, tag, rocks, schedules=None, tend=None) -> list:
        """Run members ``rocks`` [(perm, poro) | None] -> their OUTPUT dirs (None where a run failed)."""
        d = self.out / tag
        decks = []
        for k, r in enumerate(rocks):
            sch = schedules[k] if isinstance(schedules, list) else schedules
            perm, poro = (None, None) if r is None else r
            decks.append(self.case.member(d, k, perm, poro, schedule=sch, tend=tend, extra=self.extra))
        t0 = time.time()

        def done(i, deck, rc, s):
            self.log(f"    {tag} member {i:3d}: {'ok' if rc == 0 else f'FAILED rc={rc}'} in {s:6.1f}s")
        ens = self.ensemble()
        ens.plots = tag == "truth"  # the truth's report renders in the background
        rcs = ens.run(decks, on_done=done)
        self.log(f"  {tag}: {sum(r == 0 for r in rcs)}/{len(rcs)} runs in {time.time() - t0:.0f}s "
                 f"({len(self.gpus)} GPU x {self.per_gpu} per GPU{', MPS' if self.ensemble().mps else ''}"
                 f"{', Tensor Core' if self.tc else ''}{', online dt' if self.dt else ''})")
        return [dk.parent / "OUTPUT" if rc == 0 else None for dk, rc in zip(decks, rcs)]

    # ------------------------------------------------------------------ schedules
    def hist_schedule(self):
        return self.syn.well_records(self.syn.WELLS) + self.syn.tstep(self.t_hist, self.step)

    def forecast_schedule(self, plan: dict):
        """History, then at history_end the plan: {'inj': {name: rate}, 'lrat': {name: rate},
        'new': [(name, i, j, kind)], 'new_rate': {name: rate}} -> SCHEDULE text."""
        wells = list(self.syn.WELLS) + list(plan.get("new", []))
        rates = {**plan.get("inj", {}), **{n: r for n, r in plan.get("new_rate", {}).items() if n.startswith("I")}}
        lrat = {**plan.get("lrat", {}), **{n: r for n, r in plan.get("new_rate", {}).items() if n.startswith("P")}}
        # Injectors after history: BHP ceiling below the 7,000 psi of the history deck.  VREP is
        # parsed but not enforced by NVRS, so a plan whose producers cannot deliver their
        # targets would otherwise pressure the field up onto 7,000 psi and stall the solver
        # (prior M0001 failed at the switch, M0003 took 634 s).  Truth injector BHP peaks ~5,500.
        cap = float(self.c["optimisation"].get("inj_bhp_max", 6000.0))
        return (self.hist_schedule() + self.syn.well_records(wells, rates=rates, lrat=lrat, inj_bhp_max=cap)
                + self.syn.tstep(self.t_fore - self.t_hist, self.step))

    def random_history_plan(self, rng) -> dict:
        """The user, 2026-12-06: a deck per training run with the Gaussian rock and its own wells, so the
        surrogate generalises -- the number of producers and of injectors, their locations and their
        rates all random within the history window.  A quarter of the runs (keep_field_layout) keep the
        field's own wells, so the truth's layout is in the set too.  The controls change in 1 - 3 random
        periods on report steps: producers on BHP (as the history deck), injectors on rate, each drawn
        per period."""
        o = self.c["optimisation"]
        p = self.c["priors"].get("random_history", {}) or {}
        bhp_lo, bhp_hi = p.get("prod_bhp", [1400.0, 2400.0])
        inj_lo, inj_hi = p.get("inj_rate", [1500.0, 4500.0])
        np_lo, np_hi = p.get("n_producers", [2, 6])
        ni_lo, ni_hi = p.get("n_injectors", [1, 3])
        nx, ny, _ = self.dims
        sp = int(o.get("min_well_spacing", 3))
        keep = rng.random() < float(p.get("keep_field_layout", 0.25))
        if keep:
            wells = [(n_, int(i), int(j), k_) for n_, i, j, k_ in self.syn.WELLS]
        else:
            npr, nin = int(rng.integers(np_lo, np_hi + 1)), int(rng.integers(ni_lo, ni_hi + 1))
            wells, taken = [], set()
            for kind, cnt in (("INJ", nin), ("PROD", npr)):
                for m in range(cnt):
                    i, j = place_well(int(rng.integers(2, nx)), int(rng.integers(2, ny)), taken, nx, ny, sp)
                    wells.append((f"{'I' if kind == 'INJ' else 'P'}{m + 1}", int(i), int(j), kind))
                    taken.add((int(i), int(j)))
        inj_names = [w[0] for w in wells if w[3] == "INJ"]
        nstep = int(round(self.t_hist / self.step))
        nper = int(rng.integers(1, 4))
        cuts = sorted(rng.choice(np.arange(1, nstep), size=nper - 1, replace=False).tolist()) if nper > 1 else []
        bounds = [0, *cuts, nstep]
        periods = []
        for a_, b_ in zip(bounds[:-1], bounds[1:]):
            periods.append({"days": (b_ - a_) * self.step,
                            "bhp": {w[0]: float(rng.uniform(bhp_lo, bhp_hi)) for w in wells if w[3] == "PROD"},
                            # inj_rate is the field total, split at random over the injectors (several
                            # injectors at full rate each would pressure the field onto the BHP cap)
                            "inj": dict(zip(inj_names, (float(rng.uniform(inj_lo, inj_hi))
                                                        * rng.dirichlet(np.full(len(inj_names), 2.0))).tolist()))})
        return {"wells": wells, "periods": periods, "field_layout": bool(keep)}

    def random_history_schedule(self, plan: dict) -> str:
        cap = float(self.c["optimisation"].get("inj_bhp_max", 6000.0))
        return "".join(self.syn.well_records(plan["wells"], rates=pr["inj"], bhps=pr["bhp"], inj_bhp_max=cap)
                       + self.syn.tstep(pr["days"], self.step) for pr in plan["periods"])

    def random_scenario(self, rng) -> dict:
        """A random post-history scenario for the surrogate's training design."""
        o = self.c["optimisation"]
        plan = {"inj": {"I1": float(rng.uniform(o["inj_rate_min"], o["inj_rate_max"]))},
                "lrat": {n: float(rng.uniform(o["prod_rate_min"], o["prod_rate_max"]))
                         for n, *_ in self.syn.WELLS if n.startswith("P")},
                "new": [], "new_rate": {}}
        nx, ny, _ = self.dims
        for m in range(int(rng.integers(0, int(o.get("max_new_wells", 2)) + 1))):
            kind = "PROD" if rng.random() < 0.6 else "INJ"
            name = f"{'P' if kind == 'PROD' else 'I'}N{m + 1}"
            taken = {(w[1], w[2]) for w in self.syn.WELLS} | {(w[1], w[2]) for w in plan["new"]}
            i, j = place_well(int(rng.integers(2, nx)), int(rng.integers(2, ny)), taken, nx, ny,
                              int(o.get("min_well_spacing", 3)))
            plan["new"].append((name, i, j, kind))
            lo, hi = ((o["prod_rate_min"], o["prod_rate_max"]) if kind == "PROD" else (o["inj_rate_min"], o["inj_rate_max"]))
            plan["new_rate"][name] = float(rng.uniform(lo, hi))
        return self.balance_voidage(plan, float(rng.uniform(*o.get("vrr_range", (0.7, 1.2)))))

    def balance_voidage(self, plan: dict, vrr: float) -> dict:
        """Scale the injectors so reservoir-volume injection / withdrawal = vrr.  Independent
        draws put up to 2.3x the withdrawal back in (prior M0003: 2000 sm3/d injected against
        870 sm3/d of liquid): the field pressured up from 3,200 to 6,900 psi, onto the
        injectors' BHP limit, and NVRS chopped through every forecast step (634 s vs ~120 s).
        Withdrawal is liquid x Bo, Bo at the deck's mid-range."""
        o = self.c["optimisation"]
        bo = float(o.get("vrr_bo", 1.3))
        bw = float(o.get("vrr_bw", 1.03))
        inj = {**plan["inj"], **{n: r for n, r in plan["new_rate"].items() if n.startswith("I")}}
        prod = sum(plan["lrat"].values()) + sum(r for n, r in plan["new_rate"].items() if n.startswith("P"))
        tot = sum(inj.values())
        if tot <= 0 or prod <= 0:
            return plan
        f = vrr * prod * bo / (bw * tot)
        cap = float(o["inj_rate_max"])
        for n in inj:
            r = min(inj[n] * f, cap)
            (plan["inj"] if n in plan["inj"] else plan["new_rate"])[n] = r
        plan["vrr"] = vrr
        return plan

    # ------------------------------------------------------------------ rock
    def prior_rock(self, n, seed):
        from resopt.hm import priors
        p = self.c["priors"]
        m = str(p.get("method", "channels")).lower()
        act = self.case.actnum
        if m == "file":
            # a fixed ensemble (resopt.cases.mps_case: the MPSlib realisations other than the truth);
            # the first n members (all of them when n is larger: a library is then the ensemble itself)
            z = np.load(Path(p["file"]))
            nt = len(z["perm"])
            n_ens = max(int(p.get("ensemble_size", 50)), int(self.c["history_matching"].get("hm_members", 0) or 0))
            # a library (any other seed) comes from the members after the ensemble when the file holds
            # both, so it is independent of the ensemble it encodes
            sl = slice(nt - n, nt) if (seed != int(p.get("seed", 1)) and nt >= n_ens + n) else slice(0, n)
            perm, poro = z["perm"][sl].astype(float), z["poro"][sl].astype(float)
        elif m == "channels":
            perm, poro, _ = priors.channel_ensemble(self.dims, act, n, seed=seed)
        elif m in ("mps", "direct_sampling"):
            ti = priors.channel_training_image(160, 160, seed=seed)
            perm, poro, _ = priors.mps_ensemble(self.dims, act, ti, n, {0: (np.log(5), 0.5, 0.08, 0.02), 1: (np.log(1200), 0.35, 0.27, 0.02)},
                                                seed=seed)
        elif m == "mpslib":
            ti = priors.channel_training_image(160, 160, seed=seed)
            perm, poro, _ = priors.mpslib_ensemble(self.dims, act, ti, n, {0: (np.log(5), 0.5, 0.08, 0.02), 1: (np.log(1200), 0.35, 0.27, 0.02)},
                                                   method=p.get("mpslib_method", "mps_snesim_tree"), seed=seed)
        elif m in ("gaussian", "two-point"):
            n_c = int(np.prod(self.dims))
            perm, poro, _ = priors.two_point_ensemble(self.dims, act, np.full(n_c, 0.15), np.full(n_c, np.log(100)), n,
                                                      range_cells=p.get("range_cells", 8), seed=seed)
        else:
            raise ValueError(f"priors.method {m}: file, channels, mps, mpslib or gaussian")
        return ps.to_m(perm), poro

    def poro_of(self, logk):
        """Porosity of a log-permeability field: the one decoded with it by a joint perm + porosity
        parameterisation (VCAE), else the prior's own linear relation."""
        jp = getattr(self, "_joint_P", None)
        if jp is not None and np.ndim(logk) == 1:
            p_ = jp.poro_for(logk)
            if p_ is not None:
                return p_.astype(float)
        a, b = self.state["poro_fit"]
        return np.clip(a + b * np.asarray(logk), 0.02, 0.35)

    # ------------------------------------------------------------------ stages
    def stage_truth(self):
        self.log(f"truth: NVRS-CUDA on the truth, 0 .. {self.t_hist:g} days")
        out = self.run("truth", [None], self.hist_schedule(), tend=self.t_hist)[0]
        if out is None:
            raise RuntimeError("the truth run failed")
        lay = obs.layout(out, tuple(self.c["history_matching"]["data"]), int(round(self.t_hist / self.step)))
        d = obs.data(out, lay)
        self.state.update(truth=str(out), times=lay.times.tolist(), rows=lay.rows,
                          producers=lay.producers, injectors=lay.injectors, d_obs=d.tolist())
        self._save_state()
        self.log(f"  observations: {len(lay.rows)} series x {len(lay.times)} report times = {d.size} values")

    def layout(self):
        s = self.state
        return obs.Layout(np.array(s["times"]), [tuple(r) for r in s["rows"]], s["producers"], s["injectors"])

    def stage_prior(self):
        p = self.c["priors"]
        n = int(p.get("ensemble_size", 200))
        mode = str(p.get("simulate_to", "forecast")).lower()
        to_hist = mode in ("history", "history_random")
        if mode == "history_random":
            self.log(f"prior: {n} realisations ({p.get('method', 'channels')}), simulated to {self.t_hist:g} days, "
                     f"each with random well locations, extra wells and rates in 1 - 3 periods (the user, 2026-12-06)")
        elif to_hist:  # history matching only needs the history: the history schedule to t_hist
            self.log(f"prior: {n} realisations ({p.get('method', 'channels')}), simulated to {self.t_hist:g} days "
                     f"(the history schedule)")
        else:
            self.log(f"prior: {n} realisations ({p.get('method', 'channels')}), simulated to {self.t_fore:g} days "
                     f"with random post-history scenarios (the surrogate's design)")
        M, poro = self.prior_rock(n, int(p.get("seed", 1)))
        A = np.vstack([np.ones(M.size), M.ravel()]).T
        self.state["poro_fit"] = np.linalg.lstsq(A, poro.ravel(), rcond=None)[0].tolist()
        rng = np.random.default_rng(int(p.get("seed", 1)))
        if mode == "history_random":
            plans = [self.random_history_plan(rng) for _ in range(n)]
            sched = [self.random_history_schedule(pl) for pl in plans]
        else:
            plans = [self.random_scenario(rng) for _ in range(n)]
            sched = self.hist_schedule() if to_hist else [self.forecast_schedule(pl) for pl in plans]
        # each member with its own porosity field (perm and poro are both estimated); the linear
        # fit poro_fit stays for the methods that tie porosity to ln k
        outs = self.run("prior", [(ps.to_k(m), ph) for m, ph in zip(M, poro)],
                        sched,
                        tend=self.t_hist if to_hist else self.t_fore)
        np.savez_compressed(self.out / "prior.npz", logk=M.astype(np.float32), poro=np.asarray(poro, np.float32),
                            space=ps.mode(), k_max=ps.k_max())  # logk: the HM variable m (ln k or k / maxK)
        (self.out / "prior_plans.json").write_text(json.dumps(plans))
        self.state["prior_outputs"] = [str(o) if o else None for o in outs]
        self._save_state()

    def _data(self, outs, lay):
        D = []
        for o in outs:
            try:
                D.append(obs.data(Path(o), lay) if o else None)
            except FileNotFoundError:
                D.append(None)
        ok = [x for x in D if x is not None]
        fill = np.mean(ok, 0) if ok else np.zeros(lay.size)
        return np.array([x if x is not None else fill for x in D]), sum(x is None for x in D)

    # ------------------------------------------------------------------ surrogate
    def surrogate_path(self, which=None) -> Path:
        """The surrogate the workflow uses: ar_surrogate.use = active (physics + active
        learning, when trained) or passive."""
        which = which or str(self.c.get("ar_surrogate", {}).get("use", "active")).lower()
        al = self.state.get("surrogate_al", {}).get("model")
        if which == "active" and al and Path(al).exists():
            return Path(al)
        return self.out / "surrogate" / "generic_ar.pt"

    def stage_surrogate(self, force=False):
        path = self.surrogate_path("passive")
        a = self.c.get("ar_surrogate", {})
        # train.py writes the best model from epoch 1 on (Norne); an unfinished run is one whose
        # checkpoint.pth stops short of the epochs asked for -- that one resumes, not skips
        ck = path.with_name(path.stem + "_checkpoint.pth")
        unfinished = False
        if ck.exists() and not force:
            import torch
            c_ = torch.load(ck, map_location="cpu", weights_only=False)
            # stopped early (no improvement over the patience window) counts as finished
            unfinished = int(c_["epoch"]) < int(a.get("epochs", 150)) and not c_.get("stopped_early", False)
        if path.exists() and not force and not unfinished:
            self.log(f"surrogate: found {path} (retrain_surrogate: Yes to train again)")
            return
        runs = [o for o in self.state.get("prior_outputs", []) if o]
        # simulate_to: history (the user, 2026-12-06): the surrogate learns the 0 - history_end window only
        to_hist = str(self.c["priors"].get("simulate_to", "forecast")).lower() in ("history", "history_random")
        self.t_end_train = self.t_hist if to_hist else self.t_fore
        if str(a.get("train_on", "prior")).lower() in ("all", "prior+al"):  # + the active-learning runs
            runs += [o for o in self.state.get("surrogate_al", {}).get("runs", []) if o and o not in runs]
        self.log(f"surrogate: training the autoregressive surrogate on {len(runs)} NVRS runs "
                 f"(new IJK and controls after {self.t_hist:g} days; to {self.t_end_train:g} days)")
        path.parent.mkdir(parents=True, exist_ok=True)
        from resopt.generic_ar import train
        from resopt.hm.param import _device
        args = ["--runs", *runs, "--deck", "auto", "--out", str(path),
                "--epochs", str(a.get("epochs", 150)), "--width", str(a.get("width", 32)),
                "--J", str(a.get("J", 3)), "--K", str(a.get("K", 4)),
                "--horizon-frac", str(a.get("horizon_frac", 1.0)), "--device", str(_device()),
                "--lr", str(a.get("lr", 5e-4)), "--lr-final", str(a.get("lr_final", 5e-5)),
                "--phys-trust", str(a.get("phys_trust", 0.1)),
                # physics weight: learned (uncertainty) or gradient (balanced against the data gradient)
                "--phys-weighting", str(a.get("phys_weighting", "learned")).lower(),
                # CUDA graphs for the validation rollouts (YAML reads on / off as booleans)
                "--val-graphs", {True: "on", False: "off"}.get(a.get("val_graphs", "on"), str(a.get("val_graphs", "on")).lower()),
                "--phys-ramp", str(a.get("phys_ramp", 0.2)),
                "--well-model", str(a.get("well_model", "peaceman")),
                "--well-est", str(a.get("well_est", "legacy")),
                # (YAML reads on / off as booleans)
                "--well-pc", {True: "on", False: "off"}.get(a.get("well_pc", "off"), str(a.get("well_pc", "off")).lower()),
                "--well-anchor", str(a.get("well_anchor", "estimate")).lower(),
                "--s-layer", {True: "on", False: "off"}.get(a.get("s_layer", "off"), str(a.get("s_layer", "off")).lower()),
                "--p-layer", {True: "on", False: "off"}.get(a.get("p_layer", "off"), str(a.get("p_layer", "off")).lower()),
                "--dt-first", str(float(a.get("dt_first", 0.0))),
                "--early-weight", str(float(a.get("early_weight", 0.0))),
                "--w-well-p", str(a.get("w_well_p", 0.0)),
                "--near-well", str(int(a.get("near_well", -1))),
                "--pressure-norm", str(a.get("pressure_norm", "anomaly")),
                "--split-prob", str(a.get("split_prob", 0.25)),
                "--select", str(a.get("select", "combined")),
                "--w-semi", str(a.get("w_semi", 0.2)),
                # activation (gradient) checkpointing across the unrolled steps: on / off / auto (K > 10)
                # (YAML reads on / off as booleans)
                "--grad-ckpt", {True: "on", False: "off"}.get(a.get("grad_ckpt", "auto"), str(a.get("grad_ckpt", "auto")).lower())]
        args += ["--well-est-input", {True: "on", False: "off"}.get(a.get("well_est_input", False),
                                                                  str(a.get("well_est_input", "off")))]
        args += ["--fno1d-modes", str(int(a.get("fno1d_modes", 24)))]
        args += ["--rate-proxy", {True: "on", False: "off"}.get(a.get("rate_proxy", False), str(a.get("rate_proxy", "off")))]
        keep = [str(k_) for k_ in (a.get("keep_well_models") or [])]
        if keep:  # the user, 2026-12-05: train only the kept well models (and the bases of their GP versions)
            rpk = sorted({k_.replace("gp_", "") for k_ in keep if not k_.startswith("states_")})
            args += ["--rate-proxies", ",".join(rpk) or "none"]
        args += ["--ccr-deg", str(int(a.get("ccr_deg", 3))),
                 "--ccr-soft", {True: "on", False: "off"}.get(a.get("ccr_soft", True), str(a.get("ccr_soft", "on")))]
        args += ["--ccr-roll", str(float(a.get("ccr_roll", 1.0)))]  # CCR also on the surrogate states
        if a.get("modes"):  # Fourier modes (z, x, y) of the pressure (or single) network
            args += ["--modes", *[str(int(v)) for v in a["modes"]]]
        if str(a.get("split", "No")).lower() in ("yes", "true", "1"):
            args += ["--split"]  # separate pressure and saturation networks (Norne's sequential layout)
            # the saturation network: fno or ufno (U-FNO), with its own Fourier modes
            args += ["--sat-net", str(a.get("sat_net", "fno")).lower(), "--ufno-layers", str(int(a.get("ufno_layers", 2)))]
            if a.get("modes_s"):
                args += ["--modes-s", *[str(int(v)) for v in a["modes_s"]]]
        es = a.get("early_stopping") or {}
        if es:  # stop once the best model has improved < min_delta over the last patience epochs
            args += ["--patience", str(int(es.get("patience", 50))), "--min-delta", str(float(es.get("min_delta", 0.01)))]
        test = [o for o in self.state.get("test_outputs", []) if o]
        if test:  # every prior run trains; all of the held-out test runs validate
            args += ["--val-runs", *test]
        # physics loss always on (smaller effective hypothesis class -> lower Rademacher
        # complexity): black-oil residual on the labelled states and on unlabelled virtual inputs
        w_phys = float(a.get("w_phys", 1.0))
        if w_phys > 0:
            from resopt.study_active import _runs, make_virtual
            nv = int(a.get("virtual", 100))
            vfile = path.parent / "virtual.npz"
            if not vfile.exists():
                make_virtual(self, _runs(runs[:1])[0], nv, vfile)
            args += ["--w-phys", str(w_phys), "--virtual", str(vfile)]
            self.log(f"surrogate: physics loss w={w_phys} on labelled states and {nv} virtual inputs")
        if yes(a.get("mlflow", "Yes")):  # every epoch to MLflow (offline), as Norne
            args += ["--mlflow"]
        if unfinished:
            self.log(f"surrogate: resuming the unfinished training from {ck}")
            args += ["--resume"]
        args += ["--perm-input", str(a.get("perm_input", "log10")).lower()]
        if float(a.get("time_budget_h", 0) or 0) > 0:
            args += ["--time-budget-h", str(float(a["time_budget_h"]))]
        if self.t_end_train < self.t_fore:  # runs simulated further are cut at the window's end
            args += ["--t-end", f"{self.t_end_train:g}"]
        gpus = [str(g_) for g_ in (a.get("train_gpus") or [])]
        if len(gpus) > 1:
            self._train_multi_gpu(args, gpus)
        else:
            train.main(args)
        if keep:
            self._kept_well_models(path, keep)

    def _train_multi_gpu(self, args, gpus):
        """The surrogate training on several GPUs, as Norne: torchrun, one process per GPU
        (PhysicsNeMo's DistributedManager; gloo, NCCL being unavailable on Windows).  The first GPU
        named is rank 0 (validation, logs, the checkpoint)."""
        import subprocess
        import sys
        import torch
        names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]  # PCI bus order
        idx = []
        for g_ in gpus:
            i = next((i for i, n_ in enumerate(names) if g_.lower() in n_.lower()), None)
            if i is None:
                raise ValueError(f"ar_surrogate.train_gpus: no GPU named {g_} ({names})")
            idx.append(str(i))
        if "--device" in args:  # each rank takes its own GPU (DistributedManager: cuda:LOCAL_RANK)
            k_ = args.index("--device")
            args = args[:k_] + args[k_ + 2:]
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(idx),
                   USE_LIBUV="0", PYTHONPATH=os.pathsep.join(filter(None, [str(paths.ROOT), os.environ.get("PYTHONPATH", "")])))
        if os.name == "nt":  # torchrun's rendezvous needs libuv / hangs on Windows: resopt's launcher + a file store
            cmd = [sys.executable, "-m", "resopt.generic_ar.launch", "--nproc", str(len(idx)), "--", *args]
        else:
            cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={len(idx)}",
                   "-m", "resopt.generic_ar.train", *args]
        self.log(f"surrogate: training on {len(idx)} GPUs ({', '.join(names[int(i)] for i in idx)}; rank 0 the "
                 f"first), one process per GPU + gloo")
        subprocess.run(cmd, env=env, check=True, cwd=str(paths.ROOT))

    def _kept_well_models(self, path, keep):
        """After the training: the kept state well models again on plain features (no Peaceman), the
        kept GP well models and GP proxies, then everything else out of the checkpoint."""
        import os
        import sys
        import torch
        from resopt.generic_ar import gp_heads, gp_proxies, train_heads_plain
        cfg = str(self.c.get("_config_path", "config/small3p_mps.yaml"))
        kinds = sorted({k_.split("_")[-1] for k_ in keep if k_.startswith("states_")} | {"fno1d"})  # fno1d: TORCH
        gpk = sorted({k_.split("_")[-1] for k_ in keep if k_.startswith("states_gp_")})
        gpp = sorted({k_[3:] for k_ in keep if k_.startswith("gp_")})
        for mod, extra in ((train_heads_plain, ["--kinds", ",".join(kinds)]),
                           (gp_heads, ["--kinds", ",".join(gpk)] if gpk else None),
                           (gp_proxies, ["--names", ",".join(gpp)] if gpp else None)):
            if extra is None:
                continue
            argv0 = sys.argv
            sys.argv = [mod.__name__, "--config", cfg, *extra]
            try:
                self.log(f"surrogate: {mod.__name__} {' '.join(extra)}")
                mod.main()
            finally:
                sys.argv = argv0
        ck = torch.load(path, map_location="cpu", weights_only=False)
        # "head_arch" (the default head's architecture) starts with "head_" too: keep it
        for k_ in [k_ for k_ in ck if k_.startswith(("head_", "head_arch_")) and k_ != "head_arch"]:
            w_ = k_.replace("head_arch_", "").replace("head_", "")
            if w_.startswith("gpbase_"):
                w_ = w_[len("gpbase_"):]
                if w_ not in gpk:
                    ck.pop(k_)
            elif w_ not in kinds:
                ck.pop(k_)
        rp_ = ck.get("rate_proxy") or {}
        rpk = {k_.replace("gp_", "") for k_ in keep if not k_.startswith("states_")}
        for n_ in list((rp_.get("state") or {})):
            if n_ not in rpk:
                rp_["state"].pop(n_)
        ck["well_models_kept"] = {"history_matching": keep, "torch": "states_fno1d"}
        torch.save(ck, str(path) + ".tmp")
        os.replace(str(path) + ".tmp", path)
        self.log(f"surrogate: kept well models {keep} (+ states_fno1d for TORCH); the rest removed")

    def best_well_model(self):
        """The best of the nine well models on the held-out runs (resopt.generic_ar.rate_proxy:
        states_fno1d / states_lstm / states_ccr, or a rock proxy lstm / fno1d / ccr / lstm_ar /
        fno1d_ar / ccr_ar), or None before that comparison has run.  history_matching.well_model
        (default best) can name one instead."""
        want = str(self.c["history_matching"].get("well_model", "best")).lower()
        if want != "best":
            return want
        f = self.out / "rate_proxy" / "metrics.json"
        return json.loads(f.read_text()).get("best_well_model") if f.exists() else None

    def rand_wells(self) -> bool:
        """The prior runs are a random-well training design (priors.simulate_to: history_random)."""
        return str(self.c["priors"].get("simulate_to", "")).lower() == "history_random"

    def template_run(self) -> Path:
        """The run whose wells and controls the surrogate replays for the history match: the first prior
        run when the prior shares the field's wells, else the truth run (the field's wells and history
        controls; every member's rock replaces the truth's in the adapter)."""
        if self.rand_wells():
            return Path(self.state["truth"])
        return Path(self.state["prior_outputs"][next(i for i, o in enumerate(self.state["prior_outputs"]) if o)])

    def surrogate(self):
        from resopt.generic_ar.forward_adapter import ARSurrogate, ProxySurrogate
        from resopt.hm.param import _device
        tmpl = self.template_run()
        best = self.best_well_model()
        if best and not best.startswith("states"):  # a rock proxy: no states
            sur = ProxySurrogate(self.surrogate_path(), self.out / "rate_proxy", best, tmpl, tmpl.parent / "FIELD.DATA",
                                 device=str(_device()), t_end=self.t_hist)
            self.log(f"  forward model: rock proxy {best} from {sur.proxy_src} (best of the nine well models)")
            return sur
        if not (best and best.startswith("states_")):
            # the user, 2026-12-05: never the default Peaceman head, one of the nine trained well models
            raise ValueError(f"history_matching.well_model {best!r}: name one of the nine trained well models "
                             "(states_fno1d, states_lstm, states_ccr, or a rock proxy lstm / fno1d / ccr / "
                             "lstm_ar / fno1d_ar / ccr_ar); the default Peaceman head is not used")
        sur = ARSurrogate(self.surrogate_path(), tmpl, tmpl.parent / "FIELD.DATA", device=str(_device()),
                          t_end=self.t_hist)
        if best and best.startswith("states_"):  # the flow maps with that well model as the head
            import torch
            from resopt.generic_ar.model import build_head
            ck = torch.load(self.surrogate_path(), map_location="cpu", weights_only=False)
            w = best.split("_", 1)[1]
            if w.startswith("gp_"):  # a probabilistic well model (resopt.generic_ar.gp_heads)
                from resopt.generic_ar.gp_heads import load_gp_head
                if w not in (ck.get("gp_heads") or {}):
                    raise ValueError(f"the surrogate checkpoint has no {w} well model (python -m resopt.generic_ar.gp_heads)")
                sur.head = load_gp_head(ck, w, sur.dev)
                sur.rate_only = False
                self.log(f"  forward model: surrogate states + {w} well model (Gaussian process, no Peaceman)")
                return sur
            if ck.get(f"head_{w}") is None:
                raise ValueError(f"the surrogate checkpoint has no {w} well model")
            else:
                h_ = build_head(dict(ck, head=ck[f"head_{w}"], head_arch=ck[f"head_arch_{w}"]), sur.dev).eval()
                h_.pm = None  # the user, 2026-12-05: no analytical Peaceman in any inference
                sur.head = h_
                sur.rate_only = getattr(h_, "n_out", 3) < 4
            self.log(f"  forward model: surrogate states + {w} well model (best of the nine well models)")
        return sur

    # ------------------------------------------------------------------ history matching
    # fitted parameterisations on disk: the fitted state (networks, normalisation, codebooks), not the
    # object (it holds the torch module and the study's porosity function)
    _PARAM_SKIP = ("torch", "kw", "_pc", "_last_poro")

    def _param_cache(self, param, joint, lib, libp, pc, lo, hi):
        """The file a fit of ``param`` on this library with these settings is kept in (None: not kept)."""
        import hashlib
        if param in ("none", "logit", "direct"):
            return None
        hsh = hashlib.blake2b(digest_size=12)
        hsh.update(json.dumps([param, bool(joint), sorted((str(k), str(v)) for k, v in pc.items()),
                               round(float(lo), 9), round(float(hi), 9)]).encode())
        hsh.update(np.ascontiguousarray(lib, np.float64).tobytes())
        if libp is not None:
            hsh.update(np.ascontiguousarray(libp, np.float64).tobytes())
        return self.out / "MODELS" / f"{param}{'_poro' if joint else ''}_{len(lib)}_{hsh.hexdigest()}.pt"

    def _param_save(self, P, path):
        import torch
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        if any(isinstance(v, torch.nn.Module) for v in P.__dict__.values()) and not hasattr(P, "_build"):
            return  # networks with no way to rebuild them: fitted again next time
        # networks as their weights (their classes are local to resopt.hm.param._nets)
        st = {k: (("__nn__", v.state_dict()) if isinstance(v, torch.nn.Module) else v)
              for k, v in P.__dict__.items() if k not in self._PARAM_SKIP}
        torch.save(st, tmp)
        os.replace(tmp, path)
        self.log(f"  {P.name}: fit kept in {path}")

    def _param_load(self, P, path):
        import torch
        from collections import OrderedDict
        try:
            st = torch.load(path, map_location=P.dev, weights_only=False)
        except Exception as e:  # noqa: BLE001
            self.log(f"  {P.name}: {path.name} unreadable ({e}); fitting again")
            return False
        nets = {k: v[1] for k, v in st.items() if isinstance(v, tuple) and len(v) == 2 and v[0] == "__nn__"}
        P.__dict__.update({k: v for k, v in st.items() if k not in nets})
        if nets:
            P._build()
            for k, sd in nets.items():
                getattr(P, k).load_state_dict(sd)
        if getattr(P, "joint", False):
            P._pc = OrderedDict()
        return True

    def stage_hm(self, method=None, forward=None, param=None, tag=None):
        from resopt.hm.ensemble import history_match
        from resopt.hm.param import make
        h = self.c["history_matching"]
        method = method or h.get("method", "auto")
        forward = (forward or h.get("forward", "nvrs")).lower()
        if str(method).lower() == "auto":  # by forward model: NVRS -> ADJOINT alone, surrogate -> HYBRID
            method = "ADJOINT" if forward == "nvrs" else "HYBRID"
        param = param or h.get("parameterisation", "vcae")
        if str(method).upper() == "ADJOINT":  # deterministic, on ln k in every cell: no latent space
            param = "none"
        tag = tag or f"hm_{forward}_{method}_{param}"
        lay = self.layout()
        d = np.array(self.state["d_obs"])
        sur = None
        if forward == "surrogate":
            self.stage_surrogate(yes(h.get("retrain_surrogate", "No")))
            sur = self.surrogate()
            if sur.rate_only:  # an older rate-only head predicts no injector BHP: match the rate data
                keep = np.concatenate([np.full(len(lay.times), q in obs.PRODUCER_QUANTITIES) for q, _ in lay.rows])
                lay, d = obs.rate_rows(lay), d[keep]
        # the quantities matched (history_matching.data); the user, 2026-12-06: no WGOR, which NVRS
        # computes as WGPR / WOPR and which spikes wherever a producer's oil rate falls toward zero
        want = [str(q).upper() for q in (h.get("data") or [])]
        if want and any(q not in want for q, _ in lay.rows):
            keep = np.concatenate([np.full(len(lay.times), q in want) for q, _ in lay.rows])
            dropped = sorted({q for q, _ in lay.rows if q not in want})
            lay, d = obs.Layout(lay.times, [r for r in lay.rows if r[0] in want], lay.producers, lay.injectors), d[keep]
            self.log(f"  data matched: {', '.join(dict.fromkeys(q for q, _ in lay.rows))} (not matched: {', '.join(dropped)})")
        Cd = obs.noise_variance(d, lay, {k: tuple(v) for k, v in (h.get("noise") or {}).items()}, h.get("data_scaling"))
        nt = len(lay.times)
        tt = np.tile(lay.times, len(lay.rows))
        A = tt <= self.t_assim  # assimilated
        F = (tt > self.t_assim) & (tt <= self.t_hist)  # the history held back: forecast check
        M0 = np.load(self.out / "prior.npz")["logk"].astype(float)
        nh = int(h.get("hm_members", 0) or 0)
        # prior runs with their own random wells (simulate_to: history_random) are training runs, not
        # predictions of the truth's wells: the members' prior predictions then come from the surrogate
        rand_wells = str(self.c["priors"].get("simulate_to", "")).lower() == "history_random"
        if rand_wells:
            nh = max(nh, len(M0))
            if sur is None:
                raise ValueError("simulate_to: history_random: the prior runs have their own wells; HM needs "
                                 "forward: surrogate (or NVRS runs of the members on the field's wells)")
        if nh > len(M0) or (rand_wells and nh):
            # a larger ensemble than the NVRS prior runs (the surrogate makes it cheap): drawn from the
            # same prior file (the first members are the NVRS prior's own), its prior predictions from
            # the surrogate
            if sur is None:
                raise ValueError("hm_members larger than the NVRS prior needs forward: surrogate")
            Mh, Ph = self.prior_rock(nh, int(self.c["priors"].get("seed", 1)))
            if len(Mh) < nh:
                raise ValueError(f"hm_members {nh}: the prior file holds {len(Mh)}")
            M0 = Mh
            D0 = sur.hm_batch(ps.to_k(Mh), Ph, lay)
            nfail = 0
            self.log(f"  {nh} members from {self.c['priors'].get('file')}; prior predictions from the surrogate")
        else:
            D0, nfail = self._data(self.state["prior_outputs"], lay)
        self.log(f"hm [{tag}]: {method} on {forward}, parameterisation {param}; {len(M0)} members; "
                 f"{A.sum()} data assimilated (t <= {self.t_assim:g}), {F.sum()} held back")
        # parameterisation, fitted on a library drawn from the same prior
        pc = dict(self.c.get("parameterisation", {}))
        lib_n = int(pc.pop("library_size", 500))
        with_ens = yes(pc.pop("fit_with_ensemble", "No"))
        # joint_poro (VCAE / autoencoder): perm and porosity encoded together, two channels per layer;
        # the methods update the joint code and every decoded member carries its own porosity
        joint = (yes(pc.pop("joint_poro", "No")) and param in ("vcae", "autoencoder")) or param == "direct"
        # bounds of the updated ln k: Norne clips every update to the surrogate's training range
        # (minK, maxK of the training rocks; clip_ensemble_params).  The simulator's perm_min/perm_max
        # (0.1 - 20,000 mD) let a cell-by-cell update leave that range, where the surrogate
        # extrapolates and NVRS fails to converge (2026-12-06: 19-87% of the direct posteriors' cells
        # sat on those bounds; three best members did not run in NVRS)
        klo, khi = self.lo, self.hi
        if sur is not None and str(h.get("bounds", "training")).lower() == "training" and self.c["priors"].get("file"):
            kt = ps.to_m(np.load(Path(self.c["priors"]["file"]))["perm"])
            klo, khi = float(kt.min()), float(kt.max())
            self.log(f"  bounds of the updated ln k: the surrogate's training range [{klo:.3f}, {khi:.3f}] "
                     f"({float(ps.to_k(klo)):.3g} - {float(ps.to_k(khi)):.4g} mD, Norne's minK, maxK)")
        P = make(param, self.dims, klo, khi, poro_fn=self.poro_of, **pc)
        # the prior members' own porosity (the prior file, same seed as M0)
        Mr_, P0r = self.prior_rock(len(M0), int(self.c["priors"].get("seed", 1)))
        P0r = P0r if (len(Mr_) == len(M0) and np.allclose(Mr_, M0)) else np.array([self.poro_of(m) for m in M0])
        pfit = self.__dict__.setdefault("_pfit", {})  # one fit per parameterisation per study process
        pkey = param + ("+poro" if joint else "")
        self._joint_P = None
        if param not in ("none", "logit") and pkey in pfit:
            P = pfit[pkey]
            self.log(f"  {pkey}: latent dimension {P.dim} (fitted earlier in this process)")
        elif param not in ("none", "logit"):
            lib, libp = self.prior_rock(lib_n, int(self.c["priors"].get("seed", 1)) + 1000)
            if with_ens:  # the prior ensemble is prior draws too (no data): train on library + ensemble
                lib, libp = np.vstack([lib, M0]), np.vstack([libp, P0r])
            t0 = time.time()
            # a fit is kept on disk and reused by any later process with the same library, settings and
            # bounds (the user, 2026-12-06: no refitting the VCAE on a restart)
            ck = self._param_cache(param, joint, lib, libp, pc, klo, khi)
            if ck is not None and ck.exists() and self._param_load(P, ck):
                pfit[pkey] = P
                self.log(f"  {pkey}: latent dimension {P.dim}, loaded from {ck.name} (fitted earlier on the same "
                         f"{len(lib)} fields and settings) in {time.time() - t0:.1f}s")
            else:
                P.fit(lib, poro=libp) if joint else P.fit(lib)
                pfit[pkey] = P
                self.log(f"  {pkey}: latent dimension {P.dim}, fitted on {len(lib)} fields"
                         + (" (ln k and porosity, two channels per layer)" if joint else "") + f" in {time.time() - t0:.1f}s")
                if ck is not None:
                    self._param_save(P, ck)
            # can it represent the ensemble and the truth? (reconstruction RMSE of ln k, porosity)
            def rec(X, Pr=None):
                Xr = P.decode(P.encode(X, poro=Pr) if joint else P.encode(X))
                r_ = f"{float(np.sqrt(np.mean((Xr - X) ** 2))):.3f}"
                if joint and Pr is not None:
                    pr_ = np.array([P.poro_for(m) for m in Xr])
                    r_ += f" (porosity {float(np.sqrt(np.mean((pr_ - Pr) ** 2))):.4f})"
                return r_
            tp_ = self.case.field.parent / "truth_perm.npy"
            msg = f"  {pkey}: reconstruction RMSE of ln k: prior members {rec(M0[:50], P0r[:50] if joint else None)}"
            if tp_.exists():
                msg += f", truth {rec(ps.to_m(np.load(tp_)).reshape(1, -1), None)}"
            self.log(msg + f" (prior spread {float(M0.std(0).mean()):.3f})")
        if joint:
            self._joint_P = P
            Z0 = P.encode(M0, poro=P0r)
        else:
            Z0 = P.encode(M0)
        it = {"i": 0}
        cache = {}

        def fwd_full(Z):
            Mz = P.decode(Z)
            it["i"] += 1
            if sur is not None:
                G = sur.hm_batch(ps.to_k(Mz), [self.poro_of(m) for m in Mz], lay)
            else:
                outs = self.run(f"{tag}/iter{it['i']:02d}", [(ps.to_k(m), self.poro_of(m)) for m in Mz],
                                self.hist_schedule(), tend=self.t_hist)
                G, _ = self._data(outs, lay)
            cache["Z"], cache["G"] = Z, G
            return G

        t0 = time.time()
        meth = method.upper()
        if meth in ("AREKI", "EKI", "ESMDA", "ENKF", "ENRML", "IES", "IES2"):
            # localisation and inflation against ensemble collapse (N members << n_d data)
            from resopt.hm.ensemble import adaptive_taper, distance_taper
            loc = str(h.get("localisation", "auto")).lower()
            if loc == "auto":  # Norne: localise grid-space updates; a latent space has no geometry
                loc = "norne" if param == "none" else "none"
            taper = None
            if loc == "adaptive":
                taper = adaptive_taper(float(h.get("loc_kappa", 2.0)))
            elif loc == "distance":
                if param != "none":
                    raise ValueError("distance localisation needs grid-space parameters (parameterisation: none); "
                                     "use localisation: adaptive in a latent space")
                nx, ny, nz = self.dims
                kk, jj, ii = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
                cell_xy = np.stack([ii.ravel() + 1, jj.ravel() + 1], 1).astype(float)  # natural order, 1-based I, J
                wxy = {w: (i, j) for w, i, j, _k in self.syn.WELLS}
                data_xy = np.array([wxy[w] for _q, w in lay.rows for _t in lay.times], float)[A]
                taper = distance_taper(cell_xy, data_xy, float(h.get("loc_length", 15.0)))
            # Norne's update (Get_Kalman_Gain_EKI / _ESMDA) and Norne's localisation: the update
            # times a Gaspari-Cohn weight on the distance to the nearest well, grid space only
            kalman = str(h.get("kalman", "norne")).lower()
            loc_w = None
            if kalman == "norne" and loc == "norne":
                if param != "none":
                    raise ValueError("Norne's localisation is for grid-space parameters (parameterisation: none)")
                from resopt.hm.ensemble import norne_localisation
                loc_w = norne_localisation(self.dims, [(i, j) for _w, i, j, _k in self.syn.WELLS],
                                           float(h.get("loc_length", 10.0)))
                taper = None
            infl = h.get("inflation", ["rtps", 0.7])
            infl = (str(infl[0]).lower(), float(infl[1])) if infl else ("none", 0.0)
            self.log(f"  localisation {loc}" + (f" (kappa {h.get('loc_kappa', 2.0)})" if loc == "adaptive" else
                                                 f" (Gaspari-Cohn, length {h.get('loc_length', 15.0)} cells)" if loc == "distance" else "")
                     + f"; inflation {infl[0]} {infl[1]:g}" + (" (IES: none -- anchored to the prior anomalies)" if meth == "IES" else
                                                               " (iES2: none -- Luo's iES, LM lambda search)" if meth == "IES2" else ""))
            def ens_run(Am, taper_, infl_, kalman_, loc_w_, post_=None):
                sc_, pert_ = np.ones(int(Am.sum())), None
                dA, CdA = d[Am], Cd[Am]
                if str(h.get("noise_model", "config")).lower() == "norne":
                    # Norne's data setup for every ensemble method (resopt.hm.ensemble.norne_data_setup):
                    # the data > 1e-4 only (EnKF: all, its windows need the whole layout), each row
                    # scaled into [1, 10) (compute_rowwise_scaling) -- observed data and predictions --
                    # C_d = noise_level x the scaled datum, Norne's seeded perturbations
                    from resopt.hm.ensemble import norne_data_setup
                    keep_, sc_, CdA, pert_ = norne_data_setup(d[Am], len(Z0), float(h.get("noise_level", 0.05)),
                                                              int(h.get("norne_seed", 12345)), mask=meth != "ENKF")
                    Am = Am.copy()
                    Am[np.flatnonzero(Am)[~keep_]] = False
                    dA = d[Am] * sc_
                    self.log(f"  Norne data setup: {int(Am.sum())} data kept, rows scaled into [1, 10), C_d = "
                             f"{float(h.get('noise_level', 0.05)):g} x the scaled datum, perturbations seed {int(h.get('norne_seed', 12345))}")
                sdA = np.sqrt(Cd[Am])

                def cb(i, msg, Mi=None, Gi=None):
                    # the loss per iteration per member (NRMSE on the assimilated data, in the
                    # study's own noise units): member 0, the best member, the median and the worst
                    self.log("  " + msg)
                    if Gi is not None and np.ndim(Gi) == 2 and Gi.shape[1] == int(Am.sum()):
                        e = np.sqrt(np.mean(((np.asarray(Gi) / sc_ - d[Am]) / sdA) ** 2, 1))
                        self.log(f"    loss per member (NRMSE): member 0 {e[0]:.2f}, best {e.min():.2f} (member "
                                 f"{int(e.argmin())}), median {np.median(e):.2f}, worst {e.max():.2f}")
                r_ = history_match(Z0, lambda Z: fwd_full(Z)[:, Am] * sc_, dA, CdA, method=method, pert_unit=pert_,
                                     n_assim=int(h.get("n_assim", 4)), max_iter=int(h.get("areki_max_iter", 20) if meth == "AREKI" else h.get("max_iter", 8)),
                                     n_times=int(Am.sum() // len(lay.rows)), step=float(h.get("ies_step", 0.6)),
                                     callback=cb, taper=taper_, inflation=infl_,
                                     kalman=kalman_, loc_weights=loc_w_, ies2=dict(h.get("ies2") or {}), post=post_)
                # Norne's keep-or-discard (history_matching.py, "save best"): every evaluated
                # ensemble is scored by the RMSE of its mean prediction against the (scaled) data,
                # sqrt(sum((mean g - d)^2)) / Nop; an ensemble is saved only when it improves on the
                # best so far, otherwise discarded, and the saved one is the calibrated ensemble
                r_.keep_idx = len(r_.ensembles) - 1
                if len(r_.predictions) == len(r_.ensembles):
                    best_ = np.inf
                    for k_, Gk in enumerate(r_.predictions):
                        Gk = np.asarray(Gk)[:len(Z0)]
                        tin = float(np.sqrt(np.sum((Gk.mean(0) - dA) ** 2)) / dA.size)
                        if tin < best_:
                            best_, r_.keep_idx = tin, k_
                            self.log(f"    ensemble {k_}: mean-prediction RMSE {tin:.5g} -> saved (improved)")
                        else:
                            self.log(f"    ensemble {k_}: mean-prediction RMSE {tin:.5g} -> NOT saved (no improvement; best {best_:.5g})")
                    self.log(f"  calibrated ensemble (Norne's rule): ensemble {r_.keep_idx} of 0..{len(r_.ensembles) - 1}")
                else:
                    self.log(f"  {method}: {len(r_.predictions)} predictions for {len(r_.ensembles)} ensembles; the last ensemble kept")
                # every iterate's ensemble mean and best member, with its misfit: the report's movie of
                # the cost coming down beside the permeability and porosity (the user, 2026-12-06)
                try:
                    it_mean, it_best, it_cost = [], [], []
                    for k_, Ek in enumerate(r_.ensembles):
                        Ek = np.asarray(Ek)[:len(Z0)]
                        it_mean.append(Ek.mean(0))
                        if k_ < len(r_.predictions):
                            Gk = np.asarray(r_.predictions[k_])[:len(Z0)] / sc_
                            e = np.sqrt(np.mean(((Gk - d[Am]) / sdA) ** 2, 1))
                            it_best.append(Ek[int(np.argmin(e))])
                            it_cost.append([float(e.mean()), float(e.min())])
                        else:
                            it_best.append(Ek.mean(0))
                            it_cost.append([float("nan"), float("nan")])
                    (self.out / tag).mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(self.out / tag / "iterations.npz", mean=np.array(it_mean, np.float32),
                                        best=np.array(it_best, np.float32), cost=np.array(it_cost, np.float32))
                except Exception as e_:  # noqa: BLE001 -- the movie is a by-product
                    self.log(f"  iterations not saved: {e_}")
                return r_
            tu = dict(h.get("tune") or {})
            uses_loc, uses_infl = meth in ("AREKI", "EKI", "ESMDA", "ENKF"), meth in ("AREKI", "EKI", "ESMDA", "ENKF", "ENRML")
            clean = str(h.get("clean", "none")).lower()
            if param == "none" and clean != "none":
                # no parameterisation: ln k updated cell by cell; after every update the change is
                # localised (Norne's Gaspari-Cohn weights to the wells, for every method) and the
                # field cleaned of the update's noise (resopt.hm.ensemble_levelset.facies_clean)
                mk_post = self._grid_post(h, M0, clean)
                if yes(tu.get("enabled", "No")):
                    infs = [float(v) for v in tu.get("rtps", [0.0, 0.3, 0.6, 0.9])] if uses_infl else [0.0]
                    grid = [((lc, sc), ("rtps", f_) if f_ > 0 else ("none", 0.0))
                            for lc in [float(v) for v in tu.get("loc_lengths", [5, 10, 20, 0])]
                            for sc in [float(v) for v in tu.get("frac_scales", [1.0])] for f_ in infs]

                    def tune_run(Am, ls_, inf_):
                        r_ = ens_run(Am, None, inf_, kalman, None, mk_post(*ls_))
                        return fwd_full(r_.ensembles[-1])
                    (ls, infl), _tab = self._tune(f"{method}-none-{clean}", tune_run, h, d, Cd, A, lay, grid, tag,
                                                  "(Gaspari-Cohn length (cells), sand-fraction scale)", N=len(Z0))
                else:
                    ls = (float(h.get("loc_length", 10.0)), 1.0)
                res = ens_run(A, None, infl, kalman, None, mk_post(*ls))
            elif yes(tu.get("enabled", "No")) and param != "none" and (uses_loc or uses_infl):
                # a latent space has no geometry: adaptive correlation-based localisation (Luo &
                # Bhakta 2020) with its threshold kappa tuned, and the RTPS factor, by
                # cross-validation inside the assimilated window (Study._tune); a taper needs the
                # ensemble-space update with the full gain (Norne's gain takes per-cell weights only)
                kaps = [float(v) for v in tu.get("kappas", [1, 2, 4, 0])] if uses_loc else [0.0]
                infs = [float(v) for v in tu.get("rtps", [0.0, 0.3, 0.6, 0.9])] if uses_infl else [0.0]
                grid = [(k_, ("rtps", f_) if f_ > 0 else ("none", 0.0)) for k_ in kaps for f_ in infs]

                def tune_run(Am, k_, inf_):
                    r_ = ens_run(Am, adaptive_taper(k_) if k_ else None, inf_, "standard" if k_ else kalman, None)
                    return fwd_full(r_.ensembles[-1])
                (kap, infl), _tab = self._tune(f"{method}-{param}", tune_run, h, d, Cd, A, lay, grid, tag,
                                               "adaptive localisation kappa", N=len(Z0))
                res = ens_run(A, adaptive_taper(kap) if kap else None, infl, "standard" if kap else kalman, None)
            elif param == "direct" and str(h.get("denoise", "none")).lower() != "none":
                # direct assimilation: every proposed ensemble's ln k and porosity filtered per
                # layer after each update (resopt.hm.denoise), the next update repairs the match
                from resopt.hm.denoise import METHODS as _DN, denoise_fields
                dn, dsz = str(h.get("denoise")).lower(), int(h.get("denoise_size", 3))
                if dn not in _DN:
                    raise ValueError(f"history_matching.denoise: {dn} (one of none, {', '.join(_DN)})")
                self.log(f"  in-loop denoising after every update: {dn}" + (f" {dsz} x {dsz}" if dn == "median" else ""))
                res = ens_run(A, taper, infl, kalman, loc_w,
                              lambda Mn, Mo: denoise_fields(Mn, self.dims, dn, dsz, n_fields=2))
            else:
                res = ens_run(A, taper, infl, kalman, loc_w)
            Zp, hist = res.ensembles[getattr(res, "keep_idx", -1)], res.misfit_mean
            # (IES2 adds the ensemble mean as an extra row: a different shape is a new forward too)
            if cache.get("Z") is None or np.shape(cache["Z"]) != np.shape(Zp) or not np.allclose(cache["Z"], Zp):
                fwd_full(Zp)
            Gp = cache["G"]
        elif meth in ("DGN", "RML") and sur is None:
            from resopt.hm.surrogate_hm import dgn
            mu, sd = Z0.mean(0), Z0.std(0) + 1e-9
            rng = np.random.default_rng(0)
            Dst = d[A] + rng.standard_normal((len(Z0), A.sum())) * np.sqrt(Cd[A])
            Xs, Gs, hist, nf = dgn(lambda X: fwd_full(mu + X * sd)[:, A], (Z0 - mu) / sd, (Z0 - mu) / sd, Dst, Cd[A],
                                   iters=int(h.get("max_iter", 8)))
            Zp = mu + Xs * sd
            fwd_full(Zp)
            Gp = cache["G"]
        elif meth == "ADJOINT" and sur is None:
            # deterministic, on the grid, the gradient from NVRS-CUDA's own discrete adjoint
            # (per-cell ln k, producer well data; resopt.hm.nvrs_adjoint.CellAdjoint)
            Zp, hist = self._adjoint_nvrs(M0, d, Cd, A, lay, h, tag)
            P = make("none", self.dims, self.lo, self.hi)
            fwd_full(Zp)
            Gp = cache["G"]
        elif meth == "TORCH" and sur is None:
            # NVRS-CUDA as a PyTorch operation (resopt.hm.nvrs_torch): torch.optim.LBFGS with the
            # strong Wolfe line search, the gradient from NVRS's adjoint; ln k in every cell (none)
            # or the signed distance of a level set (level_set); porosity an independent field
            Zp, hist, Pp = self._torch_nvrs(M0, d, Cd, A, lay, h, tag, param, P)
            P = make("none", self.dims, self.lo, self.hi)
            outs = self.run(f"{tag}/iter01", [(ps.to_k(m), p) for m, p in zip(Zp, Pp)], self.hist_schedule(),
                            tend=self.t_hist)  # scored with the matched porosity, to the end of history
            Gp, _ = self._data(outs, lay)
            cache["Z"], cache["G"] = Zp, Gp
        elif meth == "TORCH":
            # TORCH stepped with the surrogate (autograd through its rollout), not NVRS
            Zp, hist, Pp, Gp = self._torch_surrogate(M0, h, tag, lay)
            poro_match = Pp
            P = make("none", self.dims, self.lo, self.hi)
            cache["Z"], cache["G"] = Zp, Gp
        elif meth.split("-")[0] in ("ELS", "SELE"):
            # ensemble level set (ELS) / sparse ensemble level set (SELE), C. Etienam's methods:
            # "ELS-<assimilation>" / "SELE-<assimilation>" (ESMDA, EKI, aREKI, EnRML, IES, IES2) on
            # [a, phi_k, b, phi_poro], the update times [loc, narrow band, loc, narrow band]; SELE's
            # codes from the parameterisation ``param`` (ksvd = K-SVD + OMP; pca, dct, kmeans, ae, vcae)
            # forward: NVRS-CUDA, or the surrogate (then NVRS checks the matched ensemble)
            Zp, hist, Pp, Gp = self._els_nvrs(M0, d, Cd, A, lay, h, tag, meth, param, P, sur=sur)
            poro_match = Pp
            P = make("none", self.dims, self.lo, self.hi)
            cache["Z"], cache["G"] = Zp, Gp
        elif meth in ("RML", "ADJOINT", "DGN", "LBFGS"):
            if sur is None:
                raise ValueError(f"{meth} on NVRS-CUDA: only ADJOINT has NVRS's own gradient; RML runs on the surrogate")
            if meth == "ADJOINT":
                # deterministic: one estimate of ln k in every cell (no latent space), TV-regularised,
                # the gradient from the surrogate's adjoint (resopt.hm.gradient)
                Zp, hist = self._adjoint_deterministic(sur, M0, d, Cd, A, lay, h, x0=self._start_field(h))
                P = make("none", self.dims, self.lo, self.hi)
            elif meth == "RML" and getattr(P, "neural", False) and (hasattr(P, "dec") or hasattr(P, "G")):
                # in the generative model's latent space: every iterate is a field the generator
                # makes (channels stay channels), the gradient through the decoder and the surrogate
                Zp, hist = self._latent_gradient_hm(meth, sur, P, Z0, d, Cd, A, lay, h)
            else:
                Zp, hist = self._gradient_hm(meth, sur, M0, d, Cd, A, lay, h)
                P = make("none", self.dims, self.lo, self.hi)
            fwd_full(Zp)
            Gp = cache["G"]
        elif meth in ("PCN", "SMC", "HYBRID", "MCMC", "GN"):
            return self._sample_hm(meth, tag, forward, param, sur, P, Z0, M0, d, Cd, A, F, D0, lay, h,
                                   fwd_full, cache, finish=lambda *a, **k: self._finish_hm(*a, **k))
        else:
            raise ValueError(f"history_matching.method {method}")
        res = self._finish_hm(tag, method, forward, param, sur, P, Zp, Gp, hist, t0, d, Cd, A, F, D0, M0, lay, h,
                              poro=locals().get("poro_match"))
        if sur is not None and yes((h.get("refine") or {}).get("enabled", "No")) and len(Zp) > 1:
            self._refine(tag, param, sur, M0, d, Cd, A, F, lay, h)
        return res

    def _refine(self, tag, param, sur, M0, d, Cd, A, F, lay, h):
        """The MAP and the best-fitting member of a matched ensemble, each taken further by L-BFGS,
        GA, PSO, RML, DGN (Gao et al. 2017), pCN-MCMC and SMC (resopt.hm.refine) on the same
        surrogate forward and posterior; a level-set member keeps its own porosity, a DCT / VCAE
        one the porosity fit.  Writes <tag>/refine.json and <tag>/refine_fields.npz."""
        from resopt.hm.refine import Target, refine
        from resopt.hm.sampling import Subspace
        rc = dict(h.get("refine") or {})
        methods = [str(m).lower() for m in rc.get("methods", ["lbfgs", "ga", "pso", "rml", "dgn", "pcn", "smc"])]
        z = np.load(self.out / tag / "posterior.npz")
        Mp = np.asarray(z["logk"], float)
        starts = {"MAP": int(z["map_idx"]), "best": int(z["best_idx"])}
        pf_ = self.out / tag / "porosity.npy"
        Pp = np.load(pf_).astype(float).reshape(len(Mp), -1) if pf_.exists() else None
        Pz = getattr(self, "_pfit", {}).get(param + "+poro") or getattr(self, "_pfit", {}).get(param)  # joint VCAE first
        if Pz is None or param in ("none", "level_set"):
            enc = dec = lambda X: np.atleast_2d(np.asarray(X, float))  # noqa: E731 -- ln k on the grid
        else:
            enc, dec = Pz.encode, Pz.decode
        sub = Subspace(enc(M0))
        ens_xi = sub.coords(enc(Mp))
        sd = np.sqrt(Cd)
        truth = self.case.field.parent / "truth_perm.npy"
        tk = ps.to_m(np.load(truth)).ravel() if truth.exists() else None
        self.log(f"  refine [{tag}]: MAP member {starts['MAP']} and best-fitting member {starts['best']}, "
                 f"methods {', '.join(methods)}; prior subspace rank {sub.r}, k {min(int(rc.get('k', 30)), sub.r)}")

        def score(Zs, pf):
            M = dec(Zs)
            G = sur.hm_batch(ps.to_k(M), [pf(m) for m in M], lay)
            return M, G
        rows, fields = [], {}
        for label, idx in starts.items():
            poro_s = Pp[idx] if (Pp is not None and param == "level_set") else None
            pf = (lambda m, p_=poro_s: p_) if poro_s is not None else self.poro_of
            t = Target(sub, enc(Mp[idx:idx + 1])[0], lambda Z: score(Z, pf)[1][:, A], d[A], sd[A])
            out = refine(t, methods, ens_xi, rc, log=self.log)
            out = {"start": {"xi": t.xs, "sample": None, "history": [], "s": 0.0, "n_forward": 0}, **out}
            for m, o in out.items():
                Zb = t.zs[None] if m == "start" else t.z(o["xi"])
                Mb, Gb = score(Zb, pf)
                g = Gb[0]
                row = {"start": label, "member": idx, "method": m,
                       "neg_log_post": float(0.5 * np.sum(np.asarray(o["xi"]) ** 2) + 0.5 * np.sum(((g[A] - d[A]) / sd[A]) ** 2)),
                       "assim_nrmse": float(np.sqrt(np.mean(((g[A] - d[A]) / sd[A]) ** 2))),
                       "heldback_nrmse": float(np.sqrt(np.mean(((g[F] - d[F]) / sd[F]) ** 2))),
                       "logk_rmse_vs_truth": None if tk is None else float(np.sqrt(np.mean((Mb[0] - tk) ** 2))),
                       "n_forward": o["n_forward"], "s": o["s"], "coverage": None, "sample_size": 0}
                S = o["sample"]
                if S is not None and len(S) > 2:
                    _, Gs = score(t.z(S[: int(rc.get("score_sample", 40))]), pf)
                    lo_, hi_ = np.percentile(Gs[:, F], 10, 0), np.percentile(Gs[:, F], 90, 0)
                    row["coverage"] = float(np.mean((d[F] >= lo_) & (d[F] <= hi_)))
                    row["sample_size"] = int(len(Gs))
                rows.append(row)
                fields[f"{label}_{m}"] = Mb[0].astype(np.float32)
                self.log(f"    {label} -> {m}: -log post {row['neg_log_post']:.5g}, assim NRMSE {row['assim_nrmse']:.3g}, "
                         f"held-back NRMSE {row['heldback_nrmse']:.3g}"
                         + (f", ln k RMSE {row['logk_rmse_vs_truth']:.3f}" if tk is not None else "")
                         + (f", held-back P10-P90 coverage {row['coverage']:.2f}" if row["coverage"] is not None else ""))
        (self.out / tag / "refine.json").write_text(json.dumps({"tag": tag, "rows": rows}, indent=1))
        np.savez_compressed(self.out / tag / "refine_fields.npz", **fields)
        return rows

    def _finish_hm(self, tag, method, forward, param, sur, P, Zp, Gp, hist, t0, d, Cd, A, F, D0, M0, lay, h,
                   map_idx=None, extra=None, poro=None):
        """Score a matched ensemble (or single estimate) Zp in parameterisation P: NVRS check when
        matched on the surrogate, the scores, and the MAP member (highest posterior density in the
        prior-ensemble subspace: -0.5 |xi|^2 - Phi) scored on its own."""
        Mp = P.decode(Zp)
        wall = time.time() - t0
        (self.out / tag).mkdir(parents=True, exist_ok=True)
        # NVRS check of the matched ensemble when it was matched on the surrogate
        if sur is not None and yes(h.get("verify_with_nvrs", "No")):  # the user: never the whole ensemble
            # with the matched porosity when the method estimated it (ELS / SELE), else the ln k fit
            Pv = poro if poro is not None and len(poro) == len(Mp) else [self.poro_of(m) for m in Mp]
            outs = self.run(f"{tag}/nvrs_check", [(ps.to_k(m), ph) for m, ph in zip(Mp, Pv)], self.hist_schedule(), tend=self.t_hist)
            Gp_nvrs, _ = self._data(outs, lay)
        else:
            Gp_nvrs = Gp
            outs = None
        res = self._score(tag, method, forward, param, d, Cd, A, F, D0, Gp, Gp_nvrs, M0, Mp, hist, wall, lay)
        # the MAP member
        if map_idx is None:
            if len(Mp) == 1:
                map_idx = 0
            else:
                from resopt.hm.sampling import Subspace
                Zg = P.encode(M0) if P.name != "none" else M0
                sub = Subspace(Zg)
                xi = sub.coords(Zp if P.name != "none" else Mp)
                phi = 0.5 * np.sum((Gp[:, A] - d[A]) ** 2 / Cd[A], axis=1)
                # IES2 returns the ensemble mean as an extra forecast row: score the members only
                n_ = min(len(xi), len(phi))
                map_idx = int(np.argmax(-0.5 * np.sum(xi[:n_] ** 2, 1) - phi[:n_]))
        sd = np.sqrt(Cd)
        g = Gp_nvrs[map_idx]
        mp = {"member": int(map_idx),
              "assim_nrmse": float(np.sqrt(np.mean(((g[A] - d[A]) / sd[A]) ** 2))),
              "heldback_nrmse": float(np.sqrt(np.mean(((g[F] - d[F]) / sd[F]) ** 2)))}
        truth = self.case.field.parent / "truth_perm.npy"
        if truth.exists():
            mp["logk_rmse_vs_truth"] = float(np.sqrt(np.mean((Mp[map_idx] - ps.to_m(np.load(truth))) ** 2)))
        res["map"] = mp
        # the best-fitting member: lowest data misfit on the assimilated window (no prior term)
        nm_ = min(len(Mp), len(Gp_nvrs))
        best_idx = int(np.argmin(np.sum((Gp_nvrs[:nm_][:, A] - d[A]) ** 2 / Cd[A], axis=1)))
        gb = Gp_nvrs[best_idx]
        bm = {"member": best_idx, "assim_nrmse": float(np.sqrt(np.mean(((gb[A] - d[A]) / sd[A]) ** 2))),
              "heldback_nrmse": float(np.sqrt(np.mean(((gb[F] - d[F]) / sd[F]) ** 2)))}
        if truth.exists():
            bm["logk_rmse_vs_truth"] = float(np.sqrt(np.mean((Mp[best_idx] - ps.to_m(np.load(truth))) ** 2)))
        res["best"] = bm
        if extra:
            res.update(extra)
        self.log(f"  [{tag}] MAP (member {map_idx}): assimilated NRMSE {mp['assim_nrmse']:.2f}, held-back NRMSE "
                 f"{mp['heldback_nrmse']:.2f}" + (f", ln k RMSE vs truth {mp['logk_rmse_vs_truth']:.3f}"
                                                  if "logk_rmse_vs_truth" in mp else ""))
        np.savez_compressed(self.out / tag / "posterior.npz", logk=Mp.astype(np.float32), G=Gp_nvrs.astype(np.float32),
                            G0=D0.astype(np.float32), map_idx=np.int32(map_idx), best_idx=np.int32(best_idx))
        if getattr(self, "_joint_P", None) is not None and poro is None:  # each member's decoded porosity
            np.save(self.out / tag / "porosity.npy", np.array([self.poro_of(m) for m in Mp], np.float32))
        if outs is not None:
            res["posterior_outputs"] = [str(o) if o else None for o in outs]
        elif sur is None:
            res["posterior_outputs"] = [str(p) for p in sorted((self.out / tag).glob("iter*/M*/OUTPUT"))[-len(Mp):]]
        (self.out / tag / "result.json").write_text(json.dumps(res, indent=1))
        self.state.setdefault("hm", {})[tag] = res
        self._save_state()
        return res

    def _start_field(self, h):
        """history_matching.start_from: a study tag whose best member (else MAP) starts the refiners --
        the best of the best members of every ensemble method (runs/study/gauss_hm.py); None: as before."""
        tg = h.get("start_from")
        if not tg:
            return None
        z = np.load(self.out / str(tg) / "posterior.npz")
        i = int(z["best_idx"]) if "best_idx" in z.files else int(z["map_idx"])
        self.log(f"  start: the best member of [{tg}] (member {i})")
        return z["logk"][i].astype(float)

    def _sample_hm(self, meth, tag, forward, param, sur, P, Z0, M0, d, Cd, A, F, D0, lay, h, fwd_full, cache, finish):
        """PCN / SMC alone (from the prior), or HYBRID: IES2 -> pCN -> SMC -> ADJOINT, each stage
        started from the previous stage's MAP, each stage scored as its own entry (tag_1_IES2 ...).
        pCN and SMC work in the prior-ensemble subspace of P's space (resopt.hm.sampling)."""
        from resopt.hm.ensemble import history_match
        from resopt.hm.param import make
        from resopt.hm.sampling import Subspace, gauss_newton, pcn, rwm, smc
        s = dict(h.get("sampling") or {})
        sub = Subspace(Z0)
        dA, CdA = d[A], Cd[A]
        n_runs = {"n": 0}

        def phi_fn(Xi):
            G = fwd_full(sub.z(Xi))
            n_runs["n"] += len(Xi)
            return 0.5 * np.sum((G[:, A] - dA) ** 2 / CdA, axis=1)

        def logpost(Xi, Phi):
            return -0.5 * np.sum(np.atleast_2d(Xi) ** 2, 1) - Phi

        def run_pcn(start, label):
            n = int(s.get("pcn_chains", 20))
            X0 = np.repeat(np.atleast_2d(start), n, 0) if np.atleast_2d(start).shape[0] == 1 else start
            r = pcn(phi_fn, X0, n_steps=int(s.get("pcn_steps", 30)), beta=float(s.get("pcn_beta", 0.2)),
                    callback=lambda m: self.log(f"  [{label}] " + m))
            return r

        def run_smc(Xi_q, center, label):
            return smc(phi_fn, Xi_q, n_particles=int(s.get("smc_particles", 40)), ess_frac=float(s.get("smc_ess", 0.5)),
                       n_mutate=int(s.get("smc_mutate", 3)), max_temps=int(s.get("smc_max_temps", 12)), center=center,
                       callback=lambda m: self.log(f"  [{label}] " + m))

        def score_samples(stag, label, r, t0):
            Zs = sub.z(r.Xi)
            fwd_full(Zs)
            lp = logpost(r.Xi, r.Phi)
            return finish(stag, label, forward, param, sur, P, Zs, cache["G"], r.history, t0, d, Cd, A, F, D0, M0, lay, h,
                          map_idx=int(np.argmax(lp)), extra={"forward_runs": int(r.n_forward)})

        xi0 = sub.coords(Z0)
        m_s = self._start_field(h)
        xi_s = None
        if m_s is not None:  # the refiners start at the best of the best (its projection on the subspace)
            z_s = P.encode(m_s[None]) if hasattr(P, "encode") else m_s[None]
            xi_s = sub.coords(z_s)[0]
            prj = sub.z(xi_s[None])[0] - np.asarray(z_s, float)[0]
            self.log(f"  start field projected on the prior subspace (rank {sub.r}): RMSE {float(np.sqrt(np.mean(prj ** 2))):.4g}")
        if meth == "PCN":
            t0 = time.time()
            r = run_pcn(xi0 if xi_s is None else xi_s, tag)
            return score_samples(tag, "pCN-MCMC" + (" from the best of best" if xi_s is not None else ""), r, t0)
        if meth == "SMC":
            t0 = time.time()
            r = run_smc(xi0, np.zeros(sub.r) if xi_s is None else xi_s, tag)  # q ~ the prior (centred on the start)
            return score_samples(tag, "SMC" + (" from the best of best" if xi_s is not None else ""), r, t0)
        if meth == "MCMC":
            t0 = time.time()
            n = int(s.get("pcn_chains", 20))
            r = rwm(phi_fn, np.repeat((xi0.mean(0) if xi_s is None else xi_s)[None], n, 0),
                    n_steps=int(s.get("pcn_steps", 30)), step=float(s.get("rwm_step", 0.1)),
                    callback=lambda m: self.log(f"  [{tag}] " + m))
            return score_samples(tag, "MCMC (random walk)" + (" from the best of best" if xi_s is not None else ""), r, t0)
        if meth == "GN":
            t0 = time.time()

            def g_fn(Xi):
                n_runs["n"] += len(Xi)
                return fwd_full(sub.z(Xi))[:, A]
            r = gauss_newton(g_fn, xi0.mean(0) if xi_s is None else xi_s, dA, np.sqrt(CdA),
                             iters=int(s.get("gn_iters", 10)), callback=lambda m: self.log(f"  [{tag}] " + m))
            return score_samples(tag, "Gauss-Newton" + (" from the best of best" if xi_s is not None else ""), r, t0)

        # HYBRID: IES2 -> pCN -> SMC -> ADJOINT, each started from the previous MAP
        self.log(f"  HYBRID: IES2 -> pCN -> SMC -> ADJOINT on {forward}, {param}; prior subspace rank {sub.r}")
        t0 = time.time()
        res = history_match(Z0, lambda Z: fwd_full(Z)[:, A], dA, CdA, method="IES2", seed=0,
                            callback=lambda i, msg, *_: self.log(f"  [{tag}_1_IES2] " + msg), ies2=dict(h.get("ies2") or {}))
        Zi = res.ensembles[-1]
        Gi = fwd_full(Zi)
        xi_i = sub.coords(Zi)
        phi_i = 0.5 * np.sum((Gi[:, A] - dA) ** 2 / CdA, axis=1)
        k = int(np.argmax(logpost(xi_i, phi_i)))
        r1 = finish(f"{tag}_1_IES2", "HYBRID 1: IES2", forward, param, sur, P, Zi, Gi, res.misfit_mean, t0, d, Cd, A, F,
                    D0, M0, lay, h, map_idx=k)
        self.log(f"  HYBRID: IES2 MAP = member {k} (log posterior {logpost(xi_i[k], phi_i[k])[0]:.5g}) -> pCN")
        t0 = time.time()
        rp = run_pcn(xi_i[k], f"{tag}_2_PCN")
        score_samples(f"{tag}_2_PCN", "HYBRID 2: pCN from the IES2 MAP", rp, t0)
        self.log(f"  HYBRID: pCN MAP log posterior {rp.map_logpost:.5g} -> SMC centred there (pCN chains' covariance)")
        t0 = time.time()
        rs = run_smc(rp.Xi, rp.map_xi, f"{tag}_3_SMC")
        score_samples(f"{tag}_3_SMC", "HYBRID 3: SMC from the pCN MAP", rs, t0)
        self.log(f"  HYBRID: SMC MAP log posterior {rs.map_logpost:.5g} -> ADJOINT from that field")
        t0 = time.time()
        x0 = P.decode(sub.z(rs.map_xi))[0]
        Xa, hist = self._adjoint_deterministic(sur, M0, d, Cd, A, lay, h, x0=x0)
        Pg = make("none", self.dims, self.lo, self.hi)
        Ga = np.array([sur.hm_data(ps.to_k(m), self.poro_of(m), lay) for m in Xa])
        r4 = finish(f"{tag}_4_ADJOINT", "HYBRID 4: ADJOINT from the SMC MAP (final)", forward, "none", sur, Pg, Xa, Ga,
                    hist, t0, d, Cd, A, F, D0, M0, lay, h, map_idx=0)
        self.log(f"  HYBRID done: MAP ln k RMSE vs truth: IES2 {r1['map'].get('logk_rmse_vs_truth', float('nan')):.3f} "
                 f"-> final {r4['map'].get('logk_rmse_vs_truth', float('nan')):.3f}")
        return r4

    def _latent_gradient_hm(self, meth, sur, P, Z0, d, Cd, A, lay, h):
        """RML / MAP in a generative model's latent space (non-Gaussian priors): per member j
        minimise 0.5 ||(g(D(z)) - d_j) / sd||^2 + 0.5 ||z - z_j||^2 by L-BFGS-B, the gradient by
        reverse mode through the decoder D and the surrogate g (its adjoint).  ADJOINT: one MAP
        estimate from the latent mean with the unperturbed data (0.5 ||z||^2, the N(0, I) prior),
        the ensemble spread around it as in the grid version."""
        from scipy.optimize import minimize
        torch = P.torch
        dec = P.dec if hasattr(P, "dec") else P.G
        dec.eval()
        act = self.case.actnum
        layA = obs.Layout(lay.times[lay.times <= self.t_assim], lay.rows, lay.producers, lay.injectors)
        dA, CdA = d[A], Cd[A]
        rng = np.random.default_rng(0)
        n_mem = int(h.get("rml_members", 10))
        starts = [np.zeros(Z0.shape[1])] if meth == "ADJOINT" else list(Z0[:n_mem])
        out, hist = [], []
        for j, zj in enumerate(starts):
            dj = dA if meth == "ADJOINT" else dA + rng.standard_normal(dA.size) * np.sqrt(CdA)

            def fg(zv, zj=zj, dj=dj):
                z = torch.tensor(np.asarray(zv, np.float32)[None], device=P.dev, requires_grad=True)
                x = (dec(z).reshape(1, -1) * P.sd + P.mu).clamp(self.lo, self.hi)
                xn = x.detach().cpu().numpy()[0].astype(float)
                J, g = sur.misfit_grad(xn, act, dj, CdA, self.poro_of(xn), layA)
                x.backward(torch.tensor(np.asarray(g, np.float32)[None], device=P.dev))
                gz = z.grad.detach().cpu().numpy()[0].astype(float)
                return J + 0.5 * np.sum((zv - zj) ** 2), gz + (zv - zj)
            r = minimize(fg, np.array(zj, float), jac=True, method="L-BFGS-B",
                         options={"maxiter": int(h.get("max_iter", 20))})
            out.append(r.x)
            hist.append(float(r.fun))
            self.log(f"  {meth} (latent {P.name}) member {j + 1}/{len(starts)}: objective -> {r.fun:.4g} "
                     f"({r.nit} L-BFGS-B iterations)")
        Z = np.array(out)
        if meth == "ADJOINT":
            Z = Z + (Z0 - Z0.mean(0)) * 0.3
        return Z, hist

    def _adjoint_deterministic(self, sur, M0, d, Cd, A, lay, h, x0=None):
        """ADJOINT: deterministic gradient history matching on the grid.  min J(x) + lambda TV(x)
        over ln k in every cell, from the prior mean, the data misfit's gradient by the surrogate's
        adjoint, lambda by Morozov's discrepancy principle (resopt.hm.gradient).  One estimate."""
        from resopt.hm.gradient import deterministic_adjoint
        a = dict(h.get("adjoint") or {})
        act = self.case.actnum
        layA = obs.Layout(lay.times[lay.times <= self.t_assim], lay.rows, lay.producers, lay.injectors)
        dA, CdA = d[A], Cd[A]

        def mg(x):
            return sur.misfit_grad(x, act, dA, CdA, self.poro_of(x), layA)
        r = deterministic_adjoint(mg, M0.mean(0) if x0 is None else x0, self.lo, self.hi, self.dims, int(A.sum()),
                                  reg=str(a.get("regularisation", "tv")).lower(), tv_eps=float(a.get("tv_eps", 0.05)),
                                  wz=float(a.get("tv_wz", 1.0)), lambda_factor=float(a.get("lambda_factor", 10.0)),
                                  max_stages=int(a.get("max_stages", 4)), tau=float(a.get("tau", 1.0)),
                                  max_iter=int(a.get("max_iter", 40)), callback=lambda m: self.log("  " + m))
        self.log(f"  ADJOINT: {r.n_grad} adjoint gradients; final data misfit {r.misfit:.5g}")
        return r.x[None], r.history

    def _adjoint_nvrs(self, M0, d, Cd, A, lay, h, tag, x0=None):
        """ADJOINT on NVRS-CUDA: min J(x) + lambda TV(x) over ln k in every cell, J the producer
        well-data misfit (WOPR WWPR WGPR WWCT WGOR up to assimilate_until) and its gradient from
        NVRS's discrete adjoint, one forward + one backward run per evaluation (checked against
        finite differences of full runs to ~1 %).  Injector WBHP is not in the adjoint's
        objective; it is still scored afterwards from a normal NVRS run of the result."""
        from resopt.hm.gradient import deterministic_adjoint
        from resopt.hm.nvrs_adjoint import CellAdjoint
        a = dict(h.get("adjoint") or {})
        sub = "adjoint_smooth" if a.get("nvrs_smooth") else "adjoint"  # the NVRS runs of each variant
        ca = CellAdjoint(self, lay, d, np.sqrt(Cd), A, self.out / tag / sub, self.t_assim,
                         log=self.log, newton_tol=float(a.get("nvrs_newton_tol", 1e-4)),
                         online_ml=str(a.get("nvrs_online_ml", "Yes")).lower() in ("yes", "true", "1"))
        skipped = int(A.sum()) - ca.n_d
        self.log(f"  ADJOINT on NVRS-CUDA: {ca.n_d} producer data in the adjoint's objective"
                 + (f" ({skipped} injector WBHP data left out of it)" if skipped else ""))
        last = {}

        def mg(x):
            try:
                J, g = ca.misfit_grad(x)
                last["J"] = J
                return J, g
            except RuntimeError as e:  # a failed run: a large value sends the line search back
                self.log(f"    {e}")
                return 1e3 * max(last.get("J", 1e6), 1.0), np.zeros_like(x)
        r = deterministic_adjoint(mg, M0.mean(0) if x0 is None else x0, self.lo, self.hi, self.dims, ca.n_d,
                                  reg=str(a.get("regularisation", "tv")).lower(), tv_eps=float(a.get("tv_eps", 0.05)),
                                  wz=float(a.get("tv_wz", 1.0)), lambda_factor=float(a.get("lambda_factor", 10.0)),
                                  max_stages=int(a.get("max_stages", 4)), tau=float(a.get("tau", 1.0)),
                                  max_iter=int(a.get("nvrs_max_iter", a.get("max_iter", 40))),
                                  first_step=float(a.get("nvrs_first_step", 0.5)),
                                  smooth=(tuple(float(v) for v in a["nvrs_smooth"])
                                          if a.get("nvrs_smooth") else None),
                                  callback=lambda m: self.log("  " + m))
        self.log(f"  ADJOINT (NVRS): {r.n_grad} NVRS adjoint runs; final data misfit {r.misfit:.5g}")
        return r.x[None], r.history

    def _torch_start(self, h, M0, d=None, Cd=None, A=None):
        """The start field of TORCH (``torch.start``): best_prior (default: the prior realisation
        whose NVRS run fits the matched data best -- NVRS's own exploration, the prior runs exist
        already), prior_mean, or a list of study tags whose MAP is used, the first that exists."""
        t = dict(h.get("torch") or {})
        start = t.get("start", "best_prior")
        if start == "prior_mean":
            return M0.mean(0), "prior mean"
        if start == "best_prior" and d is not None:
            lay = self.layout()
            D0, _ = self._data(self.state["prior_outputs"][:len(M0)], lay)
            phi = 0.5 * np.nansum((D0[:, A] - d[A]) ** 2 / Cd[A], axis=1)
            k = int(np.nanargmin(phi))
            self.log(f"  TORCH: start from prior realisation {k} (NVRS misfit {phi[k]:.5g}; median {np.nanmedian(phi):.5g})")
            return M0[k].astype(float), f"prior realisation {k}"
        for tg in (start if isinstance(start, list) else []):
            p = self.out / tg / "posterior.npz"
            if p.exists():
                z = np.load(p)
                self.log(f"  TORCH: start from the MAP of {tg} (the surrogate's exploration)")
                return z["logk"][int(z["map_idx"])].astype(float), tg
        self.log("  TORCH: no surrogate match found; start from the prior mean")
        return M0.mean(0), "prior mean"

    def _torch_surrogate(self, M0, h, tag, lay_s):
        """TORCH with the surrogate as the forward model: torch.optim.LBFGS (strong Wolfe) where
        every step runs the autoregressive surrogate (FNO pressure, U-FNO saturations and its
        jointly trained well head), the gradient by reverse-mode autograd through the rollout --
        the surrogate's adjoint -- instead of NVRS's.  ln k in every cell (Gaussian-smoothed update,
        TV-regularised) and porosity an independent field; the start is the prior realisation whose
        NVRS run fits best, with its OWN porosity (not the ln k fit, which raised the start's misfit
        65-fold on NVRS).  Returns (ln k (1, n), J history, porosity (1, n), G on ``lay_s``)."""
        import types
        from resopt.generic_ar.forward_adapter import ARSurrogate
        from resopt.hm.nvrs_torch import SurrogateSim, torch_hm
        from resopt.hm.param import _device
        t = dict(h.get("torch") or {})
        noise = {k: tuple(v) for k, v in (h.get("noise") or {}).items()}
        tmpl = self.template_run()
        sur = self.surrogate()  # the chosen state well model (history_matching.well_model), no Peaceman
        if not isinstance(sur, ARSurrogate):
            raise ValueError("TORCH needs the differentiable rollout: well_model states_fno1d / states_lstm / states_ccr")
        # the start, on the full layout (the prior NVRS runs give every row)
        lay = self.layout()
        d = np.array(self.state["d_obs"], float)
        Cd = obs.noise_variance(d, lay, noise, h.get("data_scaling"))
        A = np.tile(lay.times, len(lay.rows)) <= self.t_assim
        x0, src = self._torch_start(h, M0, d, Cd, A)
        _, P0 = self.prior_rock(len(M0), int(self.c["priors"].get("seed", 1)))
        p0 = P0[int(src.split()[-1])].astype(float) if src.startswith("prior realisation") else None
        # the surrogate's own data: producer rates (+ injector BHP when its head predicts it)
        if sur.rate_only:
            keep = np.concatenate([np.full(len(lay.times), q in obs.PRODUCER_QUANTITIES) for q, _ in lay.rows])
            lay, d = obs.rate_rows(lay), d[keep]
            Cd = obs.noise_variance(d, lay, noise, h.get("data_scaling"))
        A = np.tile(lay.times, len(lay.rows)) <= self.t_assim
        layA = obs.Layout(lay.times[lay.times <= self.t_assim], lay.rows, lay.producers, lay.injectors)
        sim = SurrogateSim(sur, layA, d[A], np.sqrt(Cd[A]), self.log)
        ca = types.SimpleNamespace(act=np.asarray(self.case.actnum, bool).ravel(), n_d=int(A.sum()), n=0)
        truth = self.case.field.parent / "truth_perm.npy"
        tk = ps.to_m(np.load(truth)).ravel() if truth.exists() else None
        tp = None
        rock = self.case.field.parent / "ROCK.INC"
        if rock.exists():
            from resopt.hm.adjoint_report import _read_inc
            tp = np.asarray(_read_inc(rock, "PORO"), float)
        hon = None
        if yes(t.get("honour_wells", "Yes")) and tk is not None and tp is not None:
            from resopt.hm.honour import Honour
            hon = Honour(self.dims, [(i, j) for _w, i, j, _k in self.syn.WELLS], tk, tp)
        fs = t.get("first_step", [None, 0.05])
        self.log(f"  TORCH on the surrogate: start {src} (own porosity), {int(A.sum())} data assimilated, "
                 f"{'rate rows' if sur.rate_only else 'rates and injector BHP'}")
        x, phi, hist = torch_hm(self, ca, sim, x0, param="none", poro=True, tp=tp, honour=hon, p0=p0,
                                first_step=(fs[0], fs[1]), lam_factor=float(t.get("lam_factor", 0.01)),
                                iters=int(t.get("surrogate_iters", 100)),
                                smooth=tuple(float(v) for v in t.get("smooth", [1.0, 4.0, 4.0])) or None,
                                tk=tk, log=self.log)
        (self.out / tag).mkdir(parents=True, exist_ok=True)
        (self.out / tag / "torch_history.json").write_text(json.dumps({"start": src, "forward": "surrogate",
                                                                        "history": hist}, indent=1))
        np.save(self.out / tag / "porosity.npy", np.asarray(phi, np.float32)[None])
        G = sur.hm_data(ps.to_k(x), phi, lay_s)[None]  # scored on the surrogate it was matched on
        return np.asarray(x)[None], [e["J"] for e in hist], np.asarray(phi)[None], G

    def _torch_nvrs(self, M0, d, Cd, A, lay, h, tag, param, P):
        from resopt.hm.nvrs_adjoint import CellAdjoint
        from resopt.hm.nvrs_torch import NvrsSim, torch_hm
        a = dict(h.get("adjoint") or {})
        t = dict(h.get("torch") or {})
        ca = CellAdjoint(self, lay, d, np.sqrt(Cd), A, self.out / tag / "torch", self.t_assim,
                         log=self.log, newton_tol=float(a.get("nvrs_newton_tol", 1e-4)),
                         online_ml=str(a.get("nvrs_online_ml", "Yes")).lower() in ("yes", "true", "1"))
        x0, src = self._torch_start(h, M0, d, Cd, A)
        truth = self.case.field.parent / "truth_perm.npy"
        tk = ps.to_m(np.load(truth)).ravel() if truth.exists() else None
        tp = None
        rock = self.case.field.parent / "ROCK.INC"
        if rock.exists():
            from resopt.hm.adjoint_report import _read_inc
            tp = _read_inc(rock, "PORO")
        por = str(t.get("porosity", "independent")).lower() == "independent"
        fs = t.get("first_step", [None, 0.05])
        hon = None
        if str(t.get("honour_wells", "Yes")).lower() in ("yes", "true", "1") and tk is not None and tp is not None:
            from resopt.hm.honour import Honour  # the well voxels keep their well-log perm and poro (honour2.m)
            hon = Honour(self.dims, [(i, j) for _w, i, j, _k in self.syn.WELLS], tk, tp)
        x, phi, hist = torch_hm(self, ca, NvrsSim(ca, self.log), x0, param=param, poro=por, tp=tp, honour=hon,
                                first_step=(fs[0], fs[1]),
                           lam_factor=float(t.get("lam_factor", 0.01)), iters=int(t.get("iters", 30)),
                           smooth=tuple(float(v) for v in t.get("smooth", [1.0, 4.0, 4.0])) or None,
                           levelset=P if param == "level_set" else None, tk=tk, log=self.log)
        (self.out / tag).mkdir(parents=True, exist_ok=True)
        (self.out / tag / "torch_history.json").write_text(json.dumps({"start": src, "history": hist}, indent=1))
        np.save(self.out / tag / "porosity.npy", np.asarray(phi, np.float32))
        if tp is not None:
            self.log(f"  TORCH: porosity RMSE vs truth {np.sqrt(np.mean((self.poro_of(x0) - tp) ** 2)):.4f} (start, "
                     f"from the fit) -> {np.sqrt(np.mean((phi - tp) ** 2)):.4f}")
        return np.asarray(x)[None], [e["J"] for e in hist], np.asarray(phi)[None]

    def _els_nvrs(self, M0, d, Cd, A, lay, h, tag, meth="ELS", param="level_set", Pk=None, sur=None):
        """Ensemble level set (ELS) or sparse ensemble level set (SELE) on NVRS-CUDA
        (resopt.hm.ensemble_levelset): the prior members' own porosity, sand / shale cuts by
        2-means on a prior library, Norne's well-distance localisation on the field rows.  SELE:
        ``Pk`` the ln k parameterisation already fitted (``param``), a second one of the same kind
        fitted on the porosity library.  Returns (ln k, G to t_hist, poro, G)."""
        from resopt.hm.ensemble import norne_localisation
        from resopt.hm.ensemble_levelset import ensemble_level_set
        from resopt.hm.param import _kmeans, make
        import torch
        e = dict(h.get("els") or {})
        seed = int(self.c["priors"].get("seed", 1))
        Mr, P0 = self.prior_rock(len(M0), seed)  # the prior run's own rock (same seed)
        if not np.allclose(Mr, M0, atol=1e-3):
            self.log("  ELS: prior porosity not reproducible from the seed; using the porosity fit of each member")
            P0 = np.array([self.poro_of(m) for m in M0])
        lib, plib = self.prior_rock(int((self.c.get("parameterisation") or {}).get("library_size", 500)), seed + 1000)

        def cut(v):  # truncation by 2-means; the library's facies means (shale, sand) as a fallback
            t = torch.as_tensor(np.random.default_rng(0).choice(v.ravel(), 200_000), dtype=torch.float32).reshape(-1, 1)
            C, _ = _kmeans(t, 2)
            c = float(C.mean())
            return c, (float(v[v < c].mean()), float(v[v >= c].mean()))
        (ck, mk), (cp, mp_) = cut(lib), cut(plib)
        # bounds of the updated fields: the prior's own range (0.1 - 99.9 percentiles of the library),
        # as the thesis code honours (perm >= 5.05 mD), not the simulator's 0.1 - 20,000 mD; an ES-MDA
        # step to 0.1 mD at a producer leaves NVRS unable to converge
        bk = tuple(float(v) for v in np.percentile(lib, [0.1, 99.9]))
        bp = tuple(float(v) for v in np.clip(np.percentile(plib, [0.1, 99.9]), 0.02, 0.35))
        hon = None
        if str(e.get("honour_wells", "Yes")).lower() in ("yes", "true", "1"):
            # the well voxels (all layers) keep their well-log perm and poro (resopt.hm.honour, honour2.m)
            from resopt.hm.adjoint_report import _read_inc
            from resopt.hm.honour import Honour
            tk_ = ps.to_m(np.load(self.case.field.parent / "truth_perm.npy")).ravel()
            tp_ = np.asarray(_read_inc(self.case.field.parent / "ROCK.INC", "PORO"), float).ravel()
            hon = Honour(self.dims, [(i, j) for _w, i, j, _k in self.syn.WELLS], tk_, tp_)
            self.log(f"  ELS: well data honoured: perm and poro of {len(hon.idx)} well voxels (all layers) kept at the "
                     f"well-log values")
        name, _, assim = meth.partition("-")
        assim = {"AREKI": "aREKI", "ENRML": "EnRML", "ENKF": "EnKF"}.get(assim or "ESMDA", assim or "ESMDA")
        codec_k = codec_p = None
        if name == "SELE":
            if Pk is None or param in ("none", "level_set"):
                raise ValueError("SELE needs a parameterisation for the codes: ksvd, pca, dct, kmeans, ae or vcae")
            pc = dict(self.c.get("parameterisation", {}))
            pc.pop("library_size", None)
            t0 = time.time()
            codec_k, codec_p = Pk, make(param, self.dims, 0.02, 0.35, **pc).fit(plib)
            self.log(f"  SELE: codes from {param}: ln k {Pk.dim}, porosity {codec_p.dim} (porosity fitted in "
                     f"{time.time() - t0:.1f}s)")
        loc_w = None
        if str(e.get("localisation", "norne")).lower() == "norne":
            loc_w = norne_localisation(self.dims, [(i, j) for _w, i, j, _k in self.syn.WELLS], float(h.get("loc_length", 10.0)))
        infl = h.get("inflation", ["rtps", 0.7])
        infl = (str(infl[0]).lower(), float(infl[1])) if infl else ("none", 0.0)
        self.log(f"  {name}: Y = [a, phi_k, b, phi_poro]; sand cut ln k {ck:.3g}, poro {cp:.3g}; narrow band "
                 f"{e.get('band', 1.0)} cells; bounds ln k [{bk[0]:.2f}, {bk[1]:.2f}], poro [{bp[0]:.3f}, {bp[1]:.3f}]; localisation {'norne' if loc_w is not None else 'none'} on the property "
                 f"rows; {name} with {assim}" + (f" ({int(h.get('n_assim', 4))} steps)" if assim == "ESMDA" else
                 f" (up to {int(h.get('max_iter', 8))} iterations)") + f"; inflation {infl[0]} {infl[1]:g}")
        it = {"i": 0}
        last = {}

        def fwd(K, P):
            it["i"] += 1
            if sur is not None:  # the surrogate as the forward model (NVRS checks the result afterwards)
                G = sur.hm_batch(ps.to_k(K), P, lay)
                last["G"] = G
                return G[:, cur["A"]]
            # (with the well data honoured the first state differs from the prior at the wells: rerun)
            if (it["i"] == 1 and np.allclose(K, np.clip(M0, *bk), atol=1e-6)
                    and np.allclose(P, np.clip(P0, *bp), atol=1e-6)
                    and len(self.state.get("prior_outputs") or []) == len(K)):
                # the first state is the prior itself (field and level set agree everywhere): its runs exist
                self.log(f"  {name}: iteration 1 = the prior ensemble; its NVRS runs reused")
                G, _ = self._data(self.state["prior_outputs"], lay)
                last["G"] = G
                return G[:, cur["A"]]
            outs = self.run(f"{tag}/iter{it['i']:02d}", [(ps.to_k(k), p) for k, p in zip(K, P)], self.hist_schedule(),
                            tend=self.t_hist)
            G, _ = self._data(outs, lay)
            last["G"] = G
            return G[:, cur["A"]]
        cur = {"A": A}

        def match(Am, loc_len, infl_, band_=None, scale_=1.0):
            """One ELS / SELE run on the data Am, Norne's localisation of length loc_len (0: none),
            narrow band half-width band_ (cells)."""
            cur["A"] = Am
            lw = (norne_localisation(self.dims, [(i, j) for _w, i, j, _k in self.syn.WELLS], float(loc_len))
                  if loc_len else None)
            K_, P_, hist_, _ = ensemble_level_set(M0, P0, fwd, d[Am], Cd[Am], self.dims, ck, cp, mk, mp_, bk,
                                                  bounds_p=bp, method=assim, n_assim=int(h.get("n_assim", 4)),
                                                  max_iter=int(h.get("areki_max_iter", 20) if str(assim).upper() == "AREKI" else h.get("max_iter", 8)),
                                                  band=float(e.get("band", 1.0) if band_ is None else band_),
                                                  inflation=infl_, log=self.log, loc_weights=lw,
                                                  ies2=dict(h.get("ies2") or {}), codec_k=codec_k, codec_p=codec_p,
                                                  honour=hon, keep_frac=yes(e.get("keep_fraction", "Yes")),
                                                  frac_scale=float(scale_))
            return K_, P_, hist_, last["G"]
        if yes((h.get("tune") or {}).get("enabled", "No")):
            # localisation length and RTPS factor chosen by cross-validation inside the assimilated
            # window (IES / IES2 take no inflation: their update is anchored / LM-damped)
            tu = dict(h.get("tune") or {})
            locs = [float(v) for v in tu.get("loc_lengths", [5, 10, 20, 0])]
            infs = [0.0] if assim in ("IES", "IES2") else [float(v) for v in tu.get("rtps", [0.0, 0.3, 0.6, 0.9])]
            # the narrow band half-width: how far from its boundary a member's level set may move per
            # update (a wider band lets channels grow and merge; the sand fraction is kept anyway)
            bands = [float(v) for v in tu.get("bands", [e.get("band", 1.0)])]
            # channel size: the sand fraction kept after each update is scale x the member's prior one
            scales = [float(v) for v in tu.get("frac_scales", [1.0])]
            grid = [((lc, bd, sc), ("rtps", f) if f > 0 else ("none", 0.0))
                    for lc in locs for bd in bands for sc in scales for f in infs]
            ((lc, bd, sc), infl), _tab = self._tune(
                f"{name}-{assim}", lambda Am, lb_, inf_: match(Am, lb_[0], inf_, lb_[1], lb_[2])[3], h, d, Cd, A, lay,
                grid, tag, "(Gaspari-Cohn length (cells), narrow band (cells), sand-fraction scale)", N=len(M0))
        else:
            lc = float(h.get("loc_length", 10.0)) if loc_w is not None else 0.0
            bd, sc = None, 1.0
        K, P, hist, _ = match(A, lc, infl, bd, sc)
        (self.out / tag).mkdir(parents=True, exist_ok=True)
        np.save(self.out / tag / "porosity.npy", P.astype(np.float32))
        return K, hist, P, last["G"]

    def _grid_post(self, h, M0, clean="facies"):
        """``mk(loc_length, frac_scale) -> post(M_new, M_old)`` for grid-space ln k: the update times
        Norne's Gaspari-Cohn weights to the wells (0: none), then the cleaning -- ``facies``: each
        member's sand fraction per layer kept at frac_scale x its prior one, a 3 x 3 majority filter
        against speckle, cells that changed facies to the facies mean; ``vcae``: projection onto the
        VCAE's prior manifold (decode(encode(m)))."""
        import torch
        from resopt.hm.ensemble import norne_localisation
        from resopt.hm.ensemble_levelset import facies_clean
        from resopt.hm.param import _kmeans
        seed = int(self.c["priors"].get("seed", 1))
        lib, _ = self.prior_rock(int((self.c.get("parameterisation") or {}).get("library_size", 500)), seed + 1000)
        t = torch.as_tensor(np.random.default_rng(0).choice(lib.ravel(), 200_000), dtype=torch.float32).reshape(-1, 1)
        C, _ = _kmeans(t, 2)
        ck = float(C.mean())
        means = (float(lib[lib < ck].mean()), float(lib[lib >= ck].mean()))
        nx, ny, nz = self.dims
        fr0 = (M0 >= ck).reshape(len(M0), nz, nx * ny).mean(-1)
        it_ = int(h.get("clean_iters", 1))
        Pv = None
        if clean == "vcae":
            Pv = getattr(self, "_pfit", {}).get("vcae")
            if Pv is None:
                from resopt.hm.param import make
                pc = dict(self.c.get("parameterisation", {}))
                pc.pop("library_size", None)
                Pv = make("vcae", self.dims, self.lo, self.hi, **pc).fit(lib)
                self.__dict__.setdefault("_pfit", {})["vcae"] = Pv
        wells = [(i, j) for _w, i, j, _k in self.syn.WELLS]
        self.log(f"  grid-space cleaning: {clean}; facies cut ln k {ck:.3g}, means {means[0]:.3g} / {means[1]:.3g}; "
                 f"prior sand fraction {fr0.mean():.3f}")

        def mk(loc_len, scale=1.0):
            lw = norne_localisation(self.dims, wells, float(loc_len)) if loc_len else None
            dev_frac = torch.as_tensor(np.clip(fr0 * float(scale), 0, 1), dtype=torch.float32)

            def post(Mn, Mo):
                X = Mo + (Mn - Mo) * lw[None] if lw is not None else Mn
                if clean == "facies":
                    fr = dev_frac if len(X) == len(fr0) else dev_frac.mean(0, keepdim=True).expand(len(X), nz)
                    from resopt.hm.param import _device
                    return facies_clean(X, ck, means, fr.to(_device()), self.dims, it_)
                if clean == "vcae":
                    return Pv.decode(Pv.encode(X))
                return X
            return post
        return mk

    @staticmethod
    def _crps(G, d, sd):
        """Mean continuous ranked probability score of an ensemble G (N, n) against data d (n), in
        units of the noise sd: E|g - d| - 1/2 E|g - g'| (a proper score: it rewards an ensemble
        that is both close to the data and as wide as its error, so a collapsed ensemble off the
        data scores badly).  On the GPU."""
        import torch
        from resopt.hm.param import _device
        dev = _device()
        Gt = torch.as_tensor(np.asarray(G, float) / sd, dtype=torch.float64, device=dev)
        dt = torch.as_tensor(np.asarray(d, float) / sd, dtype=torch.float64, device=dev)
        a = (Gt - dt).abs().mean(0)
        b = (Gt[:, None, :] - Gt[None, :, :]).abs().mean((0, 1))
        return float((a - 0.5 * b).mean())

    def _tune(self, label, run, h, d, Cd, A, lay, grid, tag, loc_name, N=None):
        """Localisation and inflation chosen by cross-validation inside the assimilated window, not
        fixed: every (localisation, inflation) pair in ``grid`` matches the data up to t_split (the
        assimilated report times less the last ``holdout`` fraction) and is scored by the CRPS of
        its predicted ensemble on t_split < t <= t_assim; the lowest CRPS wins and the caller then
        matches the whole window with it.  The held-back history (t_assim, t_hist] plays no part in
        the choice, so it stays an independent check.  ``run(Am, loc, infl) -> G (N, n_d)``.
        Returns ((loc, infl), table); the table goes to <tag>/tuning.json."""
        tu = dict(h.get("tune") or {})
        tt = np.tile(lay.times, len(lay.rows))
        ta = np.unique(lay.times[lay.times <= self.t_assim])
        n_val = min(max(1, int(round(float(tu.get("holdout", 0.25)) * len(ta)))), len(ta) - 2)
        t_split = float(ta[-n_val - 1])
        Afit, Aval = A & (tt <= t_split), A & (tt > t_split)
        self.log(f"  tune [{label}]: {len(grid)} (localisation, inflation) pairs; fit t <= {t_split:g} d "
                 f"({Afit.sum()} data), score CRPS on {t_split:g} < t <= {self.t_assim:g} d ({Aval.sum()} data)")
        rows = []
        for loc, infl in grid:
            t0 = time.time()
            try:
                G = run(Afit, loc, infl)
                nm = min(len(G), N or len(G))  # IES2 appends the ensemble mean as a row
                c = self._crps(G[:nm, Aval], d[Aval], np.sqrt(Cd[Aval]))
                fit = float(np.sqrt(np.mean(((G[:nm, Afit].mean(0) - d[Afit]) / np.sqrt(Cd[Afit])) ** 2)))
                spread = float(np.mean(G[:nm, Aval].std(0) / np.sqrt(Cd[Aval])))
            except Exception as ex:  # noqa: BLE001 -- a pair that breaks the update is just not chosen
                c, fit, spread = np.inf, np.nan, np.nan
                self.log(f"    tune: loc {loc}, inflation {infl[0]} {infl[1]:g} failed: {ex}")
            rows.append({"loc": loc, "inflation": list(infl), "crps": c, "fit_nrmse": fit, "val_spread": spread,
                         "s": round(time.time() - t0, 1)})
            self.log(f"    tune: loc {loc}, inflation {infl[0]} {infl[1]:g}: CRPS {c:.4g}, fit NRMSE {fit:.3g}, "
                     f"validation spread {spread:.3g} sd ({time.time() - t0:.0f}s)")
        b = min(rows, key=lambda r: r["crps"])
        self.log(f"  tune [{label}]: chosen loc {b['loc']} ({loc_name}; 0 = none), inflation {b['inflation'][0]} "
                 f"{b['inflation'][1]:g} (CRPS {b['crps']:.4g})")
        (self.out / tag).mkdir(parents=True, exist_ok=True)
        (self.out / tag / "tuning.json").write_text(json.dumps(
            {"label": label, "loc_name": loc_name, "t_split": t_split, "chosen": b, "grid": rows},
            indent=1, default=float))
        return (tuple(b["loc"]) if isinstance(b["loc"], list) else b["loc"], tuple(b["inflation"])), rows

    def _gradient_hm(self, meth, sur, M0, d, Cd, A, lay, h):
        """RML (one adjoint L-BFGS-B per member) or ADJOINT (MAP of the mean) on the surrogate."""
        from scipy.optimize import minimize
        s0 = np.maximum(M0.std(0), 1e-3)
        act = self.case.actnum
        layA = obs.Layout(lay.times[lay.times <= self.t_assim], lay.rows, lay.producers, lay.injectors)
        dA, CdA = d[A], Cd[A]
        rng = np.random.default_rng(0)
        anchors = [M0.mean(0)] if meth in ("ADJOINT", "LBFGS") else list(M0[: int(h.get("rml_members", 10))])
        m_s = self._start_field(h)  # the best of the best: every optimisation starts there
        out, hist = [], []
        for j, mj in enumerate(anchors):
            x_init = mj if m_s is None else np.clip(m_s, self.lo, self.hi)
            dj = dA if meth in ("ADJOINT", "LBFGS") else dA + rng.standard_normal(dA.size) * np.sqrt(CdA)

            def fg(x):
                J, g = sur.misfit_grad(x, act, dj, CdA, self.poro_of(x), layA)
                return J + 0.5 * np.sum(((x - mj) / s0) ** 2), g + (x - mj) / s0 ** 2
            r = minimize(fg, x_init, jac=True, method="L-BFGS-B", bounds=[(self.lo, self.hi)] * mj.size,
                         options={"maxiter": int(h.get("max_iter", 20))})
            out.append(r.x)
            hist.append(float(r.fun))
            self.log(f"  {meth} member {j + 1}/{len(anchors)}: objective -> {r.fun:.4g} ({r.nit} L-BFGS-B iterations)")
        X = np.array(out)
        if meth == "ADJOINT":  # one MAP estimate; an ensemble around it for the forecast check
            X = X + (M0 - M0.mean(0)) * 0.3
        return X, hist

    def _score(self, tag, method, forward, param, d, Cd, A, F, D0, Gp, Gp_nvrs, M0, Mp, hist, wall, lay):
        sd = np.sqrt(Cd)

        def nrmse(G, m):
            return float(np.sqrt(np.mean(((G[:, m] - d[m]) / sd[m]) ** 2)))

        def cover(G, m):
            lo, hi = np.percentile(G[:, m], 10, 0), np.percentile(G[:, m], 90, 0)
            return float(np.mean((d[m] >= lo) & (d[m] <= hi)))
        truth = self.case.field.parent / "truth_perm.npy"
        perr = None
        if truth.exists():
            tk = ps.to_m(np.load(truth))
            perr = {"prior": float(np.sqrt(np.mean((M0.mean(0) - tk) ** 2))),
                    "posterior": float(np.sqrt(np.mean((Mp.mean(0) - tk) ** 2)))}
        res = {"method": method, "forward": forward, "parameterisation": param, "members": int(len(Mp)),
               "wall_s": round(wall, 1), "misfit_history": [float(x) for x in hist],
               "assim_nrmse": {"prior": nrmse(D0, A), "posterior": nrmse(Gp_nvrs, A)},
               "heldback_nrmse": {"prior": nrmse(D0, F), "posterior": nrmse(Gp_nvrs, F)},
               "heldback_p10p90_coverage": {"prior": cover(D0, F), "posterior": cover(Gp_nvrs, F)},
               "logk_rmse_vs_truth": perr}
        if Gp is not Gp_nvrs:
            res["surrogate_vs_nvrs_nrmse"] = float(np.sqrt(np.mean(((Gp - Gp_nvrs) / sd) ** 2)))
        self.log(f"  [{tag}] assimilated window NRMSE {res['assim_nrmse']['prior']:.2f} -> {res['assim_nrmse']['posterior']:.2f};"
                 f" held-back history ({self.t_assim:g}-{self.t_hist:g} d) NRMSE {res['heldback_nrmse']['prior']:.2f} -> "
                 f"{res['heldback_nrmse']['posterior']:.2f}, P10-P90 coverage {res['heldback_p10p90_coverage']['posterior']:.2f}"
                 + (f"; ln k RMSE vs truth {perr['prior']:.2f} -> {perr['posterior']:.2f}" if perr else "") + f"; {wall:.0f}s")
        return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(paths.ROOT / "config" / "small3p.yaml"))
    ap.add_argument("--stages", default="truth,prior,hm,optimise,report")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    st = Study(load_cfg(a.config), Path(a.out) if a.out else None)
    stages = a.stages.split(",")
    if "truth" in stages:
        st.stage_truth()
    if "prior" in stages:
        st.stage_prior()
    if "surrogate" in stages:
        st.stage_surrogate(yes(st.c["history_matching"].get("retrain_surrogate", "No")))
    if "surrogate_test" in stages:
        from resopt.study_active import stage_surrogate_test
        stage_surrogate_test(st)
    if "surrogate_al" in stages:
        from resopt.study_active import score_baseline, stage_surrogate_al
        if st.surrogate_path("passive").exists():
            score_baseline(st)
        stage_surrogate_al(st)
    if "hm" in stages:
        st.stage_hm()
    for fw in ("nvrs", "surrogate"):  # history matching with every method of the sweep list
        if f"hm_sweep_{fw}" in stages:
            for method, forward, param in st.c["history_matching"].get("sweep", []):
                tag = f"hm_{forward.lower()}_{method}_{param}"
                if forward.lower() != fw or tag in st.state.get("hm", {}):
                    continue
                try:
                    st.stage_hm(method=method, forward=forward.lower(), param=param, tag=tag)
                except Exception as e:  # noqa: BLE001 -- one failed method must not stop the sweep
                    import traceback
                    st.log(f"hm sweep: {tag} FAILED: {e}")
                    traceback.print_exc()
    if "optimise" in stages:
        from resopt.study_optimise import stage_optimise
        stage_optimise(st)
    if "report" in stages:
        from resopt.study_report import stage_report
        stage_report(st)


if __name__ == "__main__":
    main()
