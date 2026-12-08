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

"""The trained autoregressive surrogate as a forward model, in place of NVRS-CUDA.

Two uses, both from one template run (an NVRS OUTDIR of the same deck, which gives
the grid, the initial state and the well layout):

* history matching:  ``hm_data(perm, poro)`` rolls the surrogate out with a member's
  rock and returns the data vector [field oil, water, gas production per interval],
  the same layout ``observed()`` returns for a simulated run;
* optimisation:      ``__call__(plan)`` returns a field ``Profile`` for a well plan
  (new producer/injector locations and injection rates), as ``NVRSForward`` does.

Controls the surrogate understands are rates: injectors take the plan's rate, and
producers a constant liquid rate (``producer_rate``), split into oil, water and gas
by the surrogate's well head.  This differs from the BHP-controlled producers of the
NVRS forward, so rank candidates with the surrogate and confirm the best with NVRS.
"""

from __future__ import annotations

import contextlib
import copy
import os
from pathlib import Path

import numpy as np
from resopt import permspace as ps  # m <-> k: ln k or k / maxK
import torch

from .dataset import bhp_limits, control_map, ctl_from_rates, load_run, scaled
from .infer import load
from .model import initial_state, substeps
from .train import head_physical, well_features


def natural_to_zxy(a, nx, ny, nz):
    """ECLIPSE natural order (i fastest) -> (Z, X, Y)."""
    return np.asarray(a, np.float32).reshape(nz, ny, nx).transpose(0, 2, 1)


class ARSurrogate:
    rate_only = False  # the Peaceman head predicts delivered rates and BHP (WBHP)

    def __init__(self, model: str | Path, template_out: str | Path, deck: str | Path, device=None,
                 producer_rate: float = 1650.0, kv_kh: float = 0.1, t_end: float | None = None):
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.net, self.head, self.s, self.dt_max = load(model, self.dev)
        self.rate_only = getattr(self.head, "n_out", 3) < 4  # a 4-output Peaceman head gives WBHP too
        self.run = load_run(Path(template_out), Path(deck))
        if t_end is not None:  # the template's history only (its schedule after t_end is not the field's)
            r = self.run
            n = int(np.searchsorted(r.t, t_end + 1e-6, side="right")) - 1
            r.t, r.state, r.controls = r.t[:n + 1], r.state[:n + 1], r.controls[:n]
            r.rates = {w: v[:n] for w, v in r.rates.items()}
            r.bhp = {w: v[:n] for w, v in (r.bhp or {}).items()}
            r.ctl = (r.ctl or [])[:n]
        self.producer_rate, self.kv_kh = producer_rate, kv_kh
        g = self.run.grid
        self.shape = (g.nx, g.ny, g.nz)

    # ------------------------------------------------------------------ rollout
    def _roll(self, run, st, q_scaled, times):
        """Differentiable rollout: per-interval well outputs (n, n_wells, 4: oil, water, gas,
        BHP) as a tensor, physical units."""
        u, _ = scaled(run, self.s)
        m = st[:, -1:]
        v = initial_state(self.net, st, torch.tensor(u[:1], device=self.dev))  # t = 0 from the rock
        qt = torch.tensor(q_scaled, device=self.dev)
        out = []
        for k in range(len(times) - 1):
            kq = min(k, len(qt) - 1)
            for h in substeps(float(times[k + 1] - times[k]), self.dt_max, t0=times[k]):
                v = self.net.step(st, v, qt[kq:kq + 1], torch.tensor([h], device=self.dev), m)
            out.append(well_features(v[0], st[0], run.wells, qt[kq], self.s, float(times[k + 1]),
                                     float(times[k + 1] - times[k]), pm=self.head.pm))
        # the well model over the whole schedule at once (Norne's 1D FNO is sequence to sequence)
        return head_physical(self.head, torch.stack(out), self.s)

    @torch.no_grad()
    def _rollout(self, run, q_scaled, times):
        st = torch.tensor(run.static, device=self.dev)[None]
        return self._roll(run, st, q_scaled, times).cpu().numpy()

    def _with_rock(self, perm=None, poro=None):
        r = copy.copy(self.run)
        r.static = self.run.static.copy()
        act = r.static[-1] > 0
        nx, ny, nz = self.shape
        if perm is not None:
            k = natural_to_zxy(perm, nx, ny, nz)
            r.static[0] = np.where(act, np.log10(np.maximum(k, 1e-3)), r.static[0])
            r.static[1] = np.where(act, np.log10(np.maximum(self.kv_kh * k, 1e-3)), r.static[1])
        if poro is not None:
            r.static[2] = np.where(act, natural_to_zxy(poro, nx, ny, nz), r.static[2])
        return r

    @staticmethod
    def _field(rates, inj_mask):
        """(n, nw, 3) well rates -> field oil, water, gas production and water injection."""
        prod = rates[:, ~inj_mask] if (~inj_mask).any() else np.zeros_like(rates[:, :1])
        inj = rates[:, inj_mask] if inj_mask.any() else np.zeros_like(rates[:, :1])
        return (np.clip(prod[..., 0], 0, None).sum(1), np.clip(prod[..., 2], 0, None).sum(1),
                np.clip(prod[..., 1], 0, None).sum(1), np.clip(inj[..., 1], 0, None).sum(1))

    # ------------------------------------------------------------------ history matching
    def _data_torch(self, R, lay):
        """Per-well data (resopt.hm.observations, rate rows) from rollout rates R (n, nw, 3:
        oil, water, gas per the surrogate head), interpolated to the layout's report times."""
        from resopt.hm.observations import rate_rows
        t_src = np.asarray(self.run.t[1:len(R) + 1], float)
        Wt = np.zeros((len(lay.times), len(t_src)), np.float32)
        for a_, tt in enumerate(lay.times):  # linear interpolation weights
            j = int(np.clip(np.searchsorted(t_src, tt), 1, len(t_src) - 1)) if len(t_src) > 1 else 0
            if len(t_src) == 1:
                Wt[a_, 0] = 1.0
                continue
            w = float(np.clip((tt - t_src[j - 1]) / max(t_src[j] - t_src[j - 1], 1e-9), 0, 1))
            Wt[a_, j - 1], Wt[a_, j] = 1 - w, w
        Wt = torch.tensor(Wt, device=R.device)
        names = [w for w, _ in self.run.wells]
        rows = []
        for q, w in (rate_rows(lay) if self.rate_only else lay).rows:
            if w not in names:
                rows.append(torch.zeros(len(lay.times), device=R.device))
                continue
            k = names.index(w)
            o, wa, g = (R[:, k, c].clamp(min=0) for c in range(3))
            b = R[:, k, 3] if R.shape[-1] > 3 else torch.zeros_like(o)
            # ratios floored at 1 stb/day: a shut-in or dried-up producer must not give a GOR of
            # 1e18 (which swamps the misfit and its gradient)
            s = {"WOPR": o, "WWPR": wa, "WGPR": g, "WWCT": wa / (o + wa).clamp(min=1.0),
                 "WGOR": g / o.clamp(min=1.0), "WBHP": b, "WWIR": wa, "WGIR": g}[q]
            rows.append(Wt @ s)
        return torch.cat(rows)

    def hm_data(self, perm, poro=None, lay=None) -> np.ndarray:
        """Per-well data in ``lay`` (rate rows); field oil, water, gas when no layout is given."""
        r = self._with_rock(perm, poro)
        _, q = scaled(r, self.s)
        if lay is not None:
            with torch.no_grad():
                st = torch.tensor(r.static, device=self.dev)[None]
                return self._data_torch(self._roll(r, st, q, r.t), lay).cpu().numpy()
        R = self._rollout(r, q, r.t)
        inj = np.array([self.run.inj[w] for w, _ in self.run.wells], bool)
        qo, qg, qw, _ = self._field(R, inj)
        return np.concatenate([qo, qw, qg])

    def inference_devices(self):
        """The GPUs an ensemble forward is spread over: RESOPT_INFER_GPUS (names, e.g. "Ada,A6000"),
        else this surrogate's own device alone (the user, 2026-12-06: inference on several GPUs)."""
        want = [w for w in os.environ.get("RESOPT_INFER_GPUS", "").replace(",", " ").split() if w]
        if not want or not torch.cuda.is_available():
            return [self.dev]
        names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        devs = []
        for w in want:
            i = next((i for i, n in enumerate(names) if w.lower() in n.lower()), None)
            if i is not None and torch.device(f"cuda:{i}") not in devs:
                devs.append(torch.device(f"cuda:{i}"))
        if self.dev in devs:  # this surrogate's own GPU first
            devs.remove(self.dev)
            devs.insert(0, self.dev)
        return devs or [self.dev]

    def _replica(self, dev):
        """The flow map and the well model on ``dev``: this surrogate's own, or copies (made once)."""
        if dev == self.dev:
            return self.net, self.head
        reps = self.__dict__.setdefault("_reps", {})
        if dev not in reps:
            import types

            def walk(o, seen, memo):
                """Every module and tensor reachable from o, registered or kept as a plain attribute
                (net.init_model, the initial-state model, and the FNO inside it): .to() alone misses
                the plain ones.  A forward patched as a closure over the original module (Norne's
                create_fno_model: fno.forward = new_forward) is rebuilt over the copy."""
                if id(o) in seen:
                    return
                seen.add(id(o))
                if isinstance(o, torch.nn.Module):
                    o.to(dev)  # in place: its registered parameters and buffers
                    for k, v in list(vars(o).items()):
                        if isinstance(v, types.FunctionType) and v.__closure__:
                            cells = []
                            for c in v.__closure__:
                                try:
                                    cells.append(types.CellType(memo.get(id(c.cell_contents), c.cell_contents)))
                                except ValueError:  # an empty cell
                                    cells.append(c)
                            o.__dict__[k] = types.FunctionType(v.__code__, v.__globals__, v.__name__,
                                                               v.__defaults__, tuple(cells))
                        elif isinstance(v, torch.Tensor) and v.device != dev:
                            o.__dict__[k] = v.to(dev)
                        else:
                            walk(v, seen, memo)
                elif isinstance(o, dict):
                    for v in o.values():
                        walk(v, seen, memo)
                elif isinstance(o, (list, tuple)):
                    for v in o:
                        walk(v, seen, memo)

            def moved(m):
                memo = {}
                c = copy.deepcopy(m, memo)  # memo: id(original) -> its copy
                walk(c, set(), memo)
                return c
            reps[dev] = (moved(self.net), moved(self.head))
        return reps[dev]

    @torch.no_grad()
    def hm_batch(self, perms, poros, lay, chunk: int = 64) -> np.ndarray:
        """``hm_data`` for many members: the flow map is stepped for ``chunk`` members at once
        (the controls are the template's, the same for every member), then the well model is
        applied per member over its whole schedule (well_features_seq, Norne's sequence form).
        With several inference GPUs (RESOPT_INFER_GPUS) the members are split evenly between
        them and the parts run at once, one thread per GPU; the output is in member order."""
        devs = self.inference_devices()
        n = len(perms)
        if len(devs) == 1 or n < 2 * len(devs):
            return self._hm_part(perms, poros, lay, chunk, self.dev)
        from concurrent.futures import ThreadPoolExecutor
        # Norne's strided sharding (Forward_model_ensemble): GPU r owns members r, r + W, r + 2W, ...;
        # the parts are put back in member order (Norne's _gather_strided).  One thread per GPU in
        # this process: torchrun's NCCL all_gather is not available on Windows
        W = len(devs)
        idx = [np.arange(r, n, W) for r in range(W)]
        perms, poros = np.asarray(perms), np.asarray(poros)
        for d in devs:
            self._replica(d)  # the copies made before the threads start
        with ThreadPoolExecutor(W) as ex:
            parts = [ex.submit(self._hm_part, perms[i], poros[i], lay, chunk, d) for d, i in zip(devs, idx)]
            res = [p.result() for p in parts]
        out = np.empty((n,) + res[0].shape[1:], res[0].dtype)
        for i, r_ in zip(idx, res):
            out[i] = r_
        return out

    @torch.no_grad()
    def _hm_part(self, perms, poros, lay, chunk, dev):
        """hm_batch on one GPU (no_grad and the current device are per thread: set here)."""
        from .train import well_features_batch, well_features_seq
        net, head = self._replica(dev)
        r0 = self.run
        _, q = scaled(r0, self.s)
        u0, _ = scaled(r0, self.s)
        times = r0.t
        out = []
        with torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext():
            qt = torch.tensor(q, device=dev)
            for a in range(0, len(perms), chunk):
                sts = np.stack([self._with_rock(k, p).static for k, p in zip(perms[a:a + chunk], poros[a:a + chunk])])
                st = torch.tensor(sts, device=dev)
                B = len(st)
                m = st[:, -1:]
                v = initial_state(net, st, torch.tensor(u0[:1], device=dev).expand(B, *u0.shape[1:]))
                S = []
                for k in range(len(times) - 1):
                    kq = min(k, len(qt) - 1)
                    qb = qt[kq:kq + 1].expand(B, *qt.shape[1:])
                    for h in substeps(float(times[k + 1] - times[k]), self.dt_max, t0=times[k]):
                        v = net.step(st, v, qb, torch.full((B,), h, device=dev), m)
                    S.append(v)
                S = torch.stack(S, 1)  # (B, T, 3, Z, X, Y)
                T = S.shape[1]
                qs = qt[[min(k, len(qt) - 1) for k in range(T)]]
                # the well-model input for the whole chunk in one pass (no Peaceman); per member otherwise
                pm = getattr(head, "pm", None)
                Fb = well_features_batch(S, st, r0.wells, qs, r0) if pm is None else None
                for b in range(B):
                    F = Fb[b] if Fb is not None else well_features_seq(S[b], st[b], r0.wells, qs, self.s, r0, pm)
                    out.append(self._data_torch(head_physical(head, F, self.s), lay).cpu().numpy())
        return np.array(out)

    def hm_data_torch(self, lnk, poro, lay):
        """Per-well data in ``lay`` from ln k and porosity given as torch tensors (natural order,
        full grid; ``poro`` None keeps the template's), differentiable: reverse mode through the
        rollout is the surrogate's adjoint (resopt.hm.nvrs_torch.SurrogateSim)."""
        nx, ny, nz = self.shape
        r = self.run
        _, q = scaled(r, self.s)
        st = torch.tensor(r.static, device=self.dev)
        a = st[-1] > 0
        k = ps.to_k(lnk.to(self.dev, torch.float32)).reshape(nz, ny, nx).permute(0, 2, 1)  # m -> k (ln k or k / maxK)
        s0 = torch.where(a, torch.log10(k.clamp(min=1e-3)), st[0])
        s1 = torch.where(a, torch.log10((self.kv_kh * k).clamp(min=1e-3)), st[1])
        s2 = st[2] if poro is None else torch.where(
            a, poro.to(self.dev, torch.float32).reshape(nz, ny, nx).permute(0, 2, 1), st[2])
        stt = torch.cat([s0[None], s1[None], s2[None], st[3:]])[None]
        pm = getattr(self.head, "pm", None)
        if pm is not None:
            pm.keep_graph = True  # the Peaceman features' NVRS estimate is computed under no_grad in training
        try:
            # no cuDNN in the differentiable rollout: its LSTM backward needs training mode (well models are eval)
            with torch.backends.cudnn.flags(enabled=False):
                return self._data_torch(self._roll(r, stt, q, r.t), lay)
        finally:
            if pm is not None:
                pm.keep_graph = False

    def observed(self, run=None) -> np.ndarray:
        """The same data vector from a simulated run's own well rates."""
        run = run or self.run
        R = np.stack([run.rates[w] for w, _ in run.wells], 1)
        inj = np.array([run.inj[w] for w, _ in run.wells], bool)
        qo, qg, qw, _ = self._field(R, inj)
        return np.concatenate([qo, qw, qg])

    def misfit_grad(self, logk_active, active, d_obs, Cd, poro=None, lay=None):
        """0.5 ||(data(k) - d_obs)/sd||^2 and its gradient with respect to ln k on the active
        cells (natural order mask ``active``), by reverse-mode differentiation of the rollout:
        the surrogate's adjoint."""
        nx, ny, nz = self.shape
        r = self._with_rock(None, poro)
        _, q = scaled(r, self.s)
        st = torch.tensor(r.static, device=self.dev)
        x = torch.tensor(np.asarray(logk_active, np.float32), device=self.dev, requires_grad=True)
        idx = torch.tensor(np.flatnonzero(active), device=self.dev)
        lnk = torch.zeros(nx * ny * nz, device=self.dev).index_put((idx,), x)
        k = ps.to_k(lnk).reshape(nz, ny, nx).permute(0, 2, 1)  # m -> k (ln k or k / maxK)
        a = st[-1] > 0
        s0 = torch.where(a, torch.log10(torch.clamp(k, min=1e-3)), st[0])
        s1 = torch.where(a, torch.log10(torch.clamp(self.kv_kh * k, min=1e-3)), st[1])
        stt = torch.cat([s0[None], s1[None], st[2:]])[None]
        # no cuDNN in the differentiable rollout: its LSTM backward needs training mode (well models are eval)
        with torch.backends.cudnn.flags(enabled=False):
            R = self._roll(r, stt, q, r.t)
        if lay is not None:
            data = self._data_torch(R, lay)
        else:
            inj = torch.tensor([bool(self.run.inj[w]) for w, _ in self.run.wells], device=self.dev)
            prod = R[:, ~inj]
            data = torch.cat([prod[..., 0].clamp(min=0).sum(1), prod[..., 1].clamp(min=0).sum(1),
                              prod[..., 2].clamp(min=0).sum(1)])
        d = torch.tensor(np.asarray(d_obs, np.float32), device=self.dev)
        w = torch.tensor(1.0 / np.asarray(Cd, np.float32), device=self.dev)
        J = 0.5 * torch.sum((data - d) ** 2 * w)
        J.backward()
        return float(J.detach()), x.grad.detach().cpu().numpy().astype(float)

    # ------------------------------------------------------------------ forecast from a restart
    @torch.no_grad()
    def forecast(self, hist_run, wells, rates, t0: float, t1: float, step: float, bhp=None):
        """Roll out from ``hist_run``'s last state (an NVRS run of a matched member, which
        also carries that member's rock) from ``t0`` to ``t1`` under new controls.

        ``wells``: [(name, i, j, kind)] -- every well open after t0, existing and new, at any
        IJK; ``rates``: {name: stb/day} -- a liquid-rate target for producers, a water rate
        for injectors.  Returns (times, rates (n, n_wells, 3: oil, water, gas), names, is_inj)."""
        r = copy.copy(hist_run)
        act = r.static[-1] > 0
        nz, nx, ny = act.shape
        times = np.arange(t0, t1 + 1e-6, step)
        if times[-1] < t1 - 1e-6:
            times = np.append(times, t1)
        wl, inj = [], {}
        kr = []
        for name, i, j, kind in wells:
            cells = [(k, i - 1, j - 1) for k in range(nz)
                     if 0 <= i - 1 < nx and 0 <= j - 1 < ny and act[k, i - 1, j - 1]]
            if not cells:
                continue
            wl.append((name, cells))
            inj[name] = kind == "INJ"
            kr.append((name, kind, float(rates.get(name, 0.0))))
        # rate TARGETS with BHP limits; the head gives what is delivered under them
        ctrl = control_map(wl, ctl_from_rates(kr, *(bhp or bhp_limits(hist_run))), act.shape)[None]
        r.wells, r.inj = wl, inj
        r.controls = np.repeat(ctrl, max(len(times) - 1, 1), 0)
        u, q = scaled(r, self.s)
        st = torch.tensor(r.static, device=self.dev)[None]
        m = st[:, -1:]
        v = torch.tensor(u[-1:], device=self.dev)
        qt = torch.tensor(q, device=self.dev)
        # The well model is Norne's 1D FNO over time, trained on whole schedules from t = 0: give it
        # the history too (features from the member's NVRS states under the history controls, the
        # new wells shut), then the forecast, and keep the forecast part.  Fed the forecast alone
        # it sees a sequence it was never trained on (wrong length, starting at t_hist).
        rh = copy.copy(hist_run)
        rh.wells, rh.inj = wl, inj
        uh, qh = scaled(rh, self.s)
        Uh, Qh = torch.tensor(uh, device=self.dev), torch.tensor(qh, device=self.dev)
        feats = [well_features(Uh[k + 1], st[0], wl, Qh[k], self.s, float(rh.t[k + 1]),
                               float(rh.t[k + 1] - rh.t[k]), pm=self.head.pm) for k in range(len(rh.t) - 1)]
        n_hist = len(feats)
        for k in range(len(times) - 1):
            for h in substeps(float(times[k + 1] - times[k]), self.dt_max, t0=times[k]):
                v = self.net.step(st, v, qt[k:k + 1], torch.tensor([h], device=self.dev), m)
            feats.append(well_features(v[0], st[0], wl, qt[k], self.s, float(times[k + 1]),
                                       float(times[k + 1] - times[k]), pm=self.head.pm))
        out = head_physical(self.head, torch.stack(feats), self.s)[n_hist:].cpu().numpy()  # whole schedule at once
        names = [w for w, _ in wl]
        return times[1:], out, names, np.array([inj[w] for w in names], bool)

    # ------------------------------------------------------------------ optimisation
    def __call__(self, plan, t_end: float = 3650.0, n_steps: int = 40, perm=None, poro=None):
        from resopt.optim.npv import Profile
        r = self._with_rock(perm, poro)
        act = r.static[-1] > 0
        nz, nx, ny = act.shape
        times = np.linspace(0.0, t_end, n_steps + 1)
        wells, inj, kr = [], {}, []
        for w in plan.wells:
            cells = [(k - 1, w.i - 1, w.j - 1) for k in range(w.k1, w.k2 + 1)
                     if 0 <= k - 1 < nz and 0 <= w.i - 1 < nx and 0 <= w.j - 1 < ny and act[k - 1, w.i - 1, w.j - 1]]
            if not cells:
                continue
            rate = w.rate if w.kind == "INJ" else self.producer_rate
            wells.append((w.name, cells))
            inj[w.name] = w.kind == "INJ"
            kr.append((w.name, w.kind, rate))
        ctrl = control_map(wells, ctl_from_rates(kr, *bhp_limits(self.run)), act.shape)[None]
        r.wells, r.inj, r.controls = wells, inj, np.repeat(ctrl, n_steps, 0)
        _, q = scaled(r, self.s)
        R = self._rollout(r, q, times)
        mask = np.array([inj[w] for w, _ in wells], bool)
        qo, qg, qw, qwi = self._field(R, mask)
        return Profile(times[1:], qo, qg, qw, qwi, plan.n_prod, plan.n_inj)


class ProxySurrogate(ARSurrogate):
    """The history-match forward model from a rock-and-controls rate proxy (resopt.generic_ar.
    rate_proxy): perm / poro and the history controls -> the producers' WOPR, WWPR, WGPR, WWCT
    (WGOR = WGPR / WOPR), no states.  It predicts no injector BHP, so it is rate-only: the match
    uses the producers' data (taken from the NVRS-CUDA truth run, as for every forward model)."""

    def __init__(self, model_path, proxy_dir, name, template_out, deck, device=None, t_end=None):
        super().__init__(model_path, template_out, deck, device=device, t_end=t_end)
        from .rate_proxy import load_proxy
        self.proxy, self.proxy_src = load_proxy(model_path, proxy_dir, name, self.dev)
        self.proxy_name = name
        self.rate_only = True

    @torch.no_grad()
    def _proxy_rates(self, r):
        from .rate_proxy import infer
        P = infer(self.proxy, r.static, r.wells, r.inj, r.ctl, r.t, device=self.dev)
        n = len(r.t) - 1
        R = np.zeros((n, len(r.wells), 3), np.float32)
        for k, (w, _) in enumerate(r.wells):
            if w in P:
                R[:, k] = P[w][:n, :3]
        return R

    def hm_data(self, perm, poro=None, lay=None) -> np.ndarray:
        r = self._with_rock(perm, poro)
        R = self._proxy_rates(r)
        if lay is not None:
            return self._data_torch(torch.tensor(R, device=self.dev), lay).cpu().numpy()
        inj = np.array([self.run.inj[w] for w, _ in self.run.wells], bool)
        qo, qg, qw, _ = self._field(R, inj)
        return np.concatenate([qo, qw, qg])

    def misfit_grad(self, *a, **k):
        raise NotImplementedError("the rate proxy forward is for the ensemble methods (no adjoint)")

    def hm_batch(self, perms, poros, lay) -> np.ndarray:
        """``hm_data`` for a whole ensemble in one batched pass of the proxy (rate_proxy.infer_batch)."""
        from .rate_proxy import infer_batch
        rs = [self._with_rock(k, p) for k, p in zip(perms, poros)]
        r0 = rs[0]
        P, names = infer_batch(self.proxy, np.stack([r.static for r in rs]), r0.wells, r0.inj, r0.ctl, r0.t,
                               device=self.dev)
        n = len(r0.t) - 1
        idx = [k for k, (w, _) in enumerate(r0.wells) if w in names]
        out = []
        for m in range(len(rs)):
            R = torch.zeros(n, len(r0.wells), 3, device=self.dev)
            R[:, idx] = P[m, :, :n, :3].transpose(0, 1)
            out.append(self._data_torch(R, lay))
        return torch.stack(out).cpu().numpy()

