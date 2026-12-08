# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Rock-and-controls rate proxy: an LSTM from perm / poro and the well controls straight to the
producers' WOPR, WWPR, WGPR and WWCT -- no pressure or saturation states.

Per producer (shared across wells, wells as the batch, time as the sequence):

  static  -- the rock seen by the well: log10 kh, log10 kv, porosity and depth at its completions;
             log10 kh and porosity averaged over the columns within 2, 5 and 10 cells; the mean
             log10 kh along the straight lines to the injectors (1 / distance weighted) and the
             distance to the nearest injector; the field means; the well's position;
  dynamic -- the well's control that step (open, on BHP, rate target, BHP limit), the field's
             producer and injector targets, the number of open producers, t / T and log dt.

Trained on the NVRS-CUDA runs the surrogate trains on (the prior runs but the last four), with
the last three of those for early stopping; tested on the last four (the surrogate's held-out
runs), beside the surrogate route (flow maps -> states -> the kept well model)."""
from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .dataset import load_run

logger = logging.getLogger("resopt.rate_proxy")
QTY = ("WOPR", "WWPR", "WGPR", "WWCT")  # GOR left out (user, 2026-12-04)
UNITS = ("stb/d", "stb/d", "Mscf/d", "-")
NQ = len(QTY)
STYLE = {"lstm": ("tab:orange", "-", "proxy LSTM (rock + controls)"),
         "fno1d": ("tab:blue", "-", "proxy 1D FNO (rock + controls)"),
         "ccr": ("tab:purple", "-", "proxy CCR (rock + controls)"),
         "xgboost": ("tab:green", "-", "proxy XGBoost (rock + controls)"),
         "lstm_ar": ("tab:brown", "-", "proxy LSTM, autoregressive (own previous rates)"),
         "ccr_ar": ("tab:pink", "-", "proxy CCR, autoregressive (own previous rates)"),
         "fno1d_ar": ("tab:cyan", "-", "proxy 1D FNO, autoregressive (causal, own previous rates)"),
         "states_fno1d": ("tab:red", "--", "surrogate states + 1D FNO well model"),
         "states_lstm": ("darkred", "--", "surrogate states + LSTM well model"),
         "states_ccr": ("magenta", "--", "surrogate states + CCR well model"),
         "surrogate": ("tab:red", "--", "surrogate states + well model")}
MIN_RATE = 20.0  # stb/d: the water cut is scored only above this liquid rate


def _injectors(run):
    return [(w, c) for w, c in run.wells if run.inj.get(w)]


def static_features(run, cells, inj_xy):
    """The rock around one producer: (17,) float32."""
    kh, kv, phi, dep, act = run.static[:5]
    zz, xx, yy = (np.array(v) for v in zip(*cells))
    nz, nx, ny = act.shape
    x0, y0 = float(xx.mean()), float(yy.mean())
    f = [kh[zz, xx, yy].mean(), kv[zz, xx, yy].mean(), phi[zz, xx, yy].mean(), dep[zz, xx, yy].mean(),
         len(cells) / nz]
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    for r in (2, 5, 10):
        m = ((np.abs(X - x0) <= r) & (np.abs(Y - y0) <= r))[None] & (act > 0)
        f += [kh[m].mean() if m.any() else 0.0, phi[m].mean() if m.any() else 0.0]
    line, wsum, dmin = 0.0, 0.0, 1e9
    for xi, yi in inj_xy:
        d = math.hypot(xi - x0, yi - y0)
        dmin = min(dmin, d)
        s = np.linspace(0.0, 1.0, 24)
        px = np.clip(np.rint(x0 + s * (xi - x0)).astype(int), 0, nx - 1)
        py = np.clip(np.rint(y0 + s * (yi - y0)).astype(int), 0, ny - 1)
        col = kh[:, px, py]
        a_ = act[:, px, py] > 0
        v = col[a_].mean() if a_.any() else 0.0
        line += v / max(d, 1.0)
        wsum += 1.0 / max(d, 1.0)
    f += [line / wsum if wsum else 0.0, (dmin if dmin < 1e9 else 0.0) / max(nx, ny)]
    f += [kh[act > 0].mean(), phi[act > 0].mean(), x0 / nx, y0 / ny]
    return np.asarray(f, np.float32)


T_REF = 3650.0  # days: time is t / T_REF (fixed, so a schedule can run past the training horizon)


def dynamic_features(run, well, T):
    """The control schedule seen by one producer, per report step k (the interval t_k -> t_k+1):
    the well's control (open, on BHP, rate target, BHP limit), the field's producer and injector
    targets, open producers, t_k+1 / T_REF, log10 dt, the injectors' BHP limit, first-step flag,
    log10 t_k+1, and the cumulative producer and injector targets so far (target x dt): (T, 14)."""
    out = np.zeros((T, 14), np.float32)
    cum_p = cum_i = 0.0
    for k in range(T):
        c = run.ctl[k] if run.ctl else {}
        w = c.get(well)
        prod = [v for v in c.values() if v.kind == "PROD" and v.open]
        inj = [v for v in c.values() if v.kind == "INJ" and v.open]
        dt = max(float(run.t[k + 1] - run.t[k]), 1e-3)
        if w is not None and w.open:
            out[k, :4] = (1.0, 1.0 if w.mode == "BHP" else 0.0, 0.0 if w.mode == "BHP" else float(w.target) / 1000.0,
                          float(w.bhp) / 1000.0)
        out[k, 4:10] = (sum(float(v.target) for v in prod if v.mode != "BHP") / 1000.0,
                      sum(float(v.target) for v in inj if v.mode != "BHP") / 1000.0,
                      len(prod), float(run.t[k + 1]) / T_REF, math.log10(dt),
                      float(np.mean([v.bhp for v in inj])) / 1000.0 if inj else 0.0)
        # early time: the first step (depletion from the initial pressure) and log t
        cum_p += out[k, 4] * dt / 1000.0
        cum_i += out[k, 5] * dt / 1000.0
        out[k, 10:] = (1.0 if k == 0 else 0.0, math.log10(max(float(run.t[k + 1]), 1.0)), cum_p, cum_i)
    return out


def targets(run, well, T):
    """(T, 4) WOPR, WWPR, WGPR, WWCT and (T, 4) mask (open; WCT needs at least MIN_RATE stb/d of liquid)."""
    r = np.maximum(np.asarray(run.rates[well], np.float64)[:T], 0.0)
    o, w, g = r[:, 0], r[:, 1], r[:, 2]
    liq = o + w
    wct = np.where(liq > 1e-3, w / np.maximum(liq, 1e-9), 0.0)
    Y = np.stack([o, w, g, wct], 1).astype(np.float32)
    on = np.array([1.0 if (run.ctl and run.ctl[k].get(well) is not None and run.ctl[k][well].open) else 0.0
                   for k in range(T)], np.float32)
    M = np.repeat(on[:, None], NQ, 1)
    M[:, 3] *= (liq > MIN_RATE)
    return Y, M


def run_samples(run):
    """Per producer: (static (17,), dynamic (T, 14), Y (T, 4), M (T, 4), name)."""
    T = len(run.t) - 1
    inj_xy = [(float(np.mean([c[1] for c in cs])), float(np.mean([c[2] for c in cs]))) for _, cs in _injectors(run) if cs]
    out = []
    for w, cells in run.wells:
        if run.inj.get(w) or not cells:
            continue
        Y, M = targets(run, w, T)
        out.append((static_features(run, cells, inj_xy), dynamic_features(run, w, T), Y, M, w))
    return out


class RateProxy(nn.Module):
    """Sequence model over time, wells as the batch: [static, dynamic] per step -> WOPR, WWPR,
    WGPR, WWCT.  backbone lstm (2-layer LSTM) or fno1d (Norne's 1D FNO over the time axis).

    ar (LSTM only): autoregressive in its outputs -- the previous step's predicted rates are an
    input of the next step (zero before the first), and training unrolls the model on its own
    predictions (back-propagation through the whole rollout), as the surrogate's flow map."""

    def __init__(self, n_static, n_dyn, width=128, layers=2, n_out=NQ, backbone="lstm", fno_modes=16, ar=False):
        super().__init__()
        self.backbone, self.ar = backbone, bool(ar)
        self.enc = nn.Sequential(nn.Linear(n_static, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        if backbone == "fno1d":
            from .model import norne_fno_model
            dev_ = "cuda" if torch.cuda.is_available() else "cpu"
            self.fno = norne_fno_model()(input_dim=64 + n_dyn + (n_out if self.ar else 0), steppi=1, output_shape=width, device=dev_,
                                         decoder_layers=1, decoder_layer_size=256, dimension=1,
                                         latent_channels=32, num_fno_layers=5, padding=20, num_fno_modes=fno_modes)
        else:
            self.lstm = nn.LSTM(64 + n_dyn + (n_out if self.ar else 0), width, num_layers=layers, batch_first=True,
                                dropout=0.1)
        self.dec = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, n_out))
        for n_, v_ in (("xs_mu", n_static), ("xs_sd", n_static), ("xd_mu", n_dyn), ("xd_sd", n_dyn), ("y_sc", n_out)):
            self.register_buffer(n_, torch.zeros(v_) if n_.endswith("mu") else torch.ones(v_))

    def _act(self, y):
        return torch.cat([nn.functional.softplus(y[..., :3]), torch.sigmoid(y[..., 3:4])], -1) * self.y_sc

    def step(self, h, xd_k, prev, state):
        """One interval of the LSTM: h (B, 64) encoded rock, xd_k (B, n_dyn) raw, prev (B, 4)
        physical (the previous predicted rates, ar only) -> (y (B, 4) physical, state)."""
        z = [h, (xd_k - self.xd_mu) / self.xd_sd] + ([prev / self.y_sc] if self.ar else [])
        o, state = self.lstm(torch.cat(z, -1)[:, None], state)
        return self._act(self.dec(o[:, 0])), state

    def forward(self, xs, xd):
        """xs (B, n_static), xd (B, T, n_dyn) raw -> (B, T, 4) in physical units (rates >= 0)."""
        h = self.enc((xs - self.xs_mu) / self.xs_sd)
        if self.ar and self.backbone == "fno1d":
            # causal: step k sees steps 0..k (rock, controls) and its own predictions for 0..k-1;
            # a short prefix is extended by repeating its last step so the spectral layers fit
            z = torch.cat([h[:, None].expand(-1, xd.shape[1], -1), (xd - self.xd_mu) / self.xd_sd], -1)
            B, T = xd.shape[:2]
            prevs, ys = [torch.zeros(B, self.y_sc.numel(), device=xs.device)], []  # prevs[k] = output of k-1
            for k in range(T):
                zin = torch.cat([z[:, :k + 1], torch.stack(prevs, 1)], -1)
                if zin.shape[1] < 12:
                    zin = torch.cat([zin, zin[:, -1:].expand(-1, 12 - zin.shape[1], -1)], 1)
                y = self._act(self.dec(self.fno(zin.permute(0, 2, 1)).permute(0, 2, 1)[:, k]))
                ys.append(y)
                prevs.append(y / self.y_sc)
            return torch.stack(ys, 1)
        if self.ar:  # unrolled on its own predictions
            prev, state, ys = torch.zeros(xs.shape[0], self.y_sc.numel(), device=xs.device), None, []
            for k in range(xd.shape[1]):
                prev, state = self.step(h, xd[:, k], prev, state)
                ys.append(prev)
            return torch.stack(ys, 1)
        z = torch.cat([h[:, None].expand(-1, xd.shape[1], -1), (xd - self.xd_mu) / self.xd_sd], -1)
        if self.backbone == "fno1d":
            y = self.dec(self.fno(z.permute(0, 2, 1)).permute(0, 2, 1))
        else:
            y = self.dec(self.lstm(z)[0])
        return self._act(y)


class CCRSeq(nn.Module):
    """CCR (CCRHead: k-means, MLP classifier, polynomial experts, soft inference) made
    autoregressive: each step's row is [rock, controls of the step, the previous step's predicted
    rates].  Fitted at the start on the NVRS previous rates (teacher forcing), then refined by
    unrolling on its own predictions (back-propagation through the rollout)."""

    def __init__(self, n_static, n_dyn, n_out=NQ, deg=3, n_clusters=8, device=None):
        super().__init__()
        from .model import CCRHead
        self.backbone, self.ar = "ccr_ar", True
        self.h = CCRHead(n_static + n_dyn + n_out, n_out, n_clusters=n_clusters, deg=deg, device=device, soft=True)
        self.register_buffer("y_sc", torch.ones(n_out, device=device))

    def _x(self, xs, xd_k, prev):
        return torch.cat([xs, xd_k, prev], -1)

    def teacher_rows(self, xs, xd, Y, M):
        """Rows with the NVRS previous rates (zero before the first step): X (N, F), Y (N, 4)."""
        prev = torch.cat([torch.zeros_like(Y[:, :1]), Y[:, :-1]], 1)
        X = torch.cat([xs[:, None].expand(-1, xd.shape[1], -1), xd, prev], -1)
        on = M[..., 0] > 0
        return X[on], Y[on]

    @torch.no_grad()
    def fit(self, xs, xd, Y, M):
        sc = torch.stack([torch.quantile(Y[..., q][M[..., q] > 0], 0.95) for q in range(Y.shape[-1])]).clamp(min=1e-3)
        sc[3] = 1.0
        self.y_sc.copy_(sc)
        X, Yr = self.teacher_rows(xs, xd, Y, M)
        k = self.h.fit(X, Yr)
        with torch.enable_grad():
            acc = self.h.fit_classifier(X, Yr)
        return k, acc

    def ce(self, xs, xd, Y, M):
        X, Yr = self.teacher_rows(xs, xd, Y, M)
        return self.h.ce(X, Yr, torch.ones_like(Yr[:, :1]))

    def step(self, xs, xd_k, prev):
        y = self.h(self._x(xs, xd_k, prev))
        return torch.cat([y[..., :3].clamp(min=0.0), y[..., 3:4].clamp(0.0, 1.0)], -1)

    def forward(self, xs, xd):
        prev, ys = torch.zeros(xs.shape[0], self.y_sc.numel(), device=xs.device), []
        for k in range(xd.shape[1]):
            prev = self.step(xs, xd[:, k], prev)
            ys.append(prev)
        return torch.stack(ys, 1)

    def arch(self):
        return {"n_feat": self.h.n_feat, "n_out": self.h.n_out, "deg": self.h.deg, "n_clusters": self.h.K}


@torch.no_grad()
def infer(model, static, wells, inj, ctls, times, device=None):
    """Rates from the rock and a control schedule alone -- no states, no simulator.

    static (5, Z, X, Y) as Run.static (log10 kh, log10 kv, phi, depth, active); wells
    [(name, [(z, x, y), ...])]; inj {name: bool}; ctls [{name: WellCtl}] per interval; times
    (n+1,) days, any dt and any horizon.  The LSTM proxy is stepped interval by interval,
    carrying its (h, c) state -- autoregressive in its memory -- and the 1D FNO takes the whole
    schedule at once.  Returns {producer: (n, 4) WOPR, WWPR, WGPR, WWCT}."""
    from types import SimpleNamespace
    dev = device or next(model.parameters()).device
    run = SimpleNamespace(static=static, wells=wells, inj=inj, ctl=ctls, t=np.asarray(times, float))
    n = len(times) - 1
    inj_xy = [(float(np.mean([c[1] for c in cs])), float(np.mean([c[2] for c in cs]))) for _, cs in _injectors(run) if cs]
    prods = [(w, c) for w, c in wells if not inj.get(w) and c]
    xs = torch.tensor(np.stack([static_features(run, c, inj_xy) for _, c in prods]), device=dev)
    xd = torch.tensor(np.stack([dynamic_features(run, w, n) for w, _ in prods]), device=dev)
    model.eval()
    if model.backbone == "lstm":
        h = model.enc((xs - model.xs_mu) / model.xs_sd)
        prev, state, outs = torch.zeros(len(prods), NQ, device=dev), None, []
        for k in range(n):  # one interval at a time: the next dt / control can be decided on the fly
            prev, state = model.step(h, xd[:, k], prev, state)  # (ar: fed its own previous rates)
            outs.append(prev)
        P = torch.stack(outs, 1)
    elif model.backbone == "ccr":  # per-step rows [rock, controls of the step]
        X = torch.cat([xs[:, None].expand(-1, n, -1), xd], -1)
        P = model(X.reshape(-1, X.shape[-1])).reshape(len(prods), n, -1)
        P = torch.cat([P[..., :3].clamp(min=0.0), P[..., 3:4].clamp(0.0, 1.0)], -1)
    elif model.backbone == "ccr_ar":
        prev, outs = torch.zeros(len(prods), NQ, device=dev), []
        for k in range(n):
            prev = model.step(xs, xd[:, k], prev)
            outs.append(prev)
        P = torch.stack(outs, 1)
    else:
        P = model(xs, xd)
    P = P.cpu().numpy()
    return {w: P[i] for i, (w, _) in enumerate(prods)}


@torch.no_grad()
def infer_batch(model, statics, wells, inj, ctls, times, device=None, chunk=256):
    """``infer`` for many rocks under one control schedule (an ensemble): every member's producers
    go through the model in one batch.  statics (M, 5, Z, X, Y).  Returns (M, n_prod, n, 4) and
    the producer names."""
    from types import SimpleNamespace
    dev = device or next(model.parameters()).device
    run = SimpleNamespace(static=statics[0], wells=wells, inj=inj, ctl=ctls, t=np.asarray(times, float))
    n = len(times) - 1
    inj_xy = [(float(np.mean([c[1] for c in cs])), float(np.mean([c[2] for c in cs]))) for _, cs in _injectors(run) if cs]
    prods = [(w, c) for w, c in wells if not inj.get(w) and c]
    W = len(prods)
    xd1 = np.stack([dynamic_features(run, w, n) for w, _ in prods])  # (W, n, 14): the same controls for all
    model.eval()
    out = []
    for a0 in range(0, len(statics), chunk):
        S = statics[a0:a0 + chunk]
        xs = torch.tensor(np.stack([static_features(SimpleNamespace(static=st_), c, inj_xy) for st_ in S
                                    for _, c in prods]), device=dev)
        B = len(xs)
        xd = torch.tensor(np.tile(xd1, (len(S), 1, 1)), device=dev)
        if model.backbone == "lstm":
            h = model.enc((xs - model.xs_mu) / model.xs_sd)
            prev, state, outs = torch.zeros(B, NQ, device=dev), None, []
            for k in range(n):
                prev, state = model.step(h, xd[:, k], prev, state)
                outs.append(prev)
            P = torch.stack(outs, 1)
        elif model.backbone == "ccr":
            X = torch.cat([xs[:, None].expand(-1, n, -1), xd], -1)
            P = model(X.reshape(-1, X.shape[-1])).reshape(B, n, -1)
            P = torch.cat([P[..., :3].clamp(min=0.0), P[..., 3:4].clamp(0.0, 1.0)], -1)
        elif model.backbone == "ccr_ar":
            prev, outs = torch.zeros(B, NQ, device=dev), []
            for k in range(n):
                prev = model.step(xs, xd[:, k], prev)
                outs.append(prev)
            P = torch.stack(outs, 1)
        else:
            P = model(xs, xd)
        out.append(P.reshape(len(S), W, n, -1))
    return torch.cat(out), [w for w, _ in prods]


def load_proxy(surrogate_path, proxy_dir, name, dev):
    """A rock proxy by name (lstm, fno1d, ccr, lstm_ar, fno1d_ar, ccr_ar): from the surrogate
    checkpoint (trained jointly, train.py --rate-proxy on) or from proxy_dir/rate_proxy_<name>.pt
    (trained by this module).  Returns (model in eval mode, source)."""
    from .model import CCRHead
    ck = torch.load(surrogate_path, map_location="cpu", weights_only=False).get("rate_proxy") or {}
    if name in ck.get("state", {}):
        sd, ns, nd, src = ck["state"][name], ck["n_static"], ck["n_dyn"], "the surrogate checkpoint (joint training)"
        arch = ck.get(f"{name}_arch")
    else:
        f = torch.load(Path(proxy_dir) / f"rate_proxy_{name}.pt", map_location="cpu", weights_only=False)
        sd, ns, nd, src, arch = f["state"], f.get("n_static"), f.get("n_dyn"), "rate_proxy.py (standalone)", f.get("arch")
    if name == "ccr":
        m = CCRHead(arch["n_feat"], arch["n_out"], n_clusters=arch["n_clusters"], deg=arch["deg"], device=dev, soft=True)
    elif name == "ccr_ar":
        m = CCRSeq(ns or arch["n_feat"] - NQ - 14, nd or 14, deg=arch["deg"], n_clusters=arch["n_clusters"], device=dev)
    else:
        m = RateProxy(ns, nd, backbone=name.replace("_ar", ""), ar=name.endswith("_ar"))
    m.load_state_dict(sd)
    return m.to(dev).eval(), src


def _stack(samples, dev):
    T = max(s[1].shape[0] for s in samples)
    B = len(samples)
    xs = torch.tensor(np.stack([s[0] for s in samples]), device=dev)
    xd = torch.zeros(B, T, samples[0][1].shape[1], device=dev)
    Y = torch.zeros(B, T, NQ, device=dev)
    M = torch.zeros(B, T, NQ, device=dev)
    for i, s in enumerate(samples):
        n = s[1].shape[0]
        xd[i, :n] = torch.tensor(s[1], device=dev)
        Y[i, :n] = torch.tensor(s[2], device=dev)
        M[i, :n] = torch.tensor(s[3], device=dev)
    return xs, xd, Y, M


def _loss(model, xs, xd, Y, M):
    e = (model(xs, xd) - Y) / model.y_sc
    return ((e ** 2) * M).sum() / M.sum().clamp(min=1.0)


def train_proxy(train_s, val_s, dev, epochs=6000, lr=3e-3, patience=800, seed=0, backbone="lstm", ar=False):
    torch.manual_seed(seed)
    xs, xd, Y, M = _stack(train_s, dev)
    vxs, vxd, vY, vM = _stack(val_s, dev)
    model = RateProxy(xs.shape[1], xd.shape[2], backbone=backbone, ar=ar).to(dev)
    with torch.no_grad():
        model.xs_mu.copy_(xs.mean(0)); model.xs_sd.copy_(xs.std(0).clamp(min=1e-6))
        flat = xd.reshape(-1, xd.shape[-1])
        model.xd_mu.copy_(flat.mean(0)); model.xd_sd.copy_(flat.std(0).clamp(min=1e-6))
        sc = torch.stack([torch.quantile(Y[..., q][M[..., q] > 0], 0.95) if (M[..., q] > 0).any() else torch.tensor(1.0, device=dev)
                          for q in range(NQ)]).clamp(min=1e-3)
        sc[3] = 1.0
        model.y_sc.copy_(sc)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr * 0.02)
    best, best_sd, best_ep, hist = float("inf"), None, 0, []
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        l = _loss(model, xs, xd, Y, M)
        l.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step()
        if ep % 10 == 0 or ep == 1:
            model.eval()
            with torch.no_grad():
                v = float(_loss(model, vxs, vxd, vY, vM))
            hist.append((ep, float(l), v))
            if v < best - 1e-6:
                best, best_ep = v, ep
                best_sd = {k: t.detach().clone() for k, t in model.state_dict().items()}
            if ep % 500 == 0:
                logger.info(f"rate proxy {backbone} epoch {ep}: training loss {float(l):.4e}, early-stop loss {v:.4e} (best {best:.4e} at {best_ep})")
            if ep - best_ep > patience:
                logger.info(f"rate proxy {backbone}: early stop at epoch {ep} (best {best_ep})")
                break
    model.load_state_dict(best_sd)
    model.eval()
    return model, {"best_epoch": best_ep, "best_early_stop_loss": best, "history": hist}


def _rows(samples):
    """Per-step rows for the non-sequential models: X (N, n_static + n_dyn), Y (N, 4), M (N, 4)."""
    X, Y, M = [], [], []
    for xs, xd, y, m, _ in samples:
        X.append(np.c_[np.repeat(xs[None], len(xd), 0), xd]); Y.append(y); M.append(m)
    return np.concatenate(X).astype(np.float32), np.concatenate(Y), np.concatenate(M)


def _clip_out(P):
    P = P.copy()
    P[..., :3] = np.maximum(P[..., :3], 0.0)
    P[..., 3] = np.clip(P[..., 3], 0.0, 1.0)
    return P


def train_ccr(train_s, val_s, dev, deg=3, steps=3000, lr=1e-3, patience=300):
    """Etienam's CCR (resopt.generic_ar.model.CCRHead, soft inference) on the per-step rows:
    k-means on (x, y), MLP classifier, polynomial experts; then the soft mixture is refined by
    back-propagation, early-stopped on the held-out training runs."""
    from .model import CCRHead
    X, Y, M = _rows(train_s)
    vX, vY, vM = _rows(val_s)
    on = M[:, 0] > 0
    Xt, Yt = torch.tensor(X[on], device=dev), torch.tensor(Y[on], device=dev)
    vXt, vYt, vMt = (torch.tensor(a, device=dev) for a in (vX, vY, vM))
    h = CCRHead(X.shape[1], NQ, n_clusters=8, deg=deg, device=dev, soft=True)
    k_used = h.fit(Xt, Yt)
    acc = h.fit_classifier(Xt, Yt)
    sc = (h.y_hi - h.y_lo).clamp(min=1e-6)
    opt = torch.optim.Adam(h.parameters(), lr=lr)
    Mt = torch.ones_like(Yt)
    best, best_sd, best_i = float("inf"), None, 0
    for i in range(steps):
        h.train(); opt.zero_grad()
        l = (((h(Xt) - Yt) / sc) ** 2).mean() + h.ce(Xt, Yt, Mt[:, :1])
        l.backward(); opt.step()
        if i % 10 == 0:
            h.eval()
            with torch.no_grad():
                v = float(((((h(vXt) - vYt) / sc) ** 2) * vMt).sum() / vMt.sum().clamp(min=1.0))
            if v < best - 1e-7:
                best, best_i, best_sd = v, i, {k: t_.detach().clone() for k, t_ in h.state_dict().items()}
            if i - best_i > patience:
                break
    h.load_state_dict(best_sd); h.eval()
    logger.info(f"rate proxy ccr: {k_used} clusters per output, degree-{deg} experts ({h.P} terms), classifier "
                f"accuracy {acc:.3f}, best refinement step {best_i}, early-stop loss {best:.4e}")
    return h


def train_ccr_ar(train_s, val_s, dev, deg=3, steps=3000, lr=1e-3, patience=300):
    """CCRSeq: fitted on the NVRS previous rates, then refined on its own rollouts."""
    xs, xd, Y, M = _stack(train_s, dev)
    vxs, vxd, vY, vM = _stack(val_s, dev)
    m = CCRSeq(xs.shape[1], xd.shape[2], deg=deg, device=dev)
    k_used, acc = m.fit(xs, xd, Y, M)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    best, best_sd, best_i = float("inf"), None, 0
    for i in range(steps):
        m.train(); opt.zero_grad()
        l = _loss(m, xs, xd, Y, M) + m.ce(xs, xd, Y, M)
        l.backward(); opt.step()
        if i % 10 == 0:
            m.eval()
            with torch.no_grad():
                v = float(_loss(m, vxs, vxd, vY, vM))
            if v < best - 1e-7:
                best, best_i, best_sd = v, i, {k: t_.detach().clone() for k, t_ in m.state_dict().items()}
            if i - best_i > patience:
                break
    m.load_state_dict(best_sd); m.eval()
    logger.info(f"rate proxy ccr_ar: {k_used} clusters per output, degree-{deg} experts ({m.h.P} terms), teacher-forced "
                f"classifier accuracy {acc:.3f}, best rollout step {best_i}, early-stop loss {best:.4e}")
    return m


def train_xgb(train_s, val_s, dev):
    """XGBoost, one regressor per output, on the per-step rows (GPU when CUDA is there)."""
    import xgboost as xgb
    X, Y, M = _rows(train_s)
    vX, vY, vM = _rows(val_s)
    models = []
    for q in range(NQ):
        m, vm = M[:, q] > 0, vM[:, q] > 0
        r = xgb.XGBRegressor(n_estimators=2000, max_depth=6, learning_rate=0.03, subsample=0.8,
                             colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist",
                             device="cuda" if dev.type == "cuda" else "cpu", early_stopping_rounds=100)
        r.fit(X[m], Y[m, q], eval_set=[(vX[vm], vY[vm, q])], verbose=False)
        models.append(r)
        logger.info(f"rate proxy xgboost {QTY[q]}: best iteration {r.best_iteration}")
    return models


def _derived(r):
    """(T, W, >=3) oil, water, gas -> (T, W, 4) with the water cut."""
    o, w, g = r[..., 0], r[..., 1], r[..., 2]
    liq = o + w
    return np.stack([o, w, g, np.where(liq > 1e-3, w / np.maximum(liq, 1e-9), 0.0)], -1)
