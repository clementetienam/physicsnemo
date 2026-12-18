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

"""Train the generic autoregressive surrogate on any set of NVRS-CUDA runs.

    python -m generic_ar.train --runs RUN_DIR [RUN_DIR ...] --deck CASE.DATA --out model.pt
    python -m generic_ar.train --runs-glob "../nvrs_cuda_resopt/runs/forward/M*/OUTPUT" --deck ...

Loss per batch (all masked to active cells; no per-batch normalisation):
  L = L_pair                       one step, pairs (k, k+j), j = 1..J  (dt augmentation)
    + w_unroll * L_unroll          K-step rollout from the truth, with state noise
                                   N(0, noise_std^2) injected with probability noise_prob
                                   (the configured robustness the Norne trainer never applied)
    + w_semi   * L_semigroup       || G(u, a+b) - G(G(u, a), b) ||^2, split fraction in
                                   [0.05, 0.95]: steps down to 1/20 of any trained step
    + w_super  * L_superstep       || G(u, 2dt) - sg[G(G(u, dt), dt)] ||^2: steps twice the
                                   longest trained one, taught from the model's own
                                   (stop-gradient) two-step result -- no data needed
    + w_well   * L_well            well rates from the true state at completions
    + w_phys   * L_phys            black-oil residual (physics.py: the corrected Norne
                                   Black_oil_seq, deck PVT/relperm, TPFA, gravity) of one
                                   short step dt in [dt_phys_min, dt_phys_max] taken by the
                                   map from (a) labelled states and (b) unlabelled
                                   "virtual" inputs -- new rocks and new wells/rates
                                   (--virtual) rolled forward by the model itself, one
                                   step per batch.  No simulator output is needed for (b).

Time steps outside the training distribution:
  * shorter steps   -> the log-dt features and the wide semigroup split
  * longer steps    -> the super-step loss; at inference longer intervals are also
                       substepped to dt_max (model.substeps)
  * a later horizon -> ``--horizon-frac f`` trains on t <= f * T only; validation then
                       rolls out to T and reports the error inside and beyond the
                       trained horizon separately, and the rollout at dt/2 and dt/4
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.utils.checkpoint
# PhysicsNeMo launch machinery, as norne/src/train.py uses it
from physicsnemo.distributed import DistributedManager
from physicsnemo.launch.logging import LaunchLogger, PythonLogger
from physicsnemo.utils import StaticCaptureEvaluateNoGrad

from .dataset import N_CTRL, Scales, bhp_limits, control_map, ctl_from_rates, load_run, pairs, scale_controls, scaled
from . import model as _model
from .model import (HEAD_FEATS, HEAD_OUT, T_REF, CCRHead, FlowMap, InitialStateModel, WellHead, build_flowmap,
                    substeps, build_head, dt_features)


def setup_logging(log_file: str | None = None) -> None:
    """Norne's ``setup_logging`` (norne/src/train.py): INFO to the console (coloured when a
    terminal) and, plain, to ``log_file``.  Norne gets this from Hydra; resopt has no Hydra,
    so without it PythonLogger and LaunchLogger output would be dropped.  Configured on
    the root logger so the "train" / "validation" LaunchLogger namespaces are included."""
    import logging
    import sys
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    fmt = " %(asctime)s - %(levelname)s - %(message)s"
    if log_file:
        fh = logging.FileHandler(filename=log_file, mode="w", encoding="utf-8")
        fh.setFormatter(logging.Formatter(fmt))
        root.addHandler(fh)

    class _ColorFormatter(logging.Formatter):
        COLORS = {logging.DEBUG: "\033[0;36m", logging.INFO: "\033[0;32m", logging.WARNING: "\033[1;33m",
                  logging.ERROR: "\033[0;31m", logging.CRITICAL: "\033[1;31m"}
        RESET = "\033[0m"

        def format(self, record):
            msg = super().format(record)
            if sys.stdout.isatty():
                return f"{self.COLORS.get(record.levelno, '')}{msg}{self.RESET}"
            return msg
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(_ColorFormatter(fmt))
    root.addHandler(ch)


def extra_loss(ytrue, y_hat, weight=1.0, gradient=True):
    """Norne's relative H^1 loss (norne/src/forward/gradients_extract.py): per-sample
    ||error|| / ||ytrue|| plus the same for the x, y, z finite differences.  Tensors
    (B, T, nz, nx, ny).  The gradient term is for the saturation fronts (hyperbolic);
    gradient=False keeps only the relative L^2 term, for the smooth pressure (elliptic)."""
    error = ytrue - y_hat

    def rel(num, den):
        return torch.linalg.vector_norm(num, ord=2, dim=(1, 2, 3, 4)) / (
            torch.linalg.vector_norm(den, ord=2, dim=(1, 2, 3, 4)) + 1e-6)
    term1 = rel(error, ytrue)
    if not gradient:
        return weight * term1.mean()
    term2 = (rel((ytrue[:, :, :, 1:] - ytrue[:, :, :, :-1]) - (y_hat[:, :, :, 1:] - y_hat[:, :, :, :-1]),
                 ytrue[:, :, :, 1:] - ytrue[:, :, :, :-1])
             + rel((ytrue[..., 1:] - ytrue[..., :-1]) - (y_hat[..., 1:] - y_hat[..., :-1]),
                   ytrue[..., 1:] - ytrue[..., :-1])
             + rel((ytrue[:, :, 1:] - ytrue[:, :, :-1]) - (y_hat[:, :, 1:] - y_hat[:, :, :-1]),
                   ytrue[:, :, 1:] - ytrue[:, :, :-1])) / 3
    return weight * (term1 + term2).mean()


def loss_func(x, y, lambda_weighting, p=2.0):
    """Norne's ``loss_func``: lambda * sum(|pred - target|^p) (PhysicsNeMo Sym PointwiseLossNorm)."""
    return lambda_weighting * (x - y).abs().pow(p).sum()


def combined_loss(ytrue, y_hat, weight, n_cells, alpha=1.0, beta=1.0, p=2.0, gradient=True):
    """Norne's ``combined_loss``: weight * (alpha * relative H^1 + beta * mean L^p).
    gradient=False (pressure, elliptic): relative L^2 + mean L^p, no H^1 gradient term."""
    sobolev_term = extra_loss(ytrue, y_hat, weight=1.0, gradient=gradient)
    lp_term = (y_hat - ytrue).abs().pow(p).sum() / n_cells
    return weight * (alpha * sobolev_term + beta * lp_term)


# Norne's cfg.loss.weights (conf/DECK_CONFIG.yaml): pressure 2, water_sat 2, oil_sat 1, gas_sat 2
NORNE_W = {"pressure": 2.0, "water": 2.0, "oil": 1.0, "gas": 2.0}
ONE_W = {k_: 1.0 for k_ in NORNE_W}  # raw field losses (the weights applied outside: learned or fixed)


SG_MIN = 1e-4  # free gas present (NVRS Sg above this)


def gas_loss(sg_pred, sg_true, mask, weight, n_cells):
    """Gas with a gas mask: free gas exists in few cells, so a loss over the whole grid is
    mostly the relative norm of an empty field.  (1) Norne's combined_loss on the gas
    cells only (Sg_true > SG_MIN), its L^2 mean over those cells; (2) everywhere else the
    predicted Sg is pushed to 0.  A step with no gas gives (1) = 0 exactly."""
    gm = (sg_true > SG_MIN).float() * mask
    n_gas = gm.sum().clamp(min=1.0)
    on_gas = combined_loss(sg_true * gm, sg_pred * gm, weight, n_gas)
    off = (1.0 - gm) * mask
    to_zero = weight * ((sg_pred * off) ** 2).sum() / n_cells
    return on_gas + to_zero


PRESSURE_NORM = ["anomaly"]  # set from --pressure-norm
# --well-model both: per well model, its data loss and its Peaceman-consistency loss
WELL_TERMS = ("fno1d", "fno1d_pc", "lstm", "lstm_pc", "ccr")


def layer_saturation_losses(v, target, mask, floors=(0.02, 0.02)):
    """In-layer saturation structure, as layer_pressure_losses, for Sw and Sg separately: the
    anomaly about the layer mean and the x / y differences of the surrogate against NVRS, each
    divided by NVRS's in-layer spread of that saturation (floored at floors[0] for Sw, floors[1]
    for Sg).  A 0.002 Sg floor (to reach the thin gas of the deep layers) made the Sg terms ~70x
    the others at the start and set the flow map back 2-7x at epoch 10 (mps12), so both are 0.02;
    Sw and Sg keep their own learned weights.
    v, target (B, 3, Z, X, Y) scaled; mask (1|B, 1, Z, X, Y).
    Returns (Sw anomaly, Sw gradient, Sg anomaly, Sg gradient)."""
    m = mask[:, 0].expand(v.shape[0], -1, -1, -1)
    cnt = m.sum((-2, -1)).clamp(min=1.0)
    mx = m[..., 1:, :] * m[..., :-1, :]
    my = m[..., :, 1:] * m[..., :, :-1]
    out = []
    for c, floor in ((1, floors[0]), (2, floors[1])):
        sv, stg = v[:, c], target[:, c]
        av = (sv - ((sv * m).sum((-2, -1)) / cnt)[..., None, None]) * m
        at = (stg - ((stg * m).sum((-2, -1)) / cnt)[..., None, None]) * m
        sd = torch.sqrt((at ** 2).sum((-2, -1)) / cnt).clamp(min=floor).detach()[..., None, None]
        l_an = (((av - at) / sd) ** 2 * m).sum() / m.sum().clamp(min=1.0)
        gx = ((sv[..., 1:, :] - sv[..., :-1, :]) - (stg[..., 1:, :] - stg[..., :-1, :])) / sd
        gy = ((sv[..., :, 1:] - sv[..., :, :-1]) - (stg[..., :, 1:] - stg[..., :, :-1])) / sd
        l_gr = ((gx ** 2) * mx).sum() / mx.sum().clamp(min=1.0) + ((gy ** 2) * my).sum() / my.sum().clamp(min=1.0)
        out += [l_an, l_gr]
    return tuple(out)


def layer_pressure_losses(v, target, mask, s, floor_psi=0.5):
    """In-layer pressure structure, per run, layer and step (the pressure falls ~1400 psi in the
    first step and then varies by only 1-10 psi inside a layer, so the field loss on
    (p - p_ref) / p_scale cannot see the in-layer pattern):
      anomaly  -- (p - layer mean) of the surrogate against NVRS, divided by NVRS's in-layer spread
                  (floored at floor_psi), mean square over the active cells;
      gradient -- the x and y pressure differences between active neighbours in the layer, divided
                  by the same spread.
    v, target (B, 3, Z, X, Y) scaled; mask (1|B, 1, Z, X, Y).  Returns (anomaly, gradient)."""
    m = mask[:, 0].expand(v.shape[0], -1, -1, -1)                    # (B, Z, X, Y)
    pv, pt = v[:, 0], target[:, 0]
    cnt = m.sum((-2, -1)).clamp(min=1.0)                              # (B, Z)
    av = (pv - ((pv * m).sum((-2, -1)) / cnt)[..., None, None]) * m
    at = (pt - ((pt * m).sum((-2, -1)) / cnt)[..., None, None]) * m
    sd = torch.sqrt((at ** 2).sum((-2, -1)) / cnt).clamp(min=floor_psi / s.p_scale).detach()[..., None, None]
    l_an = (((av - at) / sd) ** 2 * m).sum() / m.sum().clamp(min=1.0)
    mx = m[..., 1:, :] * m[..., :-1, :]
    my = m[..., :, 1:] * m[..., :, :-1]
    gx = ((pv[..., 1:, :] - pv[..., :-1, :]) - (pt[..., 1:, :] - pt[..., :-1, :])) / sd
    gy = ((pv[..., :, 1:] - pv[..., :, :-1]) - (pt[..., :, 1:] - pt[..., :, :-1])) / sd
    l_gr = ((gx ** 2) * mx).sum() / mx.sum().clamp(min=1.0) + ((gy ** 2) * my).sum() / my.sum().clamp(min=1.0)
    return l_an, l_gr


@torch.no_grad()
def layer_pressure_corr(net, init_net, items, dev, dt_max, channels=(0,)):
    """Per-layer correlation of the surrogate (rolled out from its initial-state model) with NVRS
    on items (run, static, u, q, mask), for each state channel (0 pressure, 1 Sw, 2 Sg): over runs,
    report times and layers the min, the mean, and the min at the first report time.  One channel
    returns (min, mean, first-step min); several return {channel: (min, mean, first-step min)}."""
    cs = {c: [] for c in channels}
    c1 = {c: [] for c in channels}
    for run, st, u, q, m in items:
        stb, mb = st[None], m[None]
        v = init_net(stb)
        for k in range(len(run.t) - 1):
            for h in substeps(float(run.t[k + 1] - run.t[k]), dt_max, t0=run.t[k]):
                v = net.step(stb, v, q[k:k + 1], torch.tensor([h], device=dev), mb)
            act = m[0] > 0
            for ch in channels:
                for z in range(act.shape[0]):
                    a_ = u[k + 1, ch, z][act[z]]
                    b_ = v[0, ch, z][act[z]]
                    if a_.numel() < 3 or float(a_.std()) < 1e-6 or float(b_.std()) < 1e-9:
                        continue
                    c = float(torch.corrcoef(torch.stack([a_, b_]))[0, 1])
                    cs[ch].append(c)
                    if k == 0:
                        c1[ch].append(c)

    def agg(c):
        return (float(np.min(cs[c])) if cs[c] else float("nan"), float(np.mean(cs[c])) if cs[c] else float("nan"),
                float(np.min(c1[c])) if c1[c] else float("nan"))
    return agg(channels[0]) if len(channels) == 1 else {c: agg(c) for c in channels}
# the Peaceman-consistency weights are capped: the consistency loss starts ~1e-6 (the bounded
# heads start AT the estimate), so a free uncertainty weight (lambda = 1 / L) ran to ~4e4 and
# pinned both well models to the estimate -- they could not learn the correction from the data
LAM_PC_MAX = 10.0


def _cap_pc(lv):
    """Clamp the consistency terms' log-variances in place: lambda_pc <= LAM_PC_MAX."""
    with torch.no_grad():
        for i_, k_ in enumerate(WELL_TERMS):
            if k_.endswith("_pc"):
                lv[i_].clamp_(min=-math.log(LAM_PC_MAX))


def field_losses(v, target, mask, s, p_max, n_cells, w=None, pw=None):
    """Norne's per-field supervised losses: the saturations as they are (oil = 1 - Sw - Sg);
    pressure as its anomaly (p - p_ref) / p_scale (default), or as Norne normalises it, p / maxP
    (--pressure-norm norne).  p / maxP makes a 200 psi error ~3 % of the loss, but the wells see
    p_cell - p_bhp (~300 psi here): the surrogate's pressure drifted 200-300 psi and the Peaceman
    rates collapsed.  On the anomaly scale the same error is ~0.7.  v, target (B, 3, Z, X, Y) in
    the surrogate's scaling (p_hat); mask (1|B, 1, Z, X, Y)."""
    w = NORNE_W if w is None else w
    # pw (B|1, 1, Z, X, Y): sqrt of the pressure weight per cell, > 1 at the well completions
    # (--w-well-p): the well rates hang on p_cell - p_bhp, a few psi, so the pressure there must
    # be far more accurate than the field average
    pm_ = mask if pw is None else mask * pw

    def pres(x):
        if PRESSURE_NORM[0] == "anomaly":
            return x[:, 0:1] * pm_
        return (x[:, 0:1] * s.p_scale + s.p_ref) / p_max * pm_
    out = {
        # pressure is elliptic (smooth): relative L^2 + mean L^2; the H^1 gradient term is
        # for the saturation fronts (hyperbolic) only
        "pressure": combined_loss(pres(target), pres(v), w["pressure"], n_cells, gradient=False),
        "water": combined_loss(target[:, 1:2] * mask, v[:, 1:2] * mask, w["water"], n_cells),
        "gas": gas_loss(v[:, 2:3], target[:, 2:3], mask, w["gas"], n_cells),
        "oil": combined_loss((1 - target[:, 1:2] - target[:, 2:3]) * mask, (1 - v[:, 1:2] - v[:, 2:3]) * mask,
                             w["oil"], n_cells),
    }
    return out


def _f(x) -> float:
    """A loss term as a float, detached from the graph."""
    return float(x.detach()) if torch.is_tensor(x) else float(x)


def well_features(u, static, wells, qmap_k, s, t=None, dt=None, pm=None):
    """Per-well well-model inputs from a state u (3,Z,X,Y) and the step's scaled control map
    (N_CTRL,Z,X,Y).  With ``pm`` (peaceman.PeacemanWells): the Peaceman columns
    (peaceman.COLUMNS: WI, PI per phase, kr, mu, B, R_s, hydrostatic head, control, the
    Peaceman estimate, T) + dt_features(dt) (9).  Without it (older checkpoints): [mean
    p_hat, Sw, Sg, log k, rate target, BHP limit, is_inj, on BHP, T/T_REF] + dt_features."""
    # dt with the flow map's own encoding (model.dt_features): [log dt, sin/cos of 4 octaves]
    dtf = dt_features(torch.tensor([max(float(dt or 1.0), 1e-3)], device=u.device))[0]
    if pm is not None:
        F = pm.features(u, static, wells, qmap_k, s, t)
        return torch.cat([F, dtf[None].expand(len(F), -1)], 1) if len(F) else F.new_zeros(0, F.shape[1] + len(dtf))
    rows = []
    for name, cells in wells:
        z, x, y = (torch.tensor([c[i] for c in cells], device=u.device) for i in range(3))
        p, sw, sg = u[0, z, x, y].mean(), u[1, z, x, y].mean(), u[2, z, x, y].mean()
        lk = static[0, z, x, y].mean()
        # the other uncertain rock parameters at the completions: porosity and the fault multiplier
        ph = static[2, z, x, y].mean()
        fl = static[4, z, x, y].mean() if static.shape[0] >= 6 else torch.ones((), device=u.device)
        pr, ir = qmap_k[0, z, x, y].sum(), qmap_k[1, z, x, y].sum()
        pb, ib = qmap_k[2, z, x, y].amax(), qmap_k[3, z, x, y].amax()
        inj = ((ib > 0) | (ir > 0)).float()
        rate = inj * ir + (1 - inj) * pr
        bhp = inj * ib + (1 - inj) * pb
        tt = torch.tensor(float(t or 0.0) / T_REF, device=u.device)
        rows.append(torch.cat([torch.stack([p, sw, sg, lk, rate, bhp, inj, (rate <= 0).float() * (bhp > 0).float(), tt]),
                               dtf, torch.stack([(1.0 - sw - sg).clamp(0.0, 1.0), ph, fl])]))
    return torch.stack(rows) if rows else torch.zeros(0, HEAD_FEATS, device=u.device)


def _tdt(run, k):
    """(end time, length) of report interval k, days."""
    return float(run.t[k + 1]), float(run.t[k + 1] - run.t[k])


def well_features_seq(states, static, wells, q, s, run, pm):
    """The well model's input over the whole schedule, as Norne's sequence-to-sequence
    Peaceman input: (T, n_wells, n_feat) from the end-of-interval states (T, 3, Z, X, Y) and the
    controls q (T, N_CTRL, Z, X, Y).  Every well of the run at every step (a well with no
    control that step has a zero BHP-limit column, and its outputs are masked).  With Peaceman
    (pm) every step and well in one vectorised pass (PeacemanWells.features_seq)."""
    if pm is not None and hasattr(pm, "features_seq"):
        T = len(states)
        tend = np.asarray(run.t[1:T + 1], np.float64)
        dts = np.maximum(np.diff(np.asarray(run.t[:T + 1], np.float64)), 1e-3)
        F = pm.features_seq(states, static, wells, q[:T], s, tend)
        dtf = dt_features(torch.tensor(dts, dtype=torch.float32, device=states.device))  # (T, 9)
        return torch.cat([F, dtf[:, None].expand(-1, F.shape[1], -1)], -1)
    return torch.stack([well_features(states[k], static, wells, q[k], s, *_tdt(run, k), pm=pm)
                        for k in range(len(states))])


def well_features_batch(states, static, wells, q, run):
    """well_features_seq (no Peaceman) for a batch of members in one pass: states (B, T, 3, Z, X, Y),
    static (B, C, Z, X, Y), controls q (T, N_CTRL, Z, X, Y), the same for every member ->
    (B, T, n_wells, HEAD_FEATS).  The same features, without the per-member, per-step, per-well
    loop of small kernels (2026-12-06, the user: accelerate the history matching)."""
    B, T = states.shape[:2]
    dev = states.device
    if not wells:
        return torch.zeros(B, T, 0, HEAD_FEATS, device=dev)
    t = np.asarray(run.t, np.float64)
    tend = torch.tensor(t[1:T + 1] / T_REF, dtype=torch.float32, device=dev)
    dts = torch.tensor(np.maximum(np.diff(t[:T + 1]), 1e-3), dtype=torch.float32, device=dev)
    dtf = dt_features(dts)  # (T, 9)
    cols = []
    for _name, cells in wells:
        z, x, y = (torch.tensor([c[i] for c in cells], device=dev) for i in range(3))
        u = states[:, :, :, z, x, y].mean(-1)  # (B, T, 3): p, Sw, Sg
        lk = static[:, 0, z, x, y].mean(-1)  # (B,)
        ph = static[:, 2, z, x, y].mean(-1)  # (B,) porosity at the completions
        fl = static[:, 4, z, x, y].mean(-1) if static.shape[1] >= 6 else torch.ones_like(ph)  # fault multiplier
        so = (1.0 - u[..., 1:2] - u[..., 2:3]).clamp(0.0, 1.0)  # (B, T, 1) oil saturation
        qq = q[:T][:, :, z, x, y]  # (T, N_CTRL, n_cells)
        pr, ir = qq[:, 0].sum(-1), qq[:, 1].sum(-1)
        pb, ib = qq[:, 2].amax(-1), qq[:, 3].amax(-1)
        inj = ((ib > 0) | (ir > 0)).float()
        rate = inj * ir + (1 - inj) * pr
        bhp = inj * ib + (1 - inj) * pb
        on = (rate <= 0).float() * (bhp > 0).float()
        ctl = torch.stack([rate, bhp, inj, on, tend], -1)  # (T, 5)
        cols.append(torch.cat([u, lk[:, None, None].expand(B, T, 1), ctl[None].expand(B, T, 5),
                               dtf[None].expand(B, T, dtf.shape[-1]), so,
                               torch.stack([ph, fl], -1)[:, None].expand(B, T, 2)], -1))
    return torch.stack(cols, 2)


def head_targets_seq(run, s, dev):
    """Labels over the whole schedule for every well of the run: (T, n_wells, 4) scaled delivered
    oil/water/gas and BHP, and the mask (T, n_wells, 1) of wells with an open control."""
    T = len(run.t) - 1
    Y = np.zeros((T, len(run.wells), 4), np.float32)
    M = np.zeros((T, len(run.wells), 1), np.float32)
    for j, (w, _) in enumerate(run.wells):
        for k in range(T):
            c = (run.ctl[k] if run.ctl else {}).get(w)
            if c is None or not c.open:
                continue
            Y[k, j, :3] = np.asarray(run.rates[w][k]) / np.asarray(s.r_scale)
            Y[k, j, 3] = (float(run.bhp[w][k]) - s.p_ref) / s.p_scale
            M[k, j] = 1.0
    return torch.tensor(Y, device=dev), torch.tensor(M, device=dev)


def head_physical(head, F, s):
    """Well model -> (n_wells, 4) physical: oil, water, gas (stb/day; Mscf/day) and BHP
    (psia).  Wells with no control this step (not yet drilled, shut) give zeros."""
    out = head(F)  # (n_wells, 4), or (T, n_wells, 4) for a sequence (1D FNO well model)
    oc = getattr(head, "on_col", 5)
    on = (F[..., oc] > 0).float()[..., None] if F.shape[-1] > oc else torch.ones_like(out[..., :1])
    rs = torch.as_tensor(np.asarray(s.r_scale, np.float32), device=out.device)
    r = out[..., :3] * rs
    if out.shape[-1] > 3:
        b = out[..., 3:4] * s.p_scale + s.p_ref
        return torch.cat([r, b], -1) * on
    return r * on


def head_targets(run, k, s, dev):
    """Labels for interval k: (wells with a control, (n, 4) scaled delivered oil/water/gas
    and BHP).  Wells without an open control (not yet drilled) are left out."""
    ctl = run.ctl[k] if run.ctl else {}
    wl = [(w, c) for w, c in run.wells if w in ctl and ctl[w].open]
    if not wl:
        return wl, None
    R = np.stack([run.rates[w][k] for w, _ in wl]) / np.asarray(s.r_scale)
    B = (np.array([run.bhp[w][k] for w, _ in wl]) - s.p_ref) / s.p_scale
    return wl, torch.tensor(np.concatenate([R, B[:, None]], 1), device=dev, dtype=torch.float32)


class _Virtual:
    """Unlabelled inputs for the physics loss: new rock and new wells/rates.

    Each virtual sample starts from a training run's initial state (same grid and
    equilibration) and is advanced by the model, one report step per batch, under the
    template run's history controls until ``t_switch`` and its own wells/rates after;
    the physics loss is taken on a short step from wherever it has got to."""

    def __init__(self, path, data, s, dev):
        z = np.load(path, allow_pickle=True)
        self.static = torch.tensor(z["static"], dtype=torch.float32)
        self.wells = json.loads(str(z["wells"]))
        self.t_switch = float(z["t_switch"])
        self.data, self.s, self.dev = data, s, dev
        self.pos = [None] * len(self.static)
        print(f"  virtual inputs: {len(self.static)} unlabelled rocks/well plans from {path}")

    def _ctrl(self, i, run, k, act):
        if float(run.t[k]) < self.t_switch - 1e-6:
            return self.data_q(run)[k]
        nz, nx, ny = act.shape
        wl, kr = [], []
        for name, ii, jj, kind, rate in self.wells[i]:
            cells = [(z, ii - 1, jj - 1) for z in range(nz)
                     if 0 <= ii - 1 < nx and 0 <= jj - 1 < ny and act[z, ii - 1, jj - 1]]
            wl.append((name, cells)); kr.append((name, kind, rate))
        c = control_map(wl, ctl_from_rates(kr, *bhp_limits(run)), act.shape)
        return torch.tensor(scale_controls(c, self.s), device=self.dev)

    def data_q(self, run):
        for r, st, u, q, m, ps in self.data:
            if r is run:
                return q
        raise KeyError

    def batch(self, net, n, init=None):
        S, U, Q = [], [], []
        for i in np.random.randint(0, len(self.static), n):
            if self.pos[i] is None:
                j = np.random.randint(len(self.data))
                run, _, u, *_ = self.data[j]
                if init is not None:  # this rock's own initial state from the initial-state model
                    with torch.no_grad():
                        u0 = init(self.static[i:i + 1].to(self.dev))
                else:
                    u0 = u[0:1].clone()
                self.pos[i] = [j, 0, u0]
            j, k, v = self.pos[i]
            run = self.data[j][0]
            st = self.static[i:i + 1].to(self.dev)
            act = (self.static[i, -1] > 0).numpy()
            q = self._ctrl(i, run, k, act)[None]
            S.append(st); U.append(v); Q.append(q)
            with torch.no_grad():  # advance the sample one report step for next time
                dt = torch.tensor([float(run.t[k + 1] - run.t[k])], device=self.dev)
                v2 = net.step(st, v, q, dt, st[:, -1:])
            self.pos[i] = [j, k + 1, v2] if k + 2 < len(run.t) and bool(torch.isfinite(v2).all()) else None
        return torch.cat(S), torch.cat(U), torch.cat(Q)
def _windows_dist_init():
    """PhysicsNeMo's DistributedManager.setup for Windows (one process per GPU, resopt.generic_ar.launch):
    torch's TCP rendezvous hangs there (the store and gloo bind to the hostname, whose first address
    is the WSL adapter), so the processes meet in a file store (RESOPT_DIST_STORE) and gloo binds to
    127.0.0.1 (checked 2026-12-06: two ranks, file store, loopback device, host-tensor all-reduce)."""
    import datetime
    import torch.distributed as dist_
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local = int(os.environ.get("LOCAL_RANK", rank))
    store = os.environ["RESOPT_DIST_STORE"].replace("\\", "/")
    DistributedManager._shared_state["_is_initialized"] = True
    m = DistributedManager()
    m._distributed = True
    m._rank, m._world_size, m._local_rank = rank, world, local
    m._device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    opts = dist_.ProcessGroupGloo._Options()
    opts._devices = [dist_.ProcessGroupGloo.create_device(hostname="127.0.0.1")]
    dist_.init_process_group("gloo", init_method=f"file:///{store}", rank=rank, world_size=world,
                             timeout=datetime.timedelta(minutes=60), pg_options=opts)
    if torch.cuda.is_available():
        torch.cuda.set_device(m._device)
    m._initialization_method = "env"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--runs-glob", default="")
    ap.add_argument("--deck", required=True, help="deck (with INCLUDEs) the runs were made from, for COMPDAT; "
                                                  "'auto' = each run's own FIELD.DATA")
    ap.add_argument("--out", default="generic_ar.pt")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--profile", action="store_true", help="time each part of an epoch (synchronises the GPU)")
    ap.add_argument("--lr", type=float, default=5e-4,
                    help="AdamW learning rate.  Norne: 1e-3 at batch 16 (100 samples); sqrt batch scaling to the "
                         "AUTO unroll's batch of 4 runs gives 5e-4")
    ap.add_argument("--lr-scaling", choices=["batch", "none"], default="batch",
                    help="batch: --lr and --lr-final are the rates at a global batch of --lr-ref-batch "
                         "trajectories; the run uses lr x sqrt(GPUs x batch-runs / lr-ref-batch), so a smaller "
                         "batch or more GPUs cannot push the rate too high (a batch of 8 on 4 GPUs at an "
                         "unscaled rate diverged in the Shell Tau port).  none: --lr as written")
    ap.add_argument("--lr-ref-batch", type=int, default=4,
                    help="global batch (GPUs x --batch-runs) the --lr default was tuned for: one GPU, 4 runs")
    ap.add_argument("--lr-final", type=float, default=5e-5,
                    help="learning rate at the last step: exponential decay lr -> lr_final over the whole run "
                         "(Norne's YAML 0.95 / 1000 steps is never applied there -- its gamma = 1.0)")
    ap.add_argument("--phys-trust", type=float, default=0.1,
                    help="trust in the physics residual relative to the NVRS data: the learned physics term "
                         "is scaled by this (0.1 = a tenth of one field term's pull)")
    ap.add_argument("--batch-runs", type=int, default=4,
                    help="trajectories per batch in the AUTO unroll (Norne: grid_fno 16; 4 fits 48 GB here)")
    ap.add_argument("--J", type=int, default=3, help="pair augmentation span")
    ap.add_argument("--K", type=int, default=4, help="TBPTT window (report steps per backward); K* from "
                    "Etienam et al. 2026, eq. 46")
    ap.add_argument("--grad-ckpt", default="auto", choices=["auto", "on", "off"],
                    help="activation checkpointing in the unroll (auto: on when K > 10)")
    ap.add_argument("--init-warmup", type=float, default=0.0,
                    help="fraction of epochs the AR rollout starts from the simulated t = 0 before the initial-state model's")
    ap.add_argument("--log-every", type=int, default=10, help="progress line every N epochs (and the first, last)")
    ap.add_argument("--split", action="store_true",
                    help="separate pressure and saturation FNOs (Norne's sequential layout; twice the GPU memory)")
    ap.add_argument("--pair-batch", type=int, default=8,
                    help="pairs per step (the unroll, semigroup and physics graphs share the GPU)")
    ap.add_argument("--noise-std", type=float, default=0.02)
    ap.add_argument("--noise-prob", type=float, default=0.5)
    ap.add_argument("--w-unroll", type=float, default=0.5)
    ap.add_argument("--w-semi", type=float, default=0.2,
                    help="semigroup weight (the start of the learned weight with --loss-weights learned)")
    ap.add_argument("--pressure-norm", choices=("anomaly", "norne"), default="anomaly",
                    help="pressure loss on (p - p_ref) / p_scale (anomaly) or Norne's p / maxP")
    ap.add_argument("--w-well-p", type=float, default=0.0,
                    help="extra pressure-loss weight at the well completions (cell weight 1 + w); 0 = off")
    ap.add_argument("--near-well", type=int, default=-1,
                    help="near-well loss: squared error of pressure, Sw and Sg on the completion cells and this many "
                         "rings of cells around them, its own learned weight, added to the loss (-1 = off)")
    ap.add_argument("--s-layer", choices=("off", "on"), default="off",
                    help="in-layer Sw / Sg anomaly and gradient losses (as --p-layer), own learned weights")
    ap.add_argument("--p-layer", choices=("off", "on"), default="off",
                    help="in-layer pressure losses (anomaly about the layer mean and x/y gradients, scaled by "
                         "NVRS's in-layer spread), each with its own learned weight")
    ap.add_argument("--dt-first", type=float, default=0.0,
                    help="the first report step from t = 0 in sub-steps of at most this many days (0 = off)")
    ap.add_argument("--early-weight", type=float, default=0.0,
                    help="extra weight on the early report steps of the unroll: 1 + w exp(-step)")
    ap.add_argument("--well-anchor", choices=("estimate", "none"), default="estimate",
                    help="estimate: the learned well models are a bounded factor on the analytical Peaceman "
                         "estimate; none: they predict the NVRS well data Y directly (the estimate is only an input)")
    ap.add_argument("--well-pc", choices=("off", "on"), default="off",
                    help="Peaceman-consistency loss of the learned well models against the analytical estimate "
                         "(off: the well models learn from the NVRS well data Y only -- user, 2026-12-04)")
    ap.add_argument("--well-est", choices=("legacy", "nvrs"), default="legacy",
                    help="Peaceman estimate the well models correct: legacy (aggregated) or nvrs (NVRS-CUDA's own well report)")
    ap.add_argument("--well-model", choices=("peaceman", "fno1d", "lstm", "both", "all"), default="peaceman",
                    help="well rates and BHP: peaceman = the raw Peaceman model on the predicted states (nothing "
                         "learned; its error is only logged); fno1d = Norne's 1D FNO over time, a bounded factor on Peaceman")
    ap.add_argument("--split-prob", type=float, default=0.25,
                    help="fraction of unroll batches rolled with every report step split in two random sub-steps "
                         "(supervised at the report times: trains the map at shorter steps than the reports)")
    ap.add_argument("--select", choices=("combined", "training"), default="combined",
                    help="best model: combined = mean of the training-run and validation rollout RMSE "
                         "(validation at dt and dt/2); training = Norne's lowest training loss")
    ap.add_argument("--patience", type=int, default=0,
                    help="early stopping: stop once the best model's score (--select) has improved by less than "
                         "--min-delta (relative) over the last PATIENCE epochs (0 = off, run all --epochs)")
    ap.add_argument("--min-delta", type=float, default=0.01,
                    help="early stopping: relative improvement of the best score that counts (0.01 = 1 %%)")
    ap.add_argument("--w-well", type=float, default=0.5)
    ap.add_argument("--lr-weights", type=float, default=1e-2,
                    help="Adam lr of the learned loss weights' log-variances (faster than theta so they track)")
    ap.add_argument("--loss-weights", choices=("learned", "fixed"), default="learned",
                    help="field weights [pressure, water, oil, gas]: learned by uncertainty weighting (Kendall et al. 2018) from Norne's [2, 2, 1, 2], or fixed at those")
    ap.add_argument("--w-super", type=float, default=0.25, help="super-step (2 dt) self-consistency weight")
    ap.add_argument("--phys-weighting", choices=("learned", "gradient"), default="learned",
                    help="physics weight: learned (uncertainty weighting, lambda_R -> 1/L_R: weakest when the "
                         "residual is largest) or gradient (gradient-balanced: the physics gradient norm = "
                         "w_phys x phys_trust x the data gradient norm, whatever L_R is); the field weights "
                         "stay as --loss-weights")
    ap.add_argument("--phys-ramp", type=float, default=0.2,
                    help="gradient-balanced physics: ramped in linearly over this fraction of the epochs")
    ap.add_argument("--w-phys", type=float, default=1.0, help="physics gradient as a multiple of the data gradient (gradient-balanced; default 1 = equal; 0 = off)")
    ap.add_argument("--dt-phys-min", type=float, default=1.0)
    ap.add_argument("--dt-phys-max", type=float, default=10.0)
    ap.add_argument("--virtual", default="", help="npz of unlabelled inputs (static, wells) for the physics loss")
    ap.add_argument("--virtual-batch", type=int, default=2)
    ap.add_argument("--init", default="", help="warm start from this checkpoint (active learning)")
    ap.add_argument("--resume", action="store_true",
                    help="carry on from <out>_checkpoint.pth (models, optimizer, scheduler, epoch), as Norne")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-budget-h", type=float, default=0.0,
                    help="wall-clock hours for the epochs (0 = none): the training stops when the next epoch "
                         "would end past it, the best model kept (an unattended night has a deadline)")
    ap.add_argument("--perm-input", choices=["log10", "kmax"], default="log10",
                    help="permeability as the networks see it: log10 k, or Norne's k / maxK (maxK of the "
                         "training runs; the user, 2026-12-06)")
    ap.add_argument("--t-end", type=float, default=0.0,
                    help="days: every run (training and validation) cut at t <= t_end (0 = the whole run); "
                         "the user, 2026-12-06: history matching trains on the 3000-day history only")
    ap.add_argument("--horizon-frac", type=float, default=1.0,
                    help="train on t <= frac * T; validation reports the extrapolation beyond it")
    ap.add_argument("--width", type=int, default=32, help="FNO latent channels (Norne: 32)")
    ap.add_argument("--backbone", default="fno", choices=["fno", "spectral"],
                    help="fno = Norne's PhysicsNeMo FNOModel (default); spectral = the pre-port trunk")
    ap.add_argument("--well-est-input", choices=["on", "off"], default="off",
                    help="off: the well models never see the analytical Peaceman estimate columns")
    ap.add_argument("--fno1d-modes", type=int, default=24,
                    help="Fourier modes of the 1D FNO well model over time (Norne: 13)")
    ap.add_argument("--rate-proxy", choices=["on", "off"], default="off",
                    help="on: train the rock + controls rate proxies (LSTM, 1D FNO, CCR) in the same run")
    ap.add_argument("--rate-proxies", default="lstm,fno1d,ccr,lstm_ar,fno1d_ar,ccr_ar",
                    help="which rate proxies to train (comma separated); the user, 2026-12-05: only the "
                         "kept ones (surrogate.rate_proxies in the study config)")
    ap.add_argument("--ccr-deg", type=int, default=3, help="CCR polynomial expert degree")
    ap.add_argument("--ccr-soft", choices=["on", "off"], default="on",
                    help="on: CCR predicts the softmax-weighted sum of its experts; off: argmax expert")
    ap.add_argument("--ccr-roll", type=float, default=1.0,
                    help="weight of CCR's loss on the surrogate-state features (Y = NVRS); 0 = NVRS states only")
    ap.add_argument("--modes", type=int, nargs=3, default=[6, 12, 12], help="Fourier modes (z, x, y), capped by the grid")
    ap.add_argument("--fno-layers", type=int, default=4)
    ap.add_argument("--sat-net", default="fno", choices=["fno", "ufno"],
                    help="with --split: the saturation network, Norne's FNO or U-FNO (Wen et al. 2022: "
                         "Fourier layers with a U-Net path, for the sharp hyperbolic fronts)")
    ap.add_argument("--modes-s", type=int, nargs=3, default=None,
                    help="with --split: Fourier modes (z, x, y) of the saturation network (default --modes)")
    ap.add_argument("--val-graphs", default="on", choices=["on", "off"],
                    help="CUDA graphs for the validation rollouts (PhysicsNeMo StaticCaptureEvaluateNoGrad, as Norne)")
    ap.add_argument("--ufno-layers", type=int, default=2, help="U-FNO: the last N Fourier layers carry a U-Net path")
    ap.add_argument("--decoder-layers", type=int, default=6)
    ap.add_argument("--decoder-size", type=int, default=256)
    ap.add_argument("--mlflow", action="store_true", help="also log to MLflow (offline), as Norne does")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--val-runs", nargs="*", default=[], help="explicit validation runs (then every --runs run trains)")
    ap.add_argument("--device", default="", help="override the DistributedManager device")
    a = ap.parse_args(argv)

    # Multi-GPU as Norne: PhysicsNeMo's DistributedManager (torchrun / SLURM / MPI env).
    # Training runs are sharded round-robin and gradients are averaged with an NCCL
    # all-reduce after every backward pass; validation, logging and the checkpoint are
    # rank 0's.  One process behaves exactly as before.
    if os.name == "nt" and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        _windows_dist_init()  # torchrun's TCP rendezvous hangs on Windows: a file store instead
    else:
        DistributedManager.initialize()
    dm = DistributedManager()
    world, rank = dm.world_size, dm.rank
    dist = None
    if dm.distributed:
        import torch.distributed as dist
    if not a.device:
        a.device = str(dm.device)
    if rank == 0:
        setup_logging(str(Path(a.out).with_suffix(".log")))
    logger = PythonLogger(name=" PhysicsNeMo resopt AR surrogate")
    if rank == 0 and a.mlflow:
        import getpass

        from physicsnemo.launch.logging.mlflow import initialize_mlflow
        # local SQLite store beside the model (MLflow 3 refuses the old ./mlruns folder store);
        # view with: mlflow ui --backend-store-uri sqlite:///<surrogate dir>/mlflow.db
        db = (Path(a.out).resolve().parent / "mlflow.db").as_posix()
        import os as _os
        if not hasattr(_os, "uname"):  # physicsnemo tags the run with os.uname()[1]; Windows has no uname
            import platform
            _os.uname = lambda: (platform.system(), platform.node(), platform.release(),  # noqa: E731
                                 platform.version(), platform.machine())
        initialize_mlflow(experiment_name="resopt AR surrogate", experiment_desc="NVRS-CUDA flow map",
                          run_name=Path(a.out).stem, run_desc="autoregressive surrogate training",
                          user_name=getpass.getuser(), mode="online", tracking_location=f"sqlite:///{db}")
    LaunchLogger.initialize(use_mlflow=a.mlflow and rank == 0)
    logger.info(f"rank {rank}/{world} on {a.device}"
                + (f" ({torch.cuda.get_device_name(torch.device(a.device))})" if "cuda" in a.device else ""))

    dirs = list(a.runs) + sorted(glob.glob(a.runs_glob)) if a.runs_glob else list(a.runs)
    runs = []
    for d in dirs:
        try:
            # --deck auto: each run's own deck (FIELD.DATA beside its OUTPUT), as a design of
            # runs with different wells needs
            deck = Path(d).parent / "FIELD.DATA" if a.deck == "auto" else Path(a.deck)
            runs.append(load_run(Path(d), deck))
        except Exception as e:  # a failed simulation should not stop training
            print(f"  skip {d}: {e}")
    if len(runs) < 2:
        raise SystemExit("need at least two runs")
    if a.val_runs:
        val_runs = [load_run(Path(d), Path(d).parent / "FIELD.DATA" if a.deck == "auto" else Path(a.deck)) for d in a.val_runs]
        train_runs = runs
    else:
        nval = max(1, int(round(a.val_frac * len(runs))))
        train_runs, val_runs = runs[:-nval], runs[-nval:]
    s = Scales.fit(train_runs)
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    def tens(run):
        u, q = scaled(run, s)
        return (torch.tensor(run.static, device=dev), torch.tensor(u, device=dev), torch.tensor(q, device=dev),
                torch.tensor(run.static[-1:], device=dev))

    def horizon(run):  # the last report index inside the trained horizon
        T = float(run.t[-1])
        return max(1, int(np.searchsorted(run.t, a.horizon_frac * T + 1e-9, side="right")) - 1)

    def trunc(run, n=None):
        import copy
        n = horizon(run) if n is None else n
        if n >= len(run.t) - 1:
            return run
        r = copy.copy(run)
        r.t = run.t[:n + 1]
        r.controls = run.controls[:n]
        r.state = run.state[:n + 1]
        r.rates = {w: v[:n] for w, v in run.rates.items()}
        r.bhp = {w: v[:n] for w, v in (run.bhp or {}).items()}
        r.ctl = (run.ctl or [])[:n]
        return r

    if a.t_end > 0:
        def upto(run):
            return trunc(run, max(1, int(np.searchsorted(run.t, a.t_end + 1e-9, side="right")) - 1))
        train_runs, val_runs = [upto(r) for r in train_runs], [upto(r) for r in val_runs]
        print(f"  time window: t <= {a.t_end:g} days ({len(train_runs[0].t) - 1} report steps per run)")
        s = Scales.fit(train_runs)
    if a.horizon_frac < 1.0:
        train_runs = [trunc(r) for r in train_runs]
        print(f"  training horizon: t <= {a.horizon_frac:.2f} T ({len(train_runs[0].t) - 1} of the report steps)")
    data = [(r, *tens(r), pairs(r, s, a.J)[2]) for r in train_runs]
    if world > 1:
        # equal shards (padded by wrapping) so every rank takes the same steps
        per = -(-len(data) // world)
        data = [data[(rank + world * i) % len(data)] for i in range(per)]
        np.random.seed(rank)
    vdata = [(r, *tens(r)) for r in val_runs]
    dt_max = max(p[2] for *_, ps in data for p in ps)
    grid_zxy = tuple(train_runs[0].static.shape[1:])
    k_max = None
    if a.perm_input == "kmax":  # Norne's maxK: the largest permeability of the training rocks
        k_max = float(max((10.0 ** r.static[0][r.static[-1] > 0]).max() for r in train_runs))
        logger.info(f"permeability input: k / maxK, maxK = {k_max:.1f} mD (Norne's perm / maxK)")
    net = FlowMap(train_runs[0].static.shape[0], N_CTRL, width=a.width, modes=a.modes, layers=a.fno_layers,
                  backbone=a.backbone, grid_zxy=grid_zxy, decoder_layers=a.decoder_layers,
                  decoder_size=a.decoder_size, device=str(dev), split=a.split, sat_net=a.sat_net,
                  modes_s=a.modes_s, ufno_layers=a.ufno_layers, k_max=k_max).to(dev)
    if a.split:
        logger.info(f"split flow map: pressure FNO modes {net.arch['modes']}; saturation {net.arch['sat_net']} "
                    f"modes {net.arch['modes_s']}" + (f", U-Net path in the last {a.ufno_layers} layers"
                                                      if net.arch["sat_net"] == "ufno" else ""))
    # Peaceman well model: WI, kr, mu, B, R_s, hydrostatic head from the case's own deck and grid
    from .peaceman import COLUMNS, EST, PeacemanWells
    d0 = Path(dirs[0]).parent
    pm = PeacemanWells(Path(dirs[0]), d0 / "FIELD.DATA", d0 / "CASE.DATA")
    PRESSURE_NORM[0] = a.pressure_norm
    logger.info(f"pressure loss on {'(p - p_ref) / p_scale' if a.pressure_norm == 'anomaly' else 'p / maxP (Norne)'}")
    pm.est_model = a.well_est
    pm.paths["est_model"] = a.well_est
    cols = pm.columns
    # --well-model both: Norne's 1D FNO and an LSTM, trained together with the flow maps on the
    # same Peaceman inputs; the better one on the validation runs becomes the model's well head
    _model.DT_FIRST[0] = float(a.dt_first)
    if a.dt_first > 0:
        logger.info(f"first report step from t = 0 in sub-steps of <= {a.dt_first:g} days")
    bb = "fno1d" if a.well_model in ("both", "all") else a.well_model
    # --well-anchor none: the learned well models predict the NVRS well data directly (the analytical
    # estimate stays one of their inputs); estimate: a bounded factor on the estimate (older runs)
    anchored = a.well_anchor == "estimate" or bb == "peaceman"
    w_est = (EST.start, EST.stop) if anchored else None
    # --well-est-input off: the analytical Peaceman estimate is not an input either (user, 2026-12-04)
    w_drop = (EST.start, EST.stop) if (a.well_est_input == "off" and not anchored) else None
    head = WellHead(n_feat=len(cols) + 9, est=w_est, drop=w_drop, fno_modes=a.fno1d_modes,
                    on_col=COLUMNS.index("bhp_limit"), backbone=bb, device=str(dev), bounded=anchored).to(dev)
    head.pm = pm
    head_l = None
    if a.well_model in ("both", "all"):
        head_l = WellHead(n_feat=len(cols) + 9, est=w_est, drop=w_drop,
                          on_col=COLUMNS.index("bhp_limit"), backbone="lstm", device=str(dev), bounded=anchored).to(dev)
        head_l.pm = pm
    head_c = None
    if a.well_model == "all":
        head_c = CCRHead(len(cols) + 9, HEAD_OUT, n_clusters=8, deg=a.ccr_deg, on_col=COLUMNS.index("bhp_limit"),
                         device=dev, drop=w_drop, soft=a.ccr_soft == "on")
        head_c.pm = pm
        logger.info(f"well model CCR (Etienam: k-means cluster, MLP classify, degree-{a.ccr_deg} polynomial experts per "
                    f"cluster and output, {'soft' if a.ccr_soft == 'on' else 'hard'} inference) beside the 1D FNO "
                    f"and LSTM; Y = the NVRS well data, X = the NVRS-state and surrogate-state features")
    if not anchored:
        logger.info("well models predict the NVRS well data Y directly (no analytical-Peaceman anchor)")
        logger.info(f"well models: 1D FNO and LSTM side by side ({len(cols)} Peaceman inputs + 9 dt per well and step; "
                    f"estimate = {'NVRS-CUDA well report' if a.well_est == 'nvrs' else 'aggregated Peaceman'}); "
                    f"the better on the validation runs is kept")
    _pw_cache = {}

    def well_pweight(run_, m_):
        """sqrt(1 + w) at the run's completion cells, 1 elsewhere: (1, Z, X, Y)."""
        k_ = id(run_)
        if k_ not in _pw_cache:
            wmap = torch.ones_like(m_)
            for _, cells_ in run_.wells:
                for (cz, cx, cy) in cells_:
                    wmap[..., cz, cx, cy] = math.sqrt(1.0 + a.w_well_p)
            _pw_cache[k_] = wmap
        return _pw_cache[k_]
    if a.w_well_p > 0:
        logger.info(f"pressure loss weighted 1 + {a.w_well_p:g} at the well completions")
    _nw_cache = {}

    def near_well_mask(run_, m_):
        """1 on the completion cells and --near-well rings of cells around them (same layer)."""
        k_ = id(run_)
        if k_ not in _nw_cache:
            wmap = torch.zeros_like(m_)
            r_ = max(0, a.near_well)
            X_, Y_ = wmap.shape[-2], wmap.shape[-1]
            for _, cells_ in run_.wells:
                for (cz, cx, cy) in cells_:
                    wmap[..., cz, max(0, cx - r_):min(X_, cx + r_ + 1), max(0, cy - r_):min(Y_, cy + r_ + 1)] = 1.0
            _nw_cache[k_] = wmap * m_
        return _nw_cache[k_]
    if a.near_well >= 0:
        logger.info(f"near-well loss: pressure, Sw, Sg on the completions + {a.near_well} ring(s), own learned weight")
    if a.well_model == "peaceman":
        logger.info("well model: raw Peaceman on the predicted states (q = WI * lambda * (p_cell - p_bhp) per "
                    "phase, rate target until the BHP limit binds); nothing learned, its error vs NVRS logged")
    else:
        logger.info(f"well model: Norne's 1D FNO over time (sequence to sequence), Peaceman inputs {len(cols)} "
                    f"+ 9 dt per well and step -> (oil, water, gas, BHP)"
                    + (" = Peaceman estimate x bounded FNO factor (starts at Peaceman)" if anchored
                       else ", the NVRS well data directly"))
    # initial-state model: static fields -> (p, Sw, Sg) at t = 0; the AR flow map rolls on from it
    init_net = InitialStateModel(train_runs[0].static.shape[0], width=a.width, modes=a.modes, layers=a.fno_layers,
                                 grid_zxy=grid_zxy, decoder_layers=a.decoder_layers,
                                 decoder_size=a.decoder_size, device=str(dev), k_max=k_max,
                                 base=torch.stack([d_[2][0] for d_ in data]).mean(0).cpu()).to(dev)
    logger.info(f"initial-state model: {train_runs[0].static.shape[0]} static channels -> (p, Sw, Sg) at t = 0; "
                f"the AR rollout starts from it after {a.init_warmup:.0%} of the epochs")
    if a.init:
        ck = torch.load(a.init, map_location=dev, weights_only=False)
        net = build_flowmap(ck, dev); head = build_head(ck, dev)
        if net.__dict__.get("init_model") is not None:
            init_net = net.__dict__["init_model"]
        if head.pm is None:
            head.pm = pm if head.est is not None else None
        s = Scales.from_dict(ck["scales"])  # keep the scaling the warm start learned in
        data = [(r, *tens(r), pairs(r, s, a.J)[2]) for r, *_ in data]
        vdata = [(r, *tens(r)) for r, *_ in vdata]
        a.lr *= 0.3  # fine-tune: a full one-cycle peak would undo what the warm start knows
        print(f"  warm start from {a.init} (lr {a.lr:.2e})")
    # 2026-12-18: learning rate scaled to the global batch (as the Shell Tau port), one rule for one
    # GPU and for DDP; lr_final scales with it so the decay keeps its shape
    if a.lr_scaling == "batch":
        _gb = world * int(a.batch_runs)
        _fac = math.sqrt(_gb / max(1, int(a.lr_ref_batch)))
        if _fac != 1.0 and rank == 0:
            logger.info(f"learning rate {a.lr * _fac:.2e} = {a.lr:.2e} x sqrt({world} GPU x {a.batch_runs} runs / "
                        f"{a.lr_ref_batch}); final {a.lr_final * _fac:.2e}")
        a.lr *= _fac
        a.lr_final *= _fac
    phys = None
    if a.w_phys > 0:
        from .physics import Physics
        d0 = Path(dirs[0]).parent
        phys = Physics(d0 / "FIELD.DATA", d0 / "CASE.DATA", s)
        logger.info(f"physics loss on: w_phys {a.w_phys}, dt in [{a.dt_phys_min}, {a.dt_phys_max}] days")
    virt = _Virtual(a.virtual, data, s, dev) if (phys is not None and a.virtual) else None
    # Norne's optimiser (conf/DECK_CONFIG.yaml): Adam, lr 1e-3, weight decay 1e-4, and the
    # exponential decay lr_0 * 0.95^(step / 1000)
    # learned field weights (uncertainty weighting, Kendall, Gal & Cipolla 2018): per field
    # lambda_i L_i + s_i with lambda_i = exp(-s_i), s_i trained with theta.  The + s_i term stops
    # lambda collapsing to 0; a field that stays hard to fit is weighted down.  Starts at Norne's
    # [2, 2, 1, 2]
    FIELDS = list(NORNE_W)
    log_var = torch.nn.Parameter(torch.tensor([-math.log(NORNE_W[k_]) for k_ in FIELDS], device=dev),
                                 requires_grad=a.loss_weights == "learned")
    # Norne's optimiser (seq_misc_operation_1.py): AdamW, betas (0.9, 0.999), weight decay 1e-4 on
    # the weight matrices only -- biases, norms and embeddings undecayed (create_param_groupss)
    def norne_param_groups(mods, weight_decay):
        decay, no_decay = [], []
        for mod in mods:
            for name, prm in mod.named_parameters():
                if not prm.requires_grad:
                    continue
                low = name.lower()
                if prm.ndim < 2 or any(t_ in low for t_ in ("bias", "norm", "bn", "ln", "embed")):
                    no_decay.append(prm)
                else:
                    decay.append(prm)
        return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    # ---- rate proxies (--rate-proxy on): rock + controls -> producers' WOPR, WWPR, WGPR, WWCT, no
    # states (resopt.generic_ar.rate_proxy).  LSTM, 1D FNO and CCR, trained in the same run as the
    # flow maps and the states-route well models, each with its own learned weight
    rp_models, rp_tr, rp_va, rp_rows = {}, None, None, None
    if a.rate_proxy == "on":
        from . import rate_proxy as _rp
        rp_train = [x for d_ in data for x in _rp.run_samples(d_[0])]
        rp_val = [x for d_ in vdata for x in _rp.run_samples(d_[0])]
        rp_tr, rp_va = _rp._stack(rp_train, dev), _rp._stack(rp_val, dev)
        xs_, xd_, Y_, M_ = rp_tr
        rp_keep = {k_.strip() for k_ in a.rate_proxies.split(",") if k_.strip()}
        for bb_ in [b_ for b_ in ("lstm", "fno1d", "lstm_ar", "fno1d_ar") if b_ in rp_keep]:
            m_ = _rp.RateProxy(xs_.shape[1], xd_.shape[2], backbone=bb_.replace("_ar", ""), ar=bb_.endswith("_ar")).to(dev)
            with torch.no_grad():
                m_.xs_mu.copy_(xs_.mean(0)); m_.xs_sd.copy_(xs_.std(0).clamp(min=1e-6))
                fl_ = xd_.reshape(-1, xd_.shape[-1])
                m_.xd_mu.copy_(fl_.mean(0)); m_.xd_sd.copy_(fl_.std(0).clamp(min=1e-6))
                sc_ = torch.stack([torch.quantile(Y_[..., q_][M_[..., q_] > 0], 0.95) for q_ in range(_rp.NQ)]).clamp(min=1e-3)
                sc_[3] = 1.0
                m_.y_sc.copy_(sc_)
            rp_models[bb_] = m_
        Xr_, Yr_, Mr_ = _rp._rows(rp_train)
        vXr_, vYr_, vMr_ = _rp._rows(rp_val)
        on_ = Mr_[:, 0] > 0
        rp_rows = tuple(torch.tensor(v_, device=dev) for v_ in (Xr_[on_], Yr_[on_], vXr_, vYr_, vMr_))
        rp_dims = (xs_.shape[1], xd_.shape[2])
        if "ccr" in rp_keep:
            rp_models["ccr"] = CCRHead(Xr_.shape[1], _rp.NQ, n_clusters=8, deg=a.ccr_deg, device=dev, soft=True)
        if "ccr_ar" in rp_keep:  # autoregressive in the outputs: the previous predicted rates are an input, trained unrolled
            rp_models["ccr_ar"] = _rp.CCRSeq(xs_.shape[1], xd_.shape[2], deg=a.ccr_deg, device=dev)
        logger.info(f"rate proxies (rock + controls -> WOPR, WWPR, WGPR, WWCT): LSTM, 1D FNO, CCR (degree {a.ccr_deg}, "
                    f"soft), and LSTM, 1D FNO (causal) and CCR autoregressive (own previous rates, unrolled); {len(rp_train)} producer "
                    f"sequences to train, {len(rp_val)} to validate; learned weights")
    opt = torch.optim.AdamW(norne_param_groups([net, head, init_net] + ([head_l] if head_l is not None else [])
                                               + ([head_c] if head_c is not None else []) + list(rp_models.values()), 1e-4),
                            lr=a.lr, betas=(0.9, 0.999), eps=1e-8)
    # the physics weight is learned the same way: lambda_R L_R + s_R, lambda_R = exp(-s_R),
    # started at its balance point lambda_R = 1 / L_R on the first batch (so the residual's units,
    # a pore-volume fraction ~1e-4, need no hand-set weight)
    log_var_phys = torch.nn.Parameter(torch.zeros((), device=dev), requires_grad=a.loss_weights == "learned")
    # the Peaceman (labelled well data) weight too, from --w-well
    log_var_well = torch.nn.Parameter(torch.tensor(-math.log(max(a.w_well, 1e-6)), device=dev),
                                      requires_grad=a.loss_weights == "learned")
    # and the semigroup (time-step consistency) weight, from --w-semi: with a fixed 0.2 the growing
    # learned field weights swamped it and the map lost its accuracy at dt/2, dt/4
    log_var_semi = torch.nn.Parameter(torch.tensor(-math.log(max(a.w_semi, 1e-6)), device=dev),
                                      requires_grad=a.loss_weights == "learned")
    # --well-model both: learned weights of the four well terms (WELL_TERMS)
    log_var_wt = torch.nn.Parameter(torch.full((len(WELL_TERMS),), -math.log(max(a.w_well, 1e-6)), device=dev),
                                    requires_grad=a.loss_weights == "learned" and head_l is not None)
    log_var_nw = torch.nn.Parameter(torch.zeros((), device=dev), requires_grad=a.loss_weights == "learned" and a.near_well >= 0)
    # in-layer pressure anomaly and gradient losses (--p-layer), each its own learned weight
    # [pressure anomaly, pressure gradient, saturation anomaly, saturation gradient] (--s-layer)
    log_var_pl = torch.nn.Parameter(torch.zeros(6, device=dev),  # p, Sw, Sg x (anomaly, gradient)
                                    requires_grad=a.loss_weights == "learned" and (a.p_layer == "on" or a.s_layer == "on"))
    # one learned weight per rate proxy (lstm, fno1d, ccr)
    log_var_rp = torch.nn.Parameter(torch.zeros(6, device=dev), requires_grad=a.loss_weights == "learned" and bool(rp_models))
    RP_NAMES = ("lstm", "fno1d", "ccr", "lstm_ar", "fno1d_ar", "ccr_ar")
    rp_best = {"loss": {k_: float("inf") for k_ in RP_NAMES}, "state": {}, "epoch": {}}

    def rp_losses(train=True):
        """{name: loss} of the rate proxies, on the training (with grad) or validation sequences."""
        out_ = {}
        xs_, xd_, Y_, M_ = rp_tr if train else rp_va
        for k_ in [k_ for k_ in ("lstm", "fno1d", "lstm_ar", "fno1d_ar", "ccr_ar") if k_ in rp_models]:
            m_ = rp_models[k_]
            m_.train(train)
            out_[k_] = _rp._loss(m_, xs_, xd_, Y_, M_)
            if train and k_ == "ccr_ar":  # its classifier on the teacher-forced rows
                out_[k_] = out_[k_] + m_.ce(xs_, xd_, Y_, M_)
        if "ccr" not in rp_models:
            return out_
        h_ = rp_models["ccr"]
        h_.train(train)
        X_, Yc_, vX_, vY_, vM_ = rp_rows
        sc_ = (h_.y_hi - h_.y_lo).clamp(min=1e-6)
        if train:
            out_["ccr"] = (((h_(X_) - Yc_) / sc_) ** 2).mean() + h_.ce(X_, Yc_, torch.ones_like(Yc_[:, :1]))
        else:
            out_["ccr"] = ((((h_(vX_) - vY_) / sc_) ** 2) * vM_).sum() / vM_.sum().clamp(min=1.0)
        return out_
    phys_lam_init = [False]
    if a.loss_weights == "learned":
        opt.add_param_group({"params": [log_var, log_var_phys, log_var_well, log_var_semi, log_var_wt, log_var_nw,
                                        log_var_pl, log_var_rp], "lr": a.lr_weights,
                             "weight_decay": 0.0})
        logger.info(f"loss weights learned (uncertainty weighting, lr {a.lr_weights:g}): fields from "
                    f"{dict(zip(FIELDS, [NORNE_W[k_] for k_ in FIELDS]))}, physics from 1 / L_phys on the first batch, x trust {a.phys_trust:g}")
    # lr: exponential decay from lr to lr_final over the whole run (total steps set once the batches
    # are known); the learned loss weights keep their own constant lr
    total_steps = [1]
    decay_to = max(a.lr_final, 1e-12) / a.lr
    model_lr = lambda step: decay_to ** (min(step, total_steps[0]) / total_steps[0])  # noqa: E731
    sch = torch.optim.lr_scheduler.LambdaLR(opt, [model_lr, model_lr] + ([lambda step: 1.0]
                                                                         if a.loss_weights == "learned" else []))
    # AUTO unroll batches: runs with the same report times roll together
    p_max = float(max(r.state[:, 0].max() for r in train_runs))
    groups = {}
    for i, d_ in enumerate(data):
        groups.setdefault(tuple(np.round(d_[0].t, 6)), []).append(i)
    batches_of = lambda: [g[j:j + a.batch_runs] for g in groups.values()  # noqa: E731
                          for g in [list(np.random.permutation(g))] for j in range(0, len(g), a.batch_runs)]
    n_batches = len(batches_of())
    total_steps[0] = max(1, a.epochs * n_batches)
    logger.info(f"AdamW lr {a.lr:g} -> {a.lr_final:g} (exponential) over {total_steps[0]} steps "
                f"({a.epochs} epochs x {n_batches} batches)")
    logger.info(f"AUTO unroll as Norne: {len(data)} trajectories in {n_batches} batches of <= {a.batch_runs}, "
                f"TBPTT window K = {a.K}; saturations (hyperbolic): Norne's relative H1 + mean L2; pressure (elliptic): relative L2 + mean L2, "
                f"weights {NORNE_W}")
    hist = []
    t0 = time.time()

    def hub(a_, b_, d=1.0):  # Huber: quadratic within d, linear beyond (wild rolled-out rows)
        return torch.nn.functional.huber_loss(a_, b_, delta=d)

    def mloss(a_, b_, m):
        return (((a_ - b_) * m) ** 2).sum() / (m.sum() * a_.shape[1] + 1e-9)

    import logging
    every = max(1, a.log_every)
    grad_ckpt = a.grad_ckpt == "on" or (a.grad_ckpt == "auto" and a.K > 10)
    if grad_ckpt:
        logger.info(f"activation checkpointing in the unroll (K = {a.K}): states kept, steps recomputed in backward")
    prev_loss = None

    def _step_impl(st_, v_, q_, dt_, m_):
        return net.step(st_, v_, q_, dt_, m_)
    # validation rollouts step through PhysicsNeMo's no-grad evaluation capture, as Norne's
    # validation_step, with CUDA graphs (Norne: use_graphs=True).  A graph replays the tensors it
    # recorded, so every call copies its inputs into fixed buffers (gbuf) and every batch is padded
    # to the same size (rollout_errors); the output buffer is overwritten by the next replay, so
    # it is cloned.
    graphs = a.val_graphs == "on" and dev.type == "cuda"
    cap = StaticCaptureEvaluateNoGrad(model=net, logger=logger, use_amp=False, use_graphs=graphs)
    val_step = cap(_step_impl)
    gbuf = {}

    def val_step_static(*xs):
        if not graphs:
            return val_step(*xs)
        if not gbuf:
            gbuf["x"] = [x_.clone() for x_ in xs]
        for b_, x_ in zip(gbuf["x"], xs):
            b_.copy_(x_)
        if cap.iteration == cap.cuda_graph_warmup:
            # the graph is recorded on this call: with the training's activations cached, cuDNN would
            # free / allocate memory during the capture (not permitted) -- release the cache first
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return val_step(*gbuf["x"]).clone()

    @torch.no_grad()
    def rollout_errors(items, split=1, nb=4):
        """Full rollouts from the initial-state model for runs (run, static, u, q, mask), in
        batches of runs with the same report times (as training); per run the t = 0 RMSE and
        the per-step RMSE array (n,), each the RMSE of ``mloss``.  One GPU sync per batch."""
        res = [None] * len(items)
        grp = {}
        for i, it in enumerate(items):
            grp.setdefault(tuple(np.round(it[0].t, 6)), []).append(i)
        for idx in grp.values():
            for j in range(0, len(idx), nb):
                ii = idx[j:j + nb]
                n_real = len(ii)
                if graphs:  # one batch size for every call of the captured graph: pad with the last run
                    ii = ii + [ii[-1]] * (nb - len(ii))
                run0 = items[ii[0]][0]
                St = torch.stack([items[i][1] for i in ii])
                U = torch.stack([items[i][2] for i in ii], 1)
                Q = torch.stack([items[i][3] for i in ii], 1)
                M = torch.stack([items[i][4] for i in ii])
                den = M.sum((1, 2, 3, 4)) * U.shape[2] + 1e-9

                def rmse(v_, u_):
                    return torch.sqrt((((v_ - u_) * M) ** 2).sum((1, 2, 3, 4)) / den)
                n_act = M.sum((1, 2, 3, 4)) + 1e-9

                def rmse_fields(v_, u_):  # per field: pressure, water, oil (= -(dSw + dSg)), gas
                    d = (v_ - u_) * M
                    f = torch.stack([d[:, 0], d[:, 1], -(d[:, 1] + d[:, 2]), d[:, 2]], 1)
                    return torch.sqrt((f ** 2).sum((2, 3, 4)) / n_act[:, None])
                v = init_net(St)
                e0 = rmse(v, U[0])
                errs, ferrs = [], []
                for k in range(len(run0.t) - 1):
                    nsub = split * len(substeps(float(run0.t[k + 1] - run0.t[k]), 1e9, t0=run0.t[k]))
                    dt = torch.full((len(ii),), float(run0.t[k + 1] - run0.t[k]) / nsub, device=dev)
                    for _ in range(nsub):
                        v = val_step_static(St, v, Q[k], dt, M)
                    errs.append(rmse(v, U[k + 1]))
                    ferrs.append(rmse_fields(v, U[k + 1]))
                E = torch.stack(errs, 1).cpu().numpy()
                EF = torch.stack(ferrs, 1).mean(1).cpu().numpy()  # (B, 4): mean over the steps
                e0 = e0.cpu().numpy()
                for r_, i in enumerate(ii[:n_real]):
                    res[i] = (float(e0[r_]), E[r_], EF[r_])
        return res

    # ---- Norne's model saving (training_function.py): a best-so-far snapshot of every model by
    # training loss each epoch; the best models written at epoch 1, every 100 epochs and the last;
    # beside them a resumable checkpoint.pth (models, optimizer, scheduler, epoch)
    def snap(mod):
        return {k_: v_.detach().clone() for k_, v_ in mod.state_dict().items()}

    def model_dict(n_sd, h_sd, i_sd):
        return {"net": n_sd, "head": h_sd, "scales": s.to_dict(), "dt_max": dt_max,
                "head_arch": {"n_feat": head.n_feat, "n_out": head.n_out, "est": head.est, "on_col": head.on_col,
                              "backbone": head.backbone, "bounded": head.bounded, "drop": head.drop,
                              "fno_modes": head.fno_modes},
                "peaceman": head.pm.paths if head.pm is not None else None, "n_ctrl": N_CTRL,
                "init_net": i_sd, "init_arch": init_net.arch,
                "n_static": train_runs[0].static.shape[0], "width": a.width, "arch": net.arch,
                "grid": [train_runs[0].grid.nx, train_runs[0].grid.ny, train_runs[0].grid.nz],
                "history": hist}

    def extra_heads(b_):
        """The LSTM (and CCR) well models beside the 1D FNO (--well-model both / all)."""
        d_ = {"dt_first": float(a.dt_first)}
        if head_l is not None:
            d_ |= {"head_lstm": b_.get("head_lstm"),
                   "head_arch_lstm": {"n_feat": head_l.n_feat, "n_out": head_l.n_out, "est": head_l.est,
                                      "on_col": head_l.on_col, "backbone": "lstm", "bounded": head_l.bounded,
                                      "drop": head_l.drop}}
        if head_c is not None:
            d_ |= {"head_ccr": b_.get("head_ccr"), "head_arch_ccr": head_c.arch()}
        if rp_models:  # the rate proxies at their own best validation epochs
            d_ |= {"rate_proxy": {"state": dict(rp_best["state"]), "epoch": dict(rp_best["epoch"]),
                                  "validation_loss": {k_: v_ for k_, v_ in rp_best["loss"].items() if k_ in rp_models},
                                  **({"ccr_arch": rp_models["ccr"].arch()} if "ccr" in rp_models else {}),
                                  **({"ccr_ar_arch": rp_models["ccr_ar"].arch()} if "ccr_ar" in rp_models else {}),
                                  "n_static": rp_dims[0], "n_dyn": rp_dims[1]}}
        return d_

    def snap_all(ep_):
        return {"net": snap(net), "head": snap(head), "head_lstm": snap(head_l) if head_l is not None else None,
                "head_ccr": snap(head_c) if head_c is not None else None, "init_net": snap(init_net), "epoch": ep_}

    ck_path = Path(a.out).with_name(Path(a.out).stem + "_checkpoint.pth")
    best_cost, best = float("inf"), None
    start_ep = 0
    if a.resume and ck_path.exists():  # Norne: load_checkpoint -> carry on from the saved epoch
        ck = torch.load(ck_path, map_location=dev, weights_only=False)
        net.load_state_dict(ck["net"]); head.load_state_dict(ck["head"]); init_net.load_state_dict(ck["init_net"])
        if head_l is not None and ck.get("head_lstm") is not None:
            head_l.load_state_dict(ck["head_lstm"])
        for k_, m_ in rp_models.items():
            if (ck.get("rate_proxy_now") or {}).get(k_) is not None:
                m_.load_state_dict(ck["rate_proxy_now"][k_])
        if ck.get("rp_best") is not None and rp_models:
            rp_best.update(ck["rp_best"])
        if ck.get("log_var_rp") is not None:
            log_var_rp.data.copy_(ck["log_var_rp"].to(dev))
        if head_c is not None and ck.get("head_ccr") is not None:
            head_c.load_state_dict(ck["head_ccr"])
        if ck.get("log_var_pl") is not None:
            lv_ = ck["log_var_pl"].to(dev)
            log_var_pl.data[:lv_.numel()] = lv_
        opt.load_state_dict(ck["optimizer_state_dict"]); sch.load_state_dict(ck["scheduler_state_dict"])
        start_ep, best_cost, best = ck["epoch"], ck["best_cost"], ck["best"]
        if "log_var" in ck:
            log_var.data.copy_(ck["log_var"].to(dev))
        if "log_var_phys" in ck:
            log_var_phys.data.copy_(ck["log_var_phys"].to(dev))
            phys_lam_init[0] = True
        if "log_var_well" in ck:
            log_var_well.data.copy_(ck["log_var_well"].to(dev))
        if ck.get("log_var_wt") is not None:
            log_var_wt.data.copy_(ck["log_var_wt"].to(dev))
            _cap_pc(log_var_wt)
        if ck.get("log_var_nw") is not None:
            log_var_nw.data.copy_(ck["log_var_nw"].to(dev))
        if "log_var_semi" in ck:
            log_var_semi.data.copy_(ck["log_var_semi"].to(dev))
        hist[:] = ck["history"]
        prev_loss = ck.get("prev_loss")
        logger.info(f"resumed from {ck_path} at epoch {start_ep} (best training loss {best_cost:.4e})")

    well_cache = {}  # run -> (labels, mask, well features from the NVRS states)
    if head_c is not None and start_ep == 0:
        # CCR's clusters, experts and classifier from the training rows (well, step) of the NVRS
        # states and NVRS well data, before the joint training refines them
        Xs, Ys = [], []
        with torch.no_grad():
            for run_b, st_b_, u_b, q_b, *_r in data:
                if not run_b.wells:
                    continue
                Y_, M_ = head_targets_seq(run_b, s, dev)
                f_ = well_features_seq(u_b[1:], st_b_, run_b.wells, q_b, s, run_b, head.pm).detach()
                well_cache[id(run_b)] = (Y_, M_, f_)
                sel = M_[..., 0] > 0
                Xs.append(f_[sel]); Ys.append(Y_[sel])
        Xs, Ys = torch.cat(Xs), torch.cat(Ys)
        k_used = head_c.fit(Xs, Ys)
        acc = head_c.fit_classifier(Xs, Ys)
        with torch.no_grad():
            r_ = head_c(Xs) - Ys
        logger.info(f"CCR fitted on {len(Xs)} (well, step) rows: {k_used} clusters per output, degree-{head_c.deg} experts "
                    f"({head_c.P} terms), classifier accuracy {acc:.3f}, start MSE {float((r_ ** 2).mean()):.4e}")
    if "ccr_ar" in rp_models and start_ep == 0:
        k2_, acc2_ = rp_models["ccr_ar"].fit(*rp_tr)
        logger.info(f"rate proxy CCR (autoregressive) fitted on the NVRS previous rates: {k2_} clusters per output, "
                    f"{rp_models['ccr_ar'].h.P} terms, classifier accuracy {acc2_:.3f}")
    if "ccr" in rp_models and start_ep == 0:
        k_used = rp_models["ccr"].fit(rp_rows[0], rp_rows[1])
        acc_ = rp_models["ccr"].fit_classifier(rp_rows[0], rp_rows[1])
        logger.info(f"rate proxy CCR fitted on {len(rp_rows[0])} (producer, step) rows: {k_used} clusters per output, "
                    f"degree-{a.ccr_deg} experts ({rp_models['ccr'].P} terms), classifier accuracy {acc_:.3f}")
    prof = {}
    _pt = [time.time()]

    def tick(name):  # --profile: wall time per part of the epoch
        if a.profile:
            torch.cuda.synchronize(dev)
            now = time.time()
            prof[name] = prof.get(name, 0.0) + now - _pt[0]
            _pt[0] = now
    for ep in range(start_ep, a.epochs):
        net.train()
        head.train()
        if head_l is not None:
            head_l.train()
        init_net.train()
        from_init = ep >= int(a.init_warmup * a.epochs)
        tot = {"pressure": 0.0, "water": 0.0, "oil": 0.0, "gas": 0.0, "init": 0.0, "semi": 0.0, "well": 0.0,
               "phys": 0.0, "total": 0.0}
        # Norne logs every epoch (epoch_alert_freq=1); here the console shows every ``--log-every``
        # epochs (and the first and last), MLflow still gets every epoch
        report = ep == 0 or (ep + 1) % every == 0 or ep == a.epochs - 1
        for ns in ("train", "validation"):
            logging.getLogger(ns).setLevel(logging.INFO if report else logging.WARNING)
        with LaunchLogger("train", epoch=ep + 1, num_mini_batch=n_batches, epoch_alert_freq=every) as log:
            for bidx in batches_of():
                runs_b = [data[i] for i in bidx]
                run0 = runs_b[0][0]
                B = len(runs_b)
                stB = torch.stack([d_[1] for d_ in runs_b])           # (B, S, Z, X, Y)
                uB = torch.stack([d_[2] for d_ in runs_b], 1)         # (n+1, B, 3, Z, X, Y)
                qB = torch.stack([d_[3] for d_ in runs_b], 1)         # (n, B, Q, Z, X, Y)
                mb = runs_b[0][4][None]                               # (1, 1, Z, X, Y), same grid
                pwB = torch.stack([well_pweight(d_[0], d_[4]) for d_ in runs_b]) if a.w_well_p > 0 else None
                nwB = torch.stack([near_well_mask(d_[0], d_[4]) for d_ in runs_b]) if a.near_well >= 0 else None
                nw_dev = torch.zeros((), device=dev)
                pl_dev = torch.zeros(6, device=dev)
                # Norne (train.py:304): n_cells = nz * nx * ny -- grid cells only, NOT times the batch;
                # loss_window.backward() on the raw sum; "/ steppi" and "/ num_chunks" are logging only
                # per sample: the mean-L2 term over cells AND runs of the batch (Norne sums over the
                # batch; here every loss is a per-run average, comparable across batch sizes)
                n_cells = float(mb.sum()) * B
                n = uB.shape[0] - 1
                tick("data")
                opt.zero_grad()
                # ---- initial-state model against the simulated t = 0: masked mean square error.
                # Not Norne's relative H1 here -- the t = 0 fields are near-flat (Sg = 0 everywhere,
                # p hydrostatic), so dividing by their gradient norm blows the loss up
                v0 = init_net(stB)
                l_init = mloss(v0, uB[0], mb)
                if bool(torch.isfinite(l_init)):
                    l_init.backward()
                # ---- Norne AUTO unroll: from t = 0 on the model's own predictions, TBPTT window K;
                # once the initial-state model has warmed up, t = 0 is its prediction (state 1 is
                # then the flow map's step from it, as at inference)
                v = v0.detach() if from_init else uB[0]
                if np.random.rand() < a.noise_prob:
                    v = v + a.noise_std * torch.randn_like(v) * mb
                window = 0.0
                fl_dev = {k_: torch.zeros((), device=dev) for k_ in NORNE_W}  # on the GPU: no sync per step
                v_seq = []  # the rollout's own (detached) states, for the well model
                ok = True
                # finer time steps: in a fraction of the batches every report step is taken as two
                # random sub-steps (a, dt - a) and the state is still matched to NVRS at the report
                # time -- the map is trained at steps shorter than the reports (dt/2, dt/4 at use)
                split_b = np.random.rand() < a.split_prob

                def two_steps(st_, v_, q_, dt_, m_, fr_):
                    return net.step(st_, net.step(st_, v_, q_, dt_ * fr_, m_), q_, dt_ * (1 - fr_), m_)
                for x in range(n):
                    dt = torch.full((B,), float(run0.t[x + 1] - run0.t[x]), device=dev)
                    hs_ = substeps(float(run0.t[x + 1] - run0.t[x]), 1e9, t0=run0.t[x])
                    if len(hs_) > 1:
                        # the first step from t = 0 in sub-steps (--dt-first), as at inference
                        for h_ in hs_:
                            dth = torch.full((B,), h_, device=dev)
                            if grad_ckpt:
                                v = torch.utils.checkpoint.checkpoint(net.step, stB, v, qB[x], dth, mb, use_reentrant=False)
                            else:
                                v = net.step(stB, v, qB[x], dth, mb)
                    elif split_b:
                        fr = torch.rand(B, device=dev) * 0.6 + 0.2
                        if grad_ckpt:
                            v = torch.utils.checkpoint.checkpoint(two_steps, stB, v, qB[x], dt, mb, fr, use_reentrant=False)
                        else:
                            v = two_steps(stB, v, qB[x], dt, mb, fr)
                    elif grad_ckpt:  # long TBPTT windows: keep only the states, recompute each step in backward
                        v = torch.utils.checkpoint.checkpoint(net.step, stB, v, qB[x], dt, mb, use_reentrant=False)
                    else:
                        v = net.step(stB, v, qB[x], dt, mb)
                    fl = field_losses(v, uB[x + 1], mb, s, p_max, n_cells, w=ONE_W, pw=pwB)
                    lam = torch.exp(-log_var)
                    ew = 1.0 + a.early_weight * math.exp(-x)  # early report steps weigh more
                    step_loss = sum(ew * lam[i_] * fl[k_] + log_var[i_] for i_, k_ in enumerate(FIELDS))
                    if a.p_layer == "on":
                        l_an, l_gr = layer_pressure_losses(v, uB[x + 1], mb, s)
                        lpl = torch.exp(-log_var_pl)
                        step_loss = step_loss + ew * (lpl[0] * l_an + lpl[1] * l_gr) + log_var_pl[:2].sum()
                        pl_dev[:2] = pl_dev[:2] + torch.stack([l_an.detach(), l_gr.detach()]).nan_to_num(0.0, 0.0, 0.0)
                    if a.s_layer == "on":  # the same in-layer structure for Sw and Sg, each with its own weights
                        sl = torch.stack(layer_saturation_losses(v, uB[x + 1], mb))
                        lpl = torch.exp(-log_var_pl)
                        step_loss = step_loss + ew * (lpl[2:] * sl).sum() + log_var_pl[2:].sum()
                        pl_dev[2:] = pl_dev[2:] + sl.detach().nan_to_num(0.0, 0.0, 0.0)
                    if nwB is not None:
                        # near-well loss: the well rates hang on the drawdown and the saturations there
                        d2 = (v - uB[x + 1]) ** 2 * nwB
                        l_nw = d2.sum() / (nwB.sum() * 3).clamp(min=1.0)
                        step_loss = step_loss + (torch.exp(-log_var_nw) * l_nw + log_var_nw
                                                 if a.loss_weights == "learned" else a.w_well * l_nw)
                        nw_dev = nw_dev + torch.nan_to_num(l_nw.detach(), nan=0.0, posinf=0.0, neginf=0.0)
                    v_seq.append(v.detach())
                    for k_ in fl:
                        fl_dev[k_] = fl_dev[k_] + torch.nan_to_num(fl[k_].detach(), nan=0.0, posinf=0.0, neginf=0.0)
                    window = window + step_loss
                    if (x + 1) % a.K == 0 or x == n - 1:  # Norne: is_window_end -> loss_window.backward()
                        # Norne's nan / inf guard, once per window (one GPU sync, not one per step)
                        if bool(torch.isfinite(window)):
                            window.backward()
                        else:
                            ok = False
                        window = 0.0
                        v = v.detach()
                # logged and used for the best model with Norne's fixed weights, so the training loss
                # stays comparable between epochs while the learned weights move
                fl_sum = {k_: NORNE_W[k_] * float(v_) for k_, v_ in fl_dev.items()}
                tot["near_well"] = tot.get("near_well", 0.0) + float(nw_dev) / n
                if a.p_layer == "on":
                    pl_ = (pl_dev / n).tolist()
                    tot["p_layer"] = tot.get("p_layer", 0.0) + pl_[0]
                    tot["p_grad"] = tot.get("p_grad", 0.0) + pl_[1]
                if a.s_layer == "on":
                    pl_ = (pl_dev / n).tolist()
                    for j_, k_ in enumerate(("sw_layer", "sw_grad", "sg_layer", "sg_grad")):
                        tot[k_] = tot.get(k_, 0.0) + pl_[2 + j_]
                tick("init+unroll")
                l_auto = sum(fl_sum.values()) / n
                # ---- the dt extras on one-step pairs from the first run of the batch (resopt's
                # time-step generalisation; not in Norne): semigroup and super-step consistency
                run, st, u, q, m, ps = runs_b[0]
                stb = st[None]
                idx = np.random.permutation(len(ps))[: min(len(ps), a.pair_batch)]
                k0 = torch.tensor([ps[i][0] for i in idx], device=dev)
                dts = torch.tensor([ps[i][2] for i in idx], device=dev, dtype=torch.float32)
                Bp = len(idx)
                st_b = stb.expand(Bp, -1, -1, -1, -1)
                frac = torch.rand(Bp, device=dev) * 0.9 + 0.05
                long_ = net.step(st_b, u[k0], q[k0], dts, mb)
                short = net.step(st_b, net.step(st_b, u[k0], q[k0], dts * frac, mb), q[k0], dts * (1 - frac), mb)
                l_semi = mloss(long_, short, mb)
                l_sup = torch.tensor(0.0, device=dev)
                if a.w_super > 0:
                    with torch.no_grad():
                        two = net.step(st_b, net.step(st_b, u[k0], q[k0], dts, mb), q[k0], dts, mb)
                    l_sup = mloss(net.step(st_b, u[k0], q[k0], 2 * dts, mb), two, mb)
                tick("semigroup")
                # ---- well model as Norne's Peaceman (W1 = 0.8 NVRS states, W2 = 0.2 rollout), sequence to sequence over the
                # whole schedule (Norne's 1D FNO): from the true states and from the AUTO rollout's
                # own (detached) states, every run of the batch
                l_well = torch.tensor(0.0, device=dev)
                l_terms = {k_: torch.tensor(0.0, device=dev) for k_ in WELL_TERMS}
                n_well_runs = 0
                if len(v_seq) == n:
                    Vs = torch.stack(v_seq)  # (n, B, 3, Z, X, Y)
                    for b_, (run_b, st_b_, u_b, q_b, *_r) in enumerate(runs_b):
                        if not run_b.wells:
                            continue
                        # labels and the true-state features are data: computed once per run, cached
                        key = id(run_b)
                        if key not in well_cache:
                            Y_, M_ = head_targets_seq(run_b, s, dev)
                            well_cache[key] = (Y_, M_, well_features_seq(u_b[1:], st_b_, run_b.wells, q_b, s,
                                                                         run_b, head.pm).detach())
                        Y, Mw, f_true = well_cache[key]
                        if float(Mw.sum()) == 0:
                            continue
                        # Norne: loss_func(pred, Y, "peaceman", cfg.loss.weights.Y = 1, p=2), masked
                        f_roll = well_features_seq(Vs[:, b_], st_b_, run_b.wells, q_b, s, run_b, head.pm)
                        # Norne's loss_func (sum of squares), per open (well, step, output) entry
                        n_ent = (Mw.sum() * Y.shape[-1]).clamp(min=1.0)
                        n_well_runs += 1
                        for hn_, h_ in (("fno1d", head), ("lstm", head_l), ("ccr", head_c)):
                            if h_ is None:
                                continue
                            # trained on X = the features of the NVRS states and Y = the NVRS-CUDA well
                            # data only (user, 2026-12-04); the rollout-state error is logged, no gradient
                            if hn_ == "ccr":
                                # experts on their k-means cluster (from the NVRS label), classifier by
                                # cross-entropy; the logged rollout loss routes by the classifier
                                o_true = h_(f_true, y=Y)
                                l_ce = h_.ce(f_true, Y, Mw)
                                tot["well_ccr_ce"] = tot.get("well_ccr_ce", 0.0) + _f(l_ce)
                                if a.ccr_roll > 0:
                                    # also X = the features of the surrogate's own states (detached: the
                                    # surrogate is not pulled by the well data), Y = NVRS, so CCR's
                                    # clusters and classifier see the inputs it gets at inference
                                    f_r = f_roll.detach()
                                    # the inference path itself (soft mixture with the classifier's
                                    # weights) on the surrogate states, plus the classifier's CE
                                    l_r = loss_func(h_(f_r) * Mw, Y * Mw, 1.0) / n_ent + h_.ce(f_r, Y, Mw)
                                    l_ce = l_ce + a.ccr_roll * l_r
                                    tot["well_ccr_surr"] = tot.get("well_ccr_surr", 0.0) + _f(l_r)
                            else:
                                o_true = h_(f_true)
                                l_ce = None
                            l_true = loss_func(o_true * Mw, Y * Mw, 1.0) / n_ent
                            with torch.no_grad():
                                o_roll = h_(f_roll)
                                l_prev = loss_func(o_roll * Mw, Y * Mw, 1.0) / n_ent
                            l_h = l_true
                            if l_ce is not None:
                                l_h = l_h + l_ce
                            # Peaceman consistency: the analytical NVRS well report (peaceman.py,
                            # nvrs_rates) on the same states, against what the network predicts
                            l_terms[hn_] = l_terms[hn_] + l_h
                            if a.well_pc == "on" and f"{hn_}_pc" in l_terms:
                                l_pc = (0.95 * loss_func(o_true * Mw, f_true[..., EST] * Mw, 1.0)
                                        + 0.05 * loss_func(o_roll * Mw, f_roll[..., EST] * Mw, 1.0)) / n_ent
                                l_terms[f"{hn_}_pc"] = l_terms[f"{hn_}_pc"] + l_pc
                                tot[f"well_{hn_}_pc"] = tot.get(f"well_{hn_}_pc", 0.0) + _f(l_pc)
                            l_well = l_well + l_h
                            # logged data loss: the fit to Y only (CCR's classifier CE is logged apart)
                            tot[f"well_{hn_}"] = tot.get(f"well_{hn_}", 0.0) + _f(l_true)
                            tot[f"well_{hn_}_rollout"] = tot.get(f"well_{hn_}_rollout", 0.0) + _f(l_prev)
                    l_well = l_well / max(1, n_well_runs)  # mean over the runs of the batch
                    l_terms = {k_: v_ / max(1, n_well_runs) for k_, v_ in l_terms.items()}
                if head.backbone == "peaceman":  # nothing to learn: the raw Peaceman error is a diagnostic
                    l_well = l_well.detach()
                tick("well_fwd")
                l_phys = torch.tensor(0.0, device=dev)
                if phys is not None:
                    def dtp(n_):
                        lo, hi = math.log(a.dt_phys_min), math.log(a.dt_phys_max)
                        return torch.exp(torch.empty(n_, device=dev).uniform_(lo, hi))
                    kp = torch.tensor(np.random.randint(0, n, size=min(Bp, 4)), device=dev)
                    hp = dtp(len(kp))
                    stp = stb.expand(len(kp), -1, -1, -1, -1)
                    l_phys = phys.loss(stp, u[kp], net.step(stp, u[kp], q[kp], hp, mb), q[kp], hp)[0]
                    if virt is not None and ep >= int(0.2 * a.epochs):  # virtual inputs once the map has warmed up
                        vs, vu, vq = virt.batch(net, a.virtual_batch, init=init_net if from_init else None)
                        hv = dtp(len(vs))
                        l_phys = l_phys + phys.loss(vs, vu, net.step(vs, vu, vq, hv, vs[:, -1:]), vq, hv)[0]
                tick("physics_fwd")
                if head.backbone == "peaceman":
                    w_well_t = torch.zeros((), device=dev)
                    w_semi_t = (torch.exp(-log_var_semi) * l_semi + log_var_semi if a.loss_weights == "learned"
                                else a.w_semi * l_semi)
                elif a.loss_weights == "learned" and head_l is not None:
                    # two well models, each with a data loss (NVRS well data) and a Peaceman-
                    # consistency loss (the analytical NVRS well report): four learned weights
                    w_well_t = sum(torch.exp(-log_var_wt[i_]) * l_terms[k_] + log_var_wt[i_]
                                   for i_, k_ in enumerate(WELL_TERMS)
                                   if a.well_pc == "on" or not k_.endswith("_pc"))
                    w_semi_t = torch.exp(-log_var_semi) * l_semi + log_var_semi
                elif a.loss_weights == "learned":  # learned Peaceman and semigroup weights (uncertainty weighting)
                    w_well_t = torch.exp(-log_var_well) * l_well + log_var_well
                    w_semi_t = torch.exp(-log_var_semi) * l_semi + log_var_semi
                else:
                    w_well_t = a.w_well * l_well
                    w_semi_t = a.w_semi * l_semi
                extra = w_semi_t + a.w_super * l_sup + w_well_t
                if rp_models:  # the rate proxies, each lambda L + s (uncertainty weighting)
                    l_rp = rp_losses(True)
                    lrp_ = torch.exp(-log_var_rp)
                    extra = extra + sum(lrp_[i_] * l_rp[k_] + log_var_rp[i_] for i_, k_ in enumerate(RP_NAMES) if k_ in l_rp)
                    for k_ in [k_ for k_ in RP_NAMES if k_ in l_rp]:
                        tot[f"rp_{k_}"] = tot.get(f"rp_{k_}", 0.0) + _f(l_rp[k_])
                if bool(torch.isfinite(extra)):
                    extra.backward()
                else:
                    ok = False
                # ---- physics: gradient-balanced.  The residual is a pore-volume fraction per short
                # step (~1e-4), so a fixed weight leaves its gradient ~1e-7 of the data gradient --
                # inactive.  Its gradient is rescaled to w_phys x the data gradient's norm on the
                # flow map (ramped in over the first 20 % of epochs), so lambda_R is where the
                # theory needs it (lambda_R >= lambda_R*), whatever the residual's units
                tick("extra_bwd")
                w_eff = 0.0
                if a.loss_weights == "learned" and a.phys_weighting == "learned" and phys is not None                         and bool(torch.isfinite(l_phys)) and l_phys.requires_grad:
                    # learned physics weight (uncertainty weighting), as the field weights
                    if not phys_lam_init[0]:
                        log_var_phys.data.fill_(float(torch.log(l_phys.detach().clamp(min=1e-20))))
                        phys_lam_init[0] = True
                    # x phys_trust: the NVRS data are trusted more than the residual (an approximation:
                    # Stone II, one implicit step); the learned weight still sorts out the units
                    (a.phys_trust * (torch.exp(-log_var_phys) * l_phys + log_var_phys)).backward()
                    w_eff = float(a.phys_trust * torch.exp(-log_var_phys))
                elif phys is not None and bool(torch.isfinite(l_phys)) and l_phys.requires_grad:
                    fp = [p_ for p_ in net.parameters() if p_.requires_grad]
                    gd = torch.sqrt(sum((p_.grad ** 2).sum() for p_ in fp if p_.grad is not None))
                    gph = torch.autograd.grad(l_phys, fp, allow_unused=True)
                    gp = torch.sqrt(sum((g_ ** 2).sum() for g_ in gph if g_ is not None))
                    ramp = min(1.0, (ep + 1) / max(1.0, a.phys_ramp * a.epochs))
                    # --phys-weighting gradient: the trust scales the balanced pull (0.1 = a tenth of
                    # the data gradient), so the physics never fades because its residual is large
                    trust = a.phys_trust if a.phys_weighting == "gradient" else 1.0
                    w_eff = float(a.w_phys * trust * ramp * gd / (gp + 1e-20))
                    for p_, g_ in zip(fp, gph):
                        if g_ is not None:
                            p_.grad = g_ * w_eff if p_.grad is None else p_.grad + g_ * w_eff
                tick("physics_bwd")
                tot["w_phys_eff"] = tot.get("w_phys_eff", 0.0) + w_eff
                # logged / best-model loss with the fixed reference weights (Norne's fields, --w-well),
                # so it stays comparable between epochs while the learned weights move
                w_well_ref = 0.0 if head.backbone == "peaceman" else a.w_well
                loss = l_auto + _f(a.w_semi * l_semi + a.w_super * l_sup + w_well_ref * l_well) + _f(l_init)
                if dist is not None:
                    # every rank reduces, finite loss or not, so none can deadlock
                    params = list(net.parameters()) + list(head.parameters()) + list(init_net.parameters())
                    for p_ in params:
                        if p_.grad is None:
                            p_.grad = torch.zeros_like(p_)
                    # one flat reduction through the host: gloo (Windows) cannot reduce CUDA tensors
                    cnt = torch.tensor([1.0])
                    dist.all_reduce(cnt)
                    flat = torch.cat([p_.grad.reshape(-1) for p_ in params]).cpu()
                    dist.all_reduce(flat)
                    flat = flat.to(dev) / max(float(cnt), 1.0)
                    o_ = 0
                    for p_ in params:
                        n_ = p_.grad.numel()
                        p_.grad.copy_(flat[o_:o_ + n_].view_as(p_.grad))
                        o_ += n_
                opt.step()   # Norne: one optimizer.step() and scheduler.step() per batch, no clipping
                _cap_pc(log_var_wt)
                sch.step()
                tick("opt")
                for k_ in fl_sum:
                    tot[k_] += fl_sum[k_] / n
                tot["semi"] += _f(l_semi); tot["well"] += _f(l_well); tot["phys"] += _f(l_phys)
                tot["init"] += _f(l_init)
                tot["total"] += _f(loss)
            nb = max(1, n_batches)
            # the total only here; every component has its own logger (after validation)
            log.log_epoch({"training_loss": tot["total"] / nb})
            cur = tot["total"] / nb
            if prev_loss is not None:
                log.log_epoch({"Loss increased by" if cur > prev_loss else "Loss decreased by ": abs(cur - prev_loss)})
            prev_loss = cur
            log.log_epoch({"Learning Rate": opt.param_groups[0]["lr"]})
            # Norne: keep the best-so-far models by training loss (--select training); with --select
            # combined the choice is made after validation, below
            forward_model_log = {}
            if a.select == "training" and best_cost > cur:
                forward_model_log["model saved"] = 1
                forward_model_log["current_best_cost"] = best_cost
                forward_model_log["current_epoch_cost"] = cur
                best_cost = cur
                best = snap_all(ep + 1)
            elif a.select == "training":
                forward_model_log["model NOT saved"] = 0
                forward_model_log["current_best_cost"] = best_cost
                forward_model_log["current_epoch_cost"] = cur
            if forward_model_log:
                log.log_epoch(forward_model_log)
        # validation: full rollout from the initial state with the run's own schedule
        if rank != 0:
            # rank 0 decides early stopping after its validation: follow it, or this rank would wait
            # forever in the next all-reduce once rank 0 has stopped
            if dist is not None:
                flag = torch.zeros(1)  # host tensor (gloo)
                dist.broadcast(flag, 0)
                if float(flag) > 0:
                    break
            continue
        last = ep == a.epochs - 1
        tick("log+save")
        init_net.eval()
        with torch.no_grad():
            verr, vin, vout, vref, vinit, vfield = [], [], [], {2: [], 4: []}, [], []
            # dt/2 every epoch when the best model is chosen on it, dt/4 at the end
            for split in ([1, 2, 4] if last else ([1, 2] if a.select == "combined" else [1])):
                # validation rolls from the initial-state model, as inference
                for (run, *_), (e0, E, EF) in zip(vdata, rollout_errors(vdata, split)):
                    nh = horizon(run)
                    if split == 1:
                        vfield.append(EF)
                        vinit.append(e0)
                        verr.append(E[-1])
                        vin.append(np.mean(E[:nh]) if nh > 0 else np.nan)
                        vout.append(np.mean(E[nh:]) if nh < len(E) else np.nan)
                    else:
                        vref[split].append(np.mean(E))
        h = {"epoch": ep, **{k: v / len(data) for k, v in tot.items()}, "val_rollout_rmse": float(np.mean(verr)),
             "val_rmse_in_horizon": float(np.nanmean(vin)) if vin else None,
             "val_rmse_beyond_horizon": float(np.nanmean(vout)) if any(np.isfinite(vout)) else None}
        if vref[2]:
            h["val_rmse_dt_half"] = float(np.mean(vref[2]))
        if last:
            h["val_rmse_dt_half"] = float(np.mean(vref[2])) if vref[2] else None
            h["val_rmse_dt_quarter"] = float(np.mean(vref[4])) if vref[4] else None
            logger.info(f"time-step generalisation: rollout RMSE in horizon {h['val_rmse_in_horizon']:.4f}"
                        + (f", beyond it {h['val_rmse_beyond_horizon']:.4f}" if h['val_rmse_beyond_horizon'] is not None else "")
                        + f"; at dt/2 {h['val_rmse_dt_half']:.4f}, dt/4 {h['val_rmse_dt_quarter']:.4f}")
        with torch.no_grad():  # the same rollout metric on training runs: train vs validation gap
            h["train_rmse_rollout"] = float(np.mean([np.mean(E) for _e0, E, _ef in
                                                     rollout_errors([d_[:5] for d_ in data])]))
        hist.append(h)
        # best model by the combined rollout error: training runs and validation runs (at the report
        # step and at dt/2), so neither over-fitting the training runs nor a map that only works at
        # the report step is picked
        if a.select == "combined":
            v_parts = [x_ for x_ in (h.get("val_rmse_in_horizon"), h.get("val_rmse_dt_half")) if x_ is not None
                       and np.isfinite(x_)]
            v_score = float(np.mean(v_parts)) if v_parts else float(np.mean(verr))
            score = 0.5 * (h["train_rmse_rollout"] + v_score)
            h["selection_score"] = score
            if np.isfinite(score) and score < best_cost:
                best_cost = score
                best = snap_all(ep + 1)
                logger.info(f"epoch {ep + 1}: best model (selection score {score:.4f} = 0.5 x (training runs "
                            f"{h['train_rmse_rollout']:.4f} + validation {v_score:.4f}))")
        # early stopping: the best score now against the best PATIENCE epochs ago
        h["best_cost"] = float(best_cost)
        stop = False
        if a.patience > 0 and len(hist) > a.patience:
            ref = hist[-1 - a.patience].get("best_cost")
            if ref is not None and np.isfinite(ref) and np.isfinite(best_cost) and best_cost > (1 - a.min_delta) * ref:
                stop = True
                logger.info(f"early stopping at epoch {ep + 1}: best score {best_cost:.4f} (epoch {best['epoch']}) "
                            f"improved {(1 - best_cost / ref) * 100:.2f} % over the last {a.patience} epochs "
                            f"(< {a.min_delta * 100:g} %)")
        tick("validation")
        with LaunchLogger("validation", epoch=ep + 1, epoch_alert_freq=every) as vlog:
            h["val_rmse_initial_state"] = float(np.mean(vinit))
            vd = {"validation_initial_state_rmse": h["val_rmse_initial_state"],
                  "training_runs_rollout_rmse": h["train_rmse_rollout"],
                  "validation_rollout_rmse": h["val_rollout_rmse"]}
            if h["val_rmse_in_horizon"] is not None:
                vd["validation_rmse_in_horizon"] = h["val_rmse_in_horizon"]
            if h["val_rmse_beyond_horizon"] is not None:
                vd["validation_rmse_beyond_horizon"] = h["val_rmse_beyond_horizon"]
            vlog.log_epoch(vd)
        # ---- the training loss dissected: one logger per component (its own console line and
        # MLflow namespace): training loss, weight, and for the fields the validation RMSE
        vf = np.mean(vfield, 0) if vfield else None
        comps = {}
        for i_, k_ in enumerate(FIELDS):
            fi = {"pressure": 0, "water": 1, "oil": 2, "gas": 3}[k_]
            comps[k_] = {f"{k_}_training_loss": tot[k_] / nb,
                         f"{k_}_loss_weight": float(torch.exp(-log_var[i_]))}
            if vf is not None:
                comps[k_][f"{k_}_validation_rmse"] = float(vf[fi])
        for hn_ in ("fno1d", "lstm", "ccr"):
            if f"well_{hn_}_rollout" in tot:
                d_ = {f"{hn_}_rollout_states_loss": tot[f"well_{hn_}_rollout"] / nb}
                if f"well_{hn_}" in tot:
                    i_ = WELL_TERMS.index(hn_)
                    d_[f"{hn_}_data_loss"] = tot[f"well_{hn_}"] / nb
                    d_[f"{hn_}_data_weight"] = float(torch.exp(-log_var_wt[i_]))
                    if f"well_{hn_}_pc" in tot:
                        d_[f"{hn_}_peaceman_loss"] = tot[f"well_{hn_}_pc"] / nb
                        d_[f"{hn_}_peaceman_weight"] = float(torch.exp(-log_var_wt[i_ + 1]))
                    if f"well_{hn_}_ce" in tot:
                        d_[f"{hn_}_classifier_ce"] = tot[f"well_{hn_}_ce"] / nb
                    if f"well_{hn_}_surr" in tot:  # CCR on the surrogate-state features (fit + CE)
                        d_[f"{hn_}_surrogate_states_loss"] = tot[f"well_{hn_}_surr"] / nb
                comps[f"well_{hn_}"] = d_
        if a.p_layer == "on":
            comps["pressure_layer"] = {"pressure_layer_anomaly_loss": tot.get("p_layer", 0.0) / nb,
                                       "pressure_layer_anomaly_weight": float(torch.exp(-log_var_pl[0])),
                                       "pressure_layer_gradient_loss": tot.get("p_grad", 0.0) / nb,
                                       "pressure_layer_gradient_weight": float(torch.exp(-log_var_pl[1]))}
        if a.s_layer == "on":
            comps["saturation_layer"] = {
                "sw_layer_anomaly_loss": tot.get("sw_layer", 0.0) / nb, "sw_layer_anomaly_weight": float(torch.exp(-log_var_pl[2])),
                "sw_layer_gradient_loss": tot.get("sw_grad", 0.0) / nb, "sw_layer_gradient_weight": float(torch.exp(-log_var_pl[3])),
                "sg_layer_anomaly_loss": tot.get("sg_layer", 0.0) / nb, "sg_layer_anomaly_weight": float(torch.exp(-log_var_pl[4])),
                "sg_layer_gradient_loss": tot.get("sg_grad", 0.0) / nb, "sg_layer_gradient_weight": float(torch.exp(-log_var_pl[5]))}
        if rp_models:
            with torch.no_grad():
                v_rp = {k_: float(v_) for k_, v_ in rp_losses(False).items()}
            d_ = {}
            for i_, k_ in [(i_, k_) for i_, k_ in enumerate(RP_NAMES) if k_ in v_rp]:
                d_[f"{k_}_training_loss"] = tot.get(f"rp_{k_}", 0.0) / nb
                d_[f"{k_}_validation_loss"] = v_rp[k_]
                d_[f"{k_}_weight"] = float(torch.exp(-log_var_rp[i_]))
                if v_rp[k_] < rp_best["loss"][k_]:  # each proxy keeps its own best (validation) epoch
                    rp_best["loss"][k_], rp_best["epoch"][k_] = v_rp[k_], ep + 1
                    rp_best["state"][k_] = snap(rp_models[k_])
            comps["rate_proxy"] = d_
        if report:  # the pass test: per-layer pressure correlation with NVRS on the last 4 validation runs
            net.eval()
            cc = layer_pressure_corr(net, init_net, vdata[-4:], dev, dt_max, channels=(0, 1, 2))
            net.train()
            cmin, cmean, c1 = cc[0]
            h["p_layer_corr_min"], h["p_layer_corr_mean"], h["p_layer_corr_first_step_min"] = cmin, cmean, c1
            comps["pressure_layer_corr"] = {"layer_corr_min": cmin, "layer_corr_mean": cmean,
                                            "layer_corr_first_step_min": c1}
            for ch, nm in ((1, "sw"), (2, "sg")):  # the same pass test for the saturations
                h[f"{nm}_layer_corr_min"], h[f"{nm}_layer_corr_mean"], h[f"{nm}_layer_corr_first_step_min"] = cc[ch]
                comps[f"{nm}_layer_corr"] = {f"{nm}_layer_corr_min": cc[ch][0], f"{nm}_layer_corr_mean": cc[ch][1],
                                             f"{nm}_layer_corr_first_step_min": cc[ch][2]}
        if a.near_well >= 0:
            comps["near_well"] = {"near_well_training_loss": tot.get("near_well", 0.0) / nb,
                                  "near_well_loss_weight": (float(torch.exp(-log_var_nw)) if a.loss_weights == "learned"
                                                            else a.w_well)}
        comps["peaceman"] = {"peaceman_training_loss": tot["well"] / nb,
                             "peaceman_loss_weight": (0.0 if head.backbone == "peaceman" else
                                                      float(torch.exp(-log_var_well)) if a.loss_weights == "learned"
                                                      else a.w_well)}
        if phys is not None:
            comps["physics"] = {"physics_training_loss": tot["phys"] / nb,
                                "physics_loss_weight": tot.get("w_phys_eff", 0.0) / nb}
        comps["semigroup"] = {"semigroup_training_loss": tot["semi"] / nb,
                              "semigroup_loss_weight": (float(torch.exp(-log_var_semi))
                                                        if a.loss_weights == "learned" else a.w_semi)}
        comps["initial_state"] = {"initial_state_training_loss": tot["init"] / nb}
        for name_, vals in comps.items():
            logging.getLogger(name_).setLevel(logging.INFO if report else logging.WARNING)
            with LaunchLogger(name_, epoch=ep + 1, epoch_alert_freq=every) as clog:
                clog.log_epoch(vals)
        # the time budget is checked before the save, so checkpoint.pth records the stop (stopped_early)
        # and the study does not take the budgeted run for an unfinished one and resume it
        if a.time_budget_h > 0 and not stop:
            el_ = time.time() - t0
            if el_ + el_ / (ep + 1 - start_ep) > a.time_budget_h * 3600:
                stop = True
                logger.info(f"time budget: stopping after epoch {ep + 1} ({el_ / 3600:.2f} h of {a.time_budget_h:g} h); "
                            f"best model from epoch {best['epoch']}")
        if (ep + 1) % 100 == 0 or ep == start_ep or ep == a.epochs - 1 or stop:
            # Norne: "Saving all models at epoch N" -- the best models for use, plus checkpoint.pth to resume
            logger.info(f"Saving all models at epoch {ep + 1} (best: epoch {best['epoch']}, "
                        f"{'selection score' if a.select == 'combined' else 'training loss'} {best_cost:.4e})...")
            torch.save(model_dict(best["net"], best["head"], best["init_net"]) | extra_heads(best) | {"best_epoch": best["epoch"]}, a.out)
            torch.save({"net": net.state_dict(), "head": head.state_dict(), "init_net": init_net.state_dict(),
                        "head_lstm": head_l.state_dict() if head_l is not None else None,
                        "head_ccr": head_c.state_dict() if head_c is not None else None,
                        "log_var_pl": log_var_pl.detach().cpu(), "log_var_rp": log_var_rp.detach().cpu(),
                        "rate_proxy_now": {k_: m_.state_dict() for k_, m_ in rp_models.items()}, "rp_best": rp_best,
                        "optimizer_state_dict": opt.state_dict(), "scheduler_state_dict": sch.state_dict(),
                        "log_var": log_var.detach().cpu(), "log_var_phys": log_var_phys.detach().cpu(),
                        "log_var_well": log_var_well.detach().cpu(), "log_var_semi": log_var_semi.detach().cpu(),
                        "log_var_wt": log_var_wt.detach().cpu(), "log_var_nw": log_var_nw.detach().cpu(),
                        "epoch": ep + 1, "best_cost": best_cost, "best": best, "history": hist,
                        "prev_loss": prev_loss, "stopped_early": stop}, ck_path)
        if a.profile and report:
            tot_t = sum(prof.values())
            logger.info("profile (s over the epochs so far): " + ", ".join(f"{k_} {v_:.1f} ({v_ / tot_t:.0%})" for k_, v_ in prof.items())
                        + f"; peak GPU memory {torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GB")
        if report:
            el = time.time() - t0
            per = el / (ep + 1 - start_ep)
            eta = per * (a.epochs - ep - 1)
            logger.info(f"epoch {ep + 1}/{a.epochs}: {per:.0f} s/epoch, {el / 60:.1f} min elapsed, "
                        f"ETA {eta / 60:.0f} min ({time.strftime('%H:%M', time.localtime(time.time() + eta))})")
        if dist is not None:  # every rank stops with rank 0
            dist.broadcast(torch.tensor([1.0 if stop else 0.0]), 0)
        if stop:
            break

    if rank != 0:
        if dist is not None:
            dist.destroy_process_group()
        return
    if best is None:  # no epoch ran (resumed at the end): keep the current weights
        best = snap_all(start_ep)
    torch.save(model_dict(best["net"], best["head"], best["init_net"]) | extra_heads(best) | {"best_epoch": best["epoch"]}, a.out)
    Path(a.out).with_suffix(".json").write_text(json.dumps(hist, indent=1))
    if head_l is not None and vdata:
        compare_well_models(a, best, net, head, head_l, vdata, s, dt_max, dev, model_dict, extra_heads, head_c,
                            init_net)
    logger.info(f"Saving all models: {a.out} (best epoch {best['epoch']}); dt_max trained = {dt_max:.3g} days "
                f"(longer steps are substepped)"
                + (f"; {world} GPUs" if world > 1 else ""))
    if dist is not None:
        dist.destroy_process_group()


@torch.no_grad()
def compare_well_models(a, best, net, head, head_l, vdata, s, dt_max, dev, model_dict, extra_heads, head_c=None,
                        init_net=None):
    """The 1D FNO, LSTM and CCR well models (and the raw estimate) on the validation runs, from the
    best flow map's rollout (from the initial-state model, as inference): masked MSE on the scaled
    NVRS labels and the relative error per quantity.  The best learned model becomes the
    checkpoint's ``head``; the others are kept beside it.  Written to <out>.well_models.json."""
    from .peaceman import EST

    class logger:  # noqa: N801  (main's logger is local to it)
        info = staticmethod(lambda m: print(f" {time.strftime('%Y-%m-%d %H:%M:%S')} - INFO - {m}", flush=True))
    net.load_state_dict(best["net"]); head.load_state_dict(best["head"]); head_l.load_state_dict(best["head_lstm"])
    net.eval(); head.eval(); head_l.eval()
    if init_net is not None:
        init_net.load_state_dict(best["init_net"]); init_net.eval()
    models = [("fno1d", head), ("lstm", head_l)]
    if head_c is not None and best.get("head_ccr") is not None:
        head_c.load_state_dict(best["head_ccr"]); head_c.eval()
        models.append(("ccr", head_c))
    acc = {k_: {"mse": 0.0, "n": 0.0, "abs": np.zeros(4), "ref": np.zeros(4)} for k_ in [k for k, _ in models]}
    for run, st, u, q, m in vdata:
        if not run.wells:
            continue
        v = init_net(st[None]) if init_net is not None else u[:1]
        Vs = []
        for k in range(len(run.t) - 1):
            for h in substeps(float(run.t[k + 1] - run.t[k]), dt_max, t0=run.t[k]):
                v = net.step(st[None], v, q[k:k + 1], torch.tensor([h], device=dev), m[None])
            Vs.append(v[0])
        Vs = torch.stack(Vs)
        F = well_features_seq(Vs, st, run.wells, q, s, run, head.pm)
        Y, M = head_targets_seq(run, s, dev)
        for k_, out in [(k, h_(F)) for k, h_ in models]:
            acc[k_]["mse"] += float(((out - Y) ** 2 * M).sum())
            acc[k_]["n"] += float(M.sum() * Y.shape[-1])
            acc[k_]["abs"] += ((out - Y).abs() * M).sum((0, 1)).cpu().numpy()
            acc[k_]["ref"] += (Y.abs() * M).sum((0, 1)).cpu().numpy()
    res = {k_: {"mse": v_["mse"] / max(v_["n"], 1.0),
                "rel_err": dict(zip(("oil", "water", "gas", "bhp"), (v_["abs"] / np.maximum(v_["ref"], 1e-9)).round(4).tolist()))}
           for k_, v_ in acc.items()}
    win = min((k for k, _ in models), key=lambda k: res[k]["mse"])
    res["best"] = win
    for k_, v_ in res.items():
        if k_ != "best":
            logger.info(f"well model {k_:6s}: validation MSE {v_['mse']:.4e}; relative error "
                        + ", ".join(f"{q_} {e_:.3f}" for q_, e_ in v_["rel_err"].items()))
    logger.info(f"well model kept as the checkpoint's head: {win}")
    Path(a.out).with_suffix(".well_models.json").write_text(json.dumps(res, indent=1))
    d = model_dict(best["net"], best["head"], best["init_net"]) | extra_heads(best) | {"best_epoch": best["epoch"]}
    d["head_fno1d"] = best["head"]
    d["head_arch_fno1d"] = d["head_arch"]
    if win == "lstm":
        d["head"], d["head_arch"] = best["head_lstm"], d["head_arch_lstm"]
    elif win == "ccr":
        d["head"], d["head_arch"] = best["head_ccr"], d["head_arch_ccr"]
    d["well_models"] = res
    torch.save(d, a.out)


if __name__ == "__main__":
    main()
