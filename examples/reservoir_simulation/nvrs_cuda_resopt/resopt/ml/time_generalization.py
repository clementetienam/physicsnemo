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

"""Autoregressive surrogates that work outside the training T and dt.

The problem (norne/src/forward/utils/sequential/seq_misc_operation_1.py:459-460):

    cdT = cdT / maxT
    cT  = cT  / maxT

Both time inputs are scaled by the largest time in the training set, so training
only ever sees values in [0, 1].  A later time (T > maxT) or a longer step puts the
network outside its input range, and an FNO has no reason to extrapolate correctly
there.  Note that dt is divided by maxT, not by a maxdT, so the dt channel spans only
[0, dt_max/T_max], which is a small sliver of [0, 1].

The fix uses four facts about the PDE, not about the data set:

1. Autonomy.  Black-oil flow has no explicit time dependence: given the state u
   (p, S) and the controls q acting over the step, the next state does not depend
   on the calendar time.  So the surrogate should be a flow map
       u_{k+1} = G_theta(u_k, q_k, dt_k)
   with NO absolute-T input.  Long horizons are then reached by rolling out, and
   "T outside training" stops being an input-range question.  (Calendar effects
   that are real, such as schedule changes, enter through q_k.)

2. Physical dt encoding.  Encode dt as tau = log(dt / dt_ref), with dt_ref a fixed
   physical constant (1 day), plus a few Fourier features of tau.  A longer step is
   then a shift in tau, not a value beyond 1, and the encoding does not change when
   the data set does.

3. Pair augmentation.  From one simulated trajectory with snapshots t_0..t_n, train
   on every pair (k, k+j), j = 1..J.  The same runs then cover dt from the snapshot
   spacing up to J times it, at no extra simulation cost.

4. Semigroup substepping and consistency.  The exact flow satisfies
       Phi(a + b) = Phi(b) o Phi(a).
   At inference a step longer than the largest trained step dt_max is taken as m
   equal substeps, m = ceil(dt / dt_max), so the network is never asked for a dt it
   did not see.  During training a consistency term
       || G(u, a + b) - G(G(u, a), b) ||^2
   makes one long step and two short ones agree.

``ood_benchmark`` checks all of this on a problem with an exact solution (linear
diffusion with a source): it trains on T <= 10, dt in [0.5, 1], then tests at
T = 40 and dt = 3, against the T/maxT encoding the Norne code uses now.
"""

from __future__ import annotations

import math

import numpy as np


DT_REF = 1.0  # days


def dt_features(dt, n_fourier=4, dt_ref=DT_REF):
    """[tau, sin(2^k tau), cos(2^k tau)] with tau = log(dt/dt_ref).  Works on numpy or torch."""
    try:
        import torch
        if isinstance(dt, torch.Tensor):
            tau = torch.log(dt / dt_ref)
            f = [tau] + [g(tau * (2.0 ** k) / 4) for k in range(n_fourier) for g in (torch.sin, torch.cos)]
            return torch.stack(f, -1)
    except ImportError:
        pass
    tau = np.log(np.asarray(dt, float) / dt_ref)
    f = [tau] + [g(tau * (2.0 ** k) / 4) for k in range(n_fourier) for g in (np.sin, np.cos)]
    return np.stack(f, -1)


def pair_augment(states: np.ndarray, times: np.ndarray, controls: np.ndarray | None = None, J: int = 4):
    """All (u_k, u_{k+j}, dt = t_{k+j} - t_k) pairs, j = 1..J, from one trajectory.

    states: (n+1, ...); times: (n+1,); controls: (n, ...) per interval or None.
    Returns u0, u1, dt and the controls of the first interval (constant within the pair
    only if the controls do not change; pairs that span a control change are dropped)."""
    U0, U1, DT, Q = [], [], [], []
    n = len(times) - 1
    for k in range(n):
        for j in range(1, J + 1):
            if k + j > n:
                break
            if controls is not None and not all(np.array_equal(controls[k], controls[k + i]) for i in range(j)):
                break
            U0.append(states[k])
            U1.append(states[k + j])
            DT.append(times[k + j] - times[k])
            if controls is not None:
                Q.append(controls[k])
    return (np.array(U0), np.array(U1), np.array(DT), np.array(Q) if controls is not None else None)


def substep_plan(dt: float, dt_max_trained: float) -> list[float]:
    m = max(1, math.ceil(dt / dt_max_trained - 1e-9))
    return [dt / m] * m


def rollout(step_fn, u0, dts, dt_max_trained, controls=None):
    """Roll a flow-map surrogate over arbitrary step lengths using semigroup substeps."""
    u, out = u0, [u0]
    for k, dt in enumerate(dts):
        q = None if controls is None else controls[k]
        for h in substep_plan(float(dt), dt_max_trained):
            u = step_fn(u, h, q)
        out.append(u)
    return out


def semigroup_loss(net_step, u, a, b):
    """|| G(u, a+b) - G(G(u, a), b) ||^2  (torch)."""
    import torch
    long = net_step(u, a + b)
    short = net_step(net_step(u, a), b)
    return torch.mean((long - short) ** 2)


# ---------------------------------------------------------------- benchmark
def _diffusion_problem(n=64, kappa=0.02, seed=0):
    """du/dt = A u + s on [0,1] with Neumann ends; exact flow via eigendecomposition."""
    rng = np.random.default_rng(seed)
    h = 1.0 / n
    A = (np.diag(-2 * np.ones(n)) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1))
    A[0, 0] = A[-1, -1] = -1
    A *= kappa / h**2
    x = (np.arange(n) + 0.5) * h
    s = np.exp(-((x - 0.3) / 0.05) ** 2) - np.exp(-((x - 0.75) / 0.05) ** 2)  # injector / producer
    w, V = np.linalg.eigh(A)

    def flow(u, dt):
        c = V.T @ u
        sc = V.T @ s
        e = np.exp(w * dt)
        part = np.where(np.abs(w) > 1e-12, (e - 1) / np.where(np.abs(w) > 1e-12, w, 1), dt) * sc
        return V @ (e * c + part)

    u0s = [np.cumsum(rng.standard_normal(n)) * 0.05 for _ in range(48)]
    return flow, u0s, x


def ood_benchmark(epochs=2500, device=None, seed=0, verbose=False):
    """Train both encodings on T<=10, dt in [0.5,1]; test at T=40 with dt=3.

    Returns relative L2 errors at T=40 for:
      legacy   : inputs (u, T/maxT, dt/maxT), one network step per test step
      markov   : inputs (u, dt features), substepping + semigroup loss
    """
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    flow, u0s, _ = _diffusion_problem(seed=seed)
    rng = np.random.default_rng(seed)
    n = len(u0s[0])

    # training trajectories: T in [0, 10], random dt in [0.5, 1]
    trajs = []
    for u0 in u0s[:40]:
        t, u, ts, us = 0.0, u0, [0.0], [u0]
        while t < 10:
            dt = rng.uniform(0.5, 1.0)
            u = flow(u, dt)
            t += dt
            ts.append(t)
            us.append(u)
        trajs.append((np.array(ts), np.array(us)))
    maxT = max(tr[0][-1] for tr in trajs)

    def mlp(i):
        return nn.Sequential(nn.Linear(i, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, n)).to(dev)

    # legacy: (u, T/maxT, dt/maxT) -> u_next (the Norne encoding)
    X, Y = [], []
    for ts, us in trajs:
        for k in range(len(ts) - 1):
            X.append(np.concatenate([us[k], [ts[k] / maxT, (ts[k + 1] - ts[k]) / maxT]]))
            Y.append(us[k + 1])
    X = torch.tensor(np.array(X), dtype=torch.float32, device=dev)
    Y = torch.tensor(np.array(Y), dtype=torch.float32, device=dev)
    net_l = mlp(n + 2)
    opt = torch.optim.Adam(net_l.parameters(), 1e-3)
    for _ in range(epochs):
        loss = ((net_l(X) - Y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()

    # markov: (u, dt features) -> u_next - u, pair augmentation J=4, semigroup loss
    U0, U1, DT = [], [], []
    for ts, us in trajs:
        a, b, d, _ = pair_augment(us, ts, J=4)
        U0.append(a); U1.append(b); DT.append(d)
    U0 = torch.tensor(np.concatenate(U0), dtype=torch.float32, device=dev)
    U1 = torch.tensor(np.concatenate(U1), dtype=torch.float32, device=dev)
    DT = torch.tensor(np.concatenate(DT), dtype=torch.float32, device=dev)
    dt_max_trained = float(DT.max())
    net_m = mlp(n + 9)
    step = lambda u, dt: u + net_m(torch.cat([u, dt_features(dt)], -1))  # noqa: E731
    opt = torch.optim.Adam(net_m.parameters(), 1e-3)
    for _ in range(epochs):
        loss = ((step(U0, DT) - U1) ** 2).mean()
        idx = torch.randint(0, len(U0), (256,), device=dev)
        a = DT[idx] * torch.rand_like(DT[idx]).clamp(0.2, 0.8)
        loss = loss + 0.5 * semigroup_loss(step, U0[idx], a, DT[idx] - a)
        opt.zero_grad(); loss.backward(); opt.step()

    # test: unseen initial states, T = 40 with dt = 3 (both beyond training)
    errs = {"legacy": [], "markov": []}
    with torch.no_grad():
        for u0 in u0s[40:]:
            ts = np.arange(0, 40 + 1e-9, 3.0)
            truth = u0
            for k in range(len(ts) - 1):
                truth = flow(truth, ts[k + 1] - ts[k])
            u = torch.tensor(u0, dtype=torch.float32, device=dev)
            for k in range(len(ts) - 1):
                inp = torch.cat([u, torch.tensor([ts[k] / maxT, (ts[k + 1] - ts[k]) / maxT], device=dev,
                                                 dtype=torch.float32)])
                u = net_l(inp)
            errs["legacy"].append(float(np.linalg.norm(u.cpu().numpy() - truth) / np.linalg.norm(truth)))
            um = rollout(lambda v, h, q: step(v, torch.full((v.shape[0],), h, device=dev, dtype=torch.float32)),
                         torch.tensor(u0, dtype=torch.float32, device=dev)[None], np.diff(ts), dt_max_trained)[-1]
            errs["markov"].append(float(np.linalg.norm(um.cpu().numpy().ravel() - truth) / np.linalg.norm(truth)))
    out = {k: float(np.mean(v)) for k, v in errs.items()}
    out["dt_max_trained"] = dt_max_trained
    out["maxT"] = maxT
    if verbose:
        print(out)
    return out
