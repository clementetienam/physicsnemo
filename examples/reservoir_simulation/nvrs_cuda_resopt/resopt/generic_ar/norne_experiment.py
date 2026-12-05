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

"""Out-of-time test of the autoregressive formulation on the Norne training data.

    python -m resopt.generic_ar.norne_experiment --variant new    --gpu 0
    python -m resopt.generic_ar.norne_experiment --variant legacy --gpu 1

Data: surrogate/data/data_train.pkl.gz (100 realisations x 10 snapshots, day 8 .. 2105,
grid 46 x 112 x 22).  Both variants use the same FNO and the same budget and differ
only in the time treatment:

  legacy  inputs [t/maxT, dt/maxT] (maxT = training horizon), absolute state output,
          one-step pairs only.  This is the Norne formulation.
  new     inputs [log dt, Fourier(log dt)], increment output, pair augmentation (J = 3),
          K-step unroll with state noise, semigroup loss, substepping past dt_max.

Training uses snapshots up to day 1334 (index 6) of 85 realisations.  The test rolls
the other 15 realisations from day 8 to day 2105 and reports errors on the steps inside
and beyond the training horizon separately.  The initial state is the simulated
day-8 snapshot (not Pini, see review item P24), so both variants start from the same
physically consistent state.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from .model import FlowMap, legacy_features, substeps

ROOT = Path(__file__).resolve().parents[2]
# The Norne surrogate's training set (surrogate/data: data_train.pkl.gz, conversions.mat, static.pkl.gz)
NORNE_DATA = Path(os.environ.get("RESOPT_NORNE_PKL", ROOT / "surrogate" / "data"))


def load(n_max=100):
    d = pickle.load(gzip.open(NORNE_DATA / "data_train.pkl.gz", "rb"))
    import scipy.io as sio
    conv = sio.loadmat(NORNE_DATA / "conversions.mat")
    maxP, maxK = float(conv["maxP"].ravel()[0]), float(conv["maxK"].ravel()[0])
    tr = lambda a: np.ascontiguousarray(np.asarray(a, np.float32).transpose(0, 1, 4, 2, 3))  # (N,T,X,Y,Z)->(N,T,Z,X,Y)
    act = tr(d["actnum"])[:n_max, 0]
    k = tr(d["permeability"])[:n_max, 0] * maxK
    phi = tr(d["porosity"])[:n_max, 0]
    flt = tr(d["Fault"])[:n_max, 0]
    # channels: log10 k, porosity, log10 fault-multiplier field, active
    static = np.stack([np.log10(np.maximum(k, 1e-3)) * act, phi,
                       np.log10(np.clip(flt, 1e-4, 1e2)) * act, act], 1)  # (N, 4, Z, X, Y)
    p = tr(d["Pressure"])[:n_max] * maxP  # bar
    sw = tr(d["Water_saturation"])[:n_max]
    sg = tr(d["Gas_saturation"])[:n_max]
    state = np.stack([p, sw, sg], 2)  # (N, T, 3, Z, X, Y)
    inj = tr(d["Qw"])[:n_max] + tr(d["Qg"])[:n_max]
    prod = -tr(d["Qo"])[:n_max]
    ctrl = np.stack([prod, np.log1p(inj)], 2)  # (N, T, 2, Z, X, Y): control map reported at each snapshot
    t = np.asarray(d["Time"])[0, :, 0, 0, 0].astype(np.float64)
    del d
    return static, state, ctrl, t


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["new", "legacy"], required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--cut", type=int, default=6, help="last snapshot index used for training")
    ap.add_argument("--ntrain", type=int, default=85)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--out", default=str(ROOT / "runs" / "norne_ar"))
    a = ap.parse_args(argv)
    torch.manual_seed(0)
    np.random.seed(0)
    dev = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
    static, state, ctrl, t = load()
    N, T = state.shape[:2]
    act = static[:, -1:]
    p_ref, p_scale = float(np.median(state[:a.ntrain, :a.cut + 1, 0][act[:a.ntrain, None, 0].repeat(a.cut + 1, 1) > 0])), 50.0
    u = state.copy()
    u[:, :, 0] = (u[:, :, 0] - p_ref) / p_scale * act[:, None, 0]
    S = torch.tensor(static, device=dev)
    U = torch.tensor(u, device=dev)
    Q = torch.tensor(ctrl, device=dev)
    M = torch.tensor(act, device=dev)
    maxT_train = float(t[a.cut])
    legacy = a.variant == "legacy"
    net = FlowMap(static.shape[1], 2, width=a.width).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

    def step(i, v, k_from, dt, t_from):
        q = Q[i, min(k_from + 1, T - 1)][None]  # rates reported at the end of the interval
        dtt = torch.tensor([dt], device=dev, dtype=torch.float32)
        if legacy:
            f = legacy_features(torch.tensor([t_from], device=dev, dtype=torch.float32), dtt, maxT_train)
            return net.step(S[i:i + 1], v, q, dtt, M[i:i + 1], feat=f, residual=False)
        return net.step(S[i:i + 1], v, q, dtt, M[i:i + 1])

    def mloss(x, y, m):
        return (((x - y) * m) ** 2).sum() / (m.sum() * 3 + 1e-9)

    J = 1 if legacy else 3
    pairs = [(k, k + j) for k in range(a.cut) for j in range(1, J + 1) if k + j <= a.cut]
    dt_max = max(t[k1] - t[k0] for k0, k1 in pairs)
    hist, t0 = [], time.time()
    for ep in range(a.epochs):
        tot = 0.0
        for i in np.random.permutation(a.ntrain):
            loss = 0.0
            for (k0, k1) in [pairs[j] for j in np.random.choice(len(pairs), min(4, len(pairs)), replace=False)]:
                pred = step(i, U[i, k0][None], k0, float(t[k1] - t[k0]), float(t[k0]))
                loss = loss + mloss(pred, U[i, k1][None], M[i:i + 1])
            if not legacy:  # K = 3 unroll with state noise, and a semigroup term
                ks = np.random.randint(0, a.cut - 2)
                v = U[i, ks][None]
                if np.random.rand() < 0.5:
                    v = v + 0.02 * torch.randn_like(v) * M[i:i + 1]
                for j in range(3):
                    v = step(i, v, ks + j, float(t[ks + j + 1] - t[ks + j]), float(t[ks + j]))
                    loss = loss + 0.5 * mloss(v, U[i, ks + j + 1][None], M[i:i + 1]) / 3
                k0 = np.random.randint(0, a.cut)
                dt = float(t[k0 + 1] - t[k0])
                fr = np.random.uniform(0.2, 0.8)
                long_ = step(i, U[i, k0][None], k0, dt, float(t[k0]))
                short = step(i, step(i, U[i, k0][None], k0, fr * dt, float(t[k0])), k0, (1 - fr) * dt, float(t[k0]))
                loss = loss + 0.2 * mloss(long_, short, M[i:i + 1])
            if not torch.isfinite(loss):
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach())
        sch.step()
        hist.append(tot / a.ntrain)
        if ep % 10 == 0 or ep == a.epochs - 1:
            print(f"  [{a.variant}] epoch {ep:3d}  loss {hist[-1]:.4e}  ({time.time() - t0:.0f}s)", flush=True)

    # Test: roll the held-out realisations from day 8 to day 2105
    res = {"variant": a.variant, "maxT_train": maxT_train, "dt_max_trained": dt_max, "times": t.tolist(),
           "p_rmse_bar": [], "sw_rmse": [], "sg_rmse": []}
    with torch.no_grad():
        for i in range(a.ntrain, N):
            v = U[i, 0][None]
            pe, we, ge = [], [], []
            for k in range(T - 1):
                if legacy:
                    v = step(i, v, k, float(t[k + 1] - t[k]), float(t[k]))
                else:
                    tk = float(t[k])
                    for h in substeps(float(t[k + 1] - t[k]), dt_max, t0=t[k]):
                        v = step(i, v, k, h, tk)
                        tk += h
                m = M[i, 0] > 0
                diff = (v[0] - U[i, k + 1])
                pe.append(float(torch.sqrt((diff[0][m] ** 2).mean())) * p_scale)
                we.append(float(torch.sqrt((diff[1][m] ** 2).mean())))
                ge.append(float(torch.sqrt((diff[2][m] ** 2).mean())))
            res["p_rmse_bar"].append(pe)
            res["sw_rmse"].append(we)
            res["sg_rmse"].append(ge)
    for key in ("p_rmse_bar", "sw_rmse", "sg_rmse"):
        arr = np.array(res[key])
        res[key + "_mean_per_step"] = arr.mean(0).tolist()
        res[key + "_in_horizon"] = float(arr[:, :a.cut].mean())
        res[key + "_beyond_horizon"] = float(arr[:, a.cut:].mean())
    res["loss_history"] = hist
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"net": net.state_dict(), "width": a.width, "n_static": static.shape[1], "p_ref": p_ref,
                "p_scale": p_scale, "dt_max": dt_max, "maxT_train": maxT_train, "cut": a.cut,
                "ntrain": a.ntrain, "variant": a.variant}, out / f"{a.variant}.pt")
    (out / f"{a.variant}.json").write_text(json.dumps(res, indent=1))
    print(f"  [{a.variant}] pressure RMSE: inside horizon {res['p_rmse_bar_in_horizon']:.2f} bar, "
          f"beyond {res['p_rmse_bar_beyond_horizon']:.2f} bar;  Sw RMSE inside {res['sw_rmse_in_horizon']:.4f}, "
          f"beyond {res['sw_rmse_beyond_horizon']:.4f}", flush=True)


if __name__ == "__main__":
    main()
