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
#
# The CCR rock proxies (rock + controls -> producers' WOPR, WWPR, WGPR, WWCT; no states, no
# Peaceman) with every polynomial expert replaced by a Gaussian process (the user, 2026-12-05):
#
#   gp_ccr    -- the ccr proxy's k-means clusters and soft classifier kept; one exact GP per
#                cluster and output on the min-max inputs [rock, controls of the step]
#   gp_ccr_ar -- the same for the autoregressive ccr_ar: rows [rock, controls, previous rates],
#                the GPs fitted on the NVRS previous rates (teacher forcing), stepped on their own
#                predictions at inference
#
# Soft inference gives a mixture of GPs; the forward passes its mean (the GP's MAP prediction),
# mean_var gives the variance too.  Stored in the surrogate checkpoint under rate_proxy.gp; loaded
# by rate_proxy.load_proxy("gp_ccr" / "gp_ccr_ar"), so history_matching.well_model takes them.
#
#   python -m resopt.generic_ar.gp_proxies --config config/small3p_mps.yaml
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn

from .gp_heads import ExactGP, GPHead, build_gp_ccr


def log(msg):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} - gp_proxies - INFO - {msg}", flush=True)


class GPProxyCCR(nn.Module):
    """ccr proxy with GP experts: forward(X) (N, n_feat) -> mean (N, 4)."""
    backbone, ar = "ccr", False

    def __init__(self, g):
        super().__init__()
        self.g = g

    def mean_var(self, X):
        return self.g.mean_var(X)

    def forward(self, X):
        return self.g.mean_var(X)[0]


class GPProxyCCRSeq(nn.Module):
    """ccr_ar proxy with GP experts: step(xs, xd_k, prev) as CCRSeq.step, on the GP mixture's mean."""
    backbone, ar = "ccr_ar", True

    def __init__(self, base, g):
        super().__init__()
        self.base, self.g = base, g
        self.y_sc = base.y_sc

    def step(self, xs, xd_k, prev):
        y = self.g.mean_var(torch.cat([xs, xd_k, prev], -1))[0]
        return torch.cat([y[..., :3].clamp(min=0.0), y[..., 3:4].clamp(0.0, 1.0)], -1)

    def forward(self, xs, xd):
        prev, ys = torch.zeros(xs.shape[0], self.y_sc.numel(), device=xs.device), []
        for k in range(xd.shape[1]):
            prev = self.step(xs, xd[:, k], prev)
            ys.append(prev)
        return torch.stack(ys, 1)


def wrap(name, base, state, dev):
    """GP proxy ``name`` (gp_ccr / gp_ccr_ar) from its base proxy and stored GP state."""
    gps = [ExactGP.from_state(s_, dev) for s_ in state["gps"]]
    ex = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in state["extra"].items()}
    head = base if name == "gp_ccr" else base.h
    g = GPHead("ccr", head, gps, ex, dev).eval()
    return (GPProxyCCR(g) if name == "gp_ccr" else GPProxyCCRSeq(base, g)).to(dev).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/small3p_mps.yaml")
    ap.add_argument("--test", type=int, default=5, help="NVRS runs kept out of the GP fit, for the calibration check")
    ap.add_argument("--names", default="ccr,ccr_ar", help="which CCR proxies get GP experts")
    a = ap.parse_args()
    from pathlib import Path
    from resopt.hm.param import _device
    from resopt.study import Study, load_cfg
    from . import rate_proxy as rp
    from .dataset import load_run
    st = Study(load_cfg(a.config))
    st.log = lambda *x, **k: None
    dev = _device()
    path = st.surrogate_path()
    outs = [o for o in st.state["prior_outputs"] if o]
    runs = []
    for o in outs:
        deck = Path(o).parent / "FIELD.DATA"
        runs.append(load_run(Path(o), deck if deck.exists() else Path(outs[0]).parent / "FIELD.DATA"))
    tr = [x for r in runs[:-a.test] for x in rp.run_samples(r)]
    te = [x for r in runs[-a.test:] for x in rp.run_samples(r)]
    log(f"{len(runs)} NVRS runs: {len(runs) - a.test} fit the GP experts, {a.test} only check the calibration "
        f"({len(tr)} / {len(te)} producer histories)")
    store, rep = {}, {}
    for name in [n_.strip() for n_ in a.names.split(",") if n_.strip()]:
        base, src = rp.load_proxy(path, st.out / "rate_proxy", name, dev)
        t0 = time.time()
        if name == "ccr":
            X, Y, M = rp._rows(tr)
            on = M[:, 0] > 0
            X, Y = torch.tensor(X[on], device=dev), torch.tensor(Y[on], dtype=torch.float32, device=dev)
            g = build_gp_ccr(base, X, Y, dev)
            m = GPProxyCCR(g)
            Xt, Yt, Mt = rp._rows(te)
            ont = Mt[:, 0] > 0
            Xt, Yt = torch.tensor(Xt[ont], device=dev), torch.tensor(Yt[ont], dtype=torch.float32, device=dev)
            with torch.no_grad():
                mu, var = m.mean_var(Xt)
                base_mse = float(((base(Xt) - Yt) ** 2).mean())
        else:
            xs, xd, Y, M = rp._stack(tr, dev)
            X, Yr = base.teacher_rows(xs, xd, Y, M)
            g = build_gp_ccr(base.h, X, Yr, dev)
            m = GPProxyCCRSeq(base, g)
            xs_, xd_, Yt_, Mt_ = rp._stack(te, dev)
            with torch.no_grad():  # one-step (teacher-forced) calibration, and the free rollout's error
                Xt, Yt = base.teacher_rows(xs_, xd_, Yt_, Mt_)
                mu, var = g.mean_var(Xt)
                base_mse = float(((base.h(Xt) - Yt) ** 2).mean())
                on_ = Mt_[..., 0] > 0
                roll = float(((m(xs_, xd_) - Yt_)[on_] ** 2).mean())
                roll0 = float(((base(xs_, xd_) - Yt_)[on_] ** 2).mean())
            rep_roll = {"rollout_mse": roll, "rollout_mse_base": roll0}
        # errors in units of each rate's 95th percentile (WWCT as is)
        sc = torch.cat([torch.quantile(Yt[:, :3], 0.95, dim=0), torch.ones(1, device=dev)]).clamp(min=1e-3)
        z = (Yt - mu) / var.clamp(min=1e-12).sqrt()
        r_ = {"mse_scaled": float((((Yt - mu) / sc) ** 2).mean()), "mse_scaled_base": base_mse / float((sc ** 2).mean()),
              "cover95": float((z.abs() <= 1.96).float().mean()), "n_gps": len(g.gps), "fit_s": time.time() - t0}
        if name == "ccr_ar":
            r_.update(rep_roll)
        rep[f"gp_{name}"] = r_
        log(f"gp_{name} (from the {name} proxy, {src}): {len(g.gps)} GP experts in {time.time() - t0:.1f}s; held-out "
            f"95 % band covers {100 * r_['cover95']:.1f} % of the NVRS rates; " + ", ".join(f"{k} {v:.4g}" for k, v in r_.items()
                                                                                      if k not in ("cover95", "n_gps", "fit_s")))
        store[f"gp_{name}"] = g.state()
    ck = torch.load(path, map_location="cpu", weights_only=False)
    rp_ = ck.setdefault("rate_proxy", {})
    rp_["gp"] = store
    rp_["gp_report"] = rep
    tmp = str(path) + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, path)
    log("checkpoint updated: rate_proxy.gp holds gp_ccr and gp_ccr_ar")


if __name__ == "__main__":
    main()
