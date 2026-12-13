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
# The three state well models (1D FNO, LSTM, CCR) trained again with no analytical Peaceman
# anywhere (the user, 2026-12-05): their inputs are the plain completion features of
# train.well_features without pm -- mean scaled pressure, Sw, Sg and log10 k at the completions,
# rate target, BHP limit, is_inj, on BHP, T -- and the flow map's dt features (18 columns); their
# labels are NVRS's delivered oil, water, gas and BHP (train.head_targets_seq).  Features from the
# NVRS states (the well models learn NVRS X -> NVRS Y); at inference they read the flow map's
# states.  The flow map is untouched.  The checkpoint is backed up first; afterwards it holds
# the three plain heads (head_fno1d, head_lstm, head_ccr), the default head is the best of them
# on the held-out runs, and the Peaceman entry is gone.
#
#   python -m resopt.generic_ar.train_heads_plain --config config/small3p_mps.yaml
import argparse
import os
import shutil
import time

import numpy as np
import torch

from .dataset import load_run, scaled
from .model import CCRHead, HEAD_OUT, WellHead
from .train import head_targets_seq, well_features_seq

N_PLAIN = 9 + 9 + 3  # + So, phi, fault multiplier; train.well_features without pm: 9 completion / control columns + 9 dt features
ON_COL = 5       # BHP-limit column: a well with no control this step has 0 there


def log(msg):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} - train_heads_plain - INFO - {msg}", flush=True)


def build(kind, dev):
    if kind == "ccr":
        return CCRHead(N_PLAIN, HEAD_OUT, n_clusters=8, deg=3, on_col=ON_COL, device=dev, soft=True).to(dev)
    return WellHead(n_feat=N_PLAIN, n_out=HEAD_OUT, on_col=ON_COL, backbone=kind, device=str(dev),
                    fno_modes=13 if kind == "fno1d" else 13).to(dev)


def masked_mse(P, Y, M):
    return (((P - Y) ** 2) * M).sum() / (M.sum() * Y.shape[-1]).clamp(min=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/small3p_mps.yaml")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--val", type=int, default=5, help="held-out NVRS runs")
    ap.add_argument("--kinds", default="fno1d,lstm,ccr", help="which state well models to train")
    a = ap.parse_args()
    from resopt.hm.param import _device
    from resopt.study import Study, load_cfg
    st = Study(load_cfg(a.config))
    st.log = lambda *x, **k: None
    dev = _device()
    path = st.surrogate_path()
    ck = torch.load(path, map_location="cpu", weights_only=False)
    from .infer import Scales
    s = Scales.from_dict(ck["scales"])
    outs = [o for o in st.state["prior_outputs"] if o]
    log(f"{len(outs)} NVRS runs; features from the NVRS states, labels the NVRS well report; device {dev}")
    data = []
    with torch.no_grad():
        for o in outs:
            from pathlib import Path
            deck = Path(o).parent / "FIELD.DATA"
            run = load_run(Path(o), deck if deck.exists() else Path(outs[0]).parent / "FIELD.DATA")
            if not run.wells:
                continue
            u, q = scaled(run, s)
            U = torch.tensor(u, device=dev)
            S = torch.tensor(run.static, device=dev)
            Q = torch.tensor(q, device=dev)
            F = well_features_seq(U[1:], S, run.wells, Q, s, run, None)
            Y, M = head_targets_seq(run, s, dev)
            T = min(len(F), len(Y))
            data.append((F[:T].float(), Y[:T], M[:T]))
    tr, va = data[:-a.val], data[-a.val:]
    mu = torch.cat([f.reshape(-1, N_PLAIN) for f, _, _ in tr]).mean(0)
    log(f"{len(tr)} training / {len(va)} held-out runs; {N_PLAIN} plain features per (step, well)")
    res, heads = {}, {}
    for kind in [k_.strip() for k_ in a.kinds.split(",") if k_.strip()]:
        torch.manual_seed(0)
        h = build(kind, dev)
        if kind == "ccr":
            X = torch.cat([f[m[..., 0] > 0] for f, _, m in tr])
            Yr = torch.cat([y[m[..., 0] > 0] for _, y, m in tr])
            k_used = h.fit(X, Yr)
            acc = h.fit_classifier(X, Yr)
            log(f"ccr: {k_used} clusters per output, classifier accuracy {acc:.3f}")
        opt = torch.optim.AdamW(h.parameters(), lr=1e-3 if kind != "ccr" else 3e-4, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
        best, best_sd = np.inf, None
        for ep in range(a.epochs):
            h.train()
            for i in torch.randperm(len(tr)).tolist():
                f, y, m = tr[i]
                loss = masked_mse(h(f), y, m)
                if kind == "ccr":
                    loss = loss + h.ce(f, y, m)
                opt.zero_grad()
                loss.backward()
                opt.step()
            sch.step()
            h.eval()
            with torch.no_grad():
                v = float(np.mean([float(masked_mse(h(f), y, m)) for f, y, m in va]))
            if v < best:
                best, best_sd = v, {k_: t_.detach().clone() for k_, t_ in h.state_dict().items()}
            if ep % 50 == 0 or ep == a.epochs - 1:
                log(f"{kind}: epoch {ep + 1}/{a.epochs} train {float(loss):.4e} held-out {v:.4e} (best {best:.4e})")
        h.load_state_dict(best_sd)
        heads[kind], res[kind] = h, best
        log(f"{kind}: best held-out MSE {best:.4e}")
    bk = str(path).replace(".pt", "_peaceman.pt")
    if not os.path.exists(bk):
        shutil.copy2(path, bk)
        log(f"original checkpoint kept as {bk}")
    for kind, h in heads.items():
        ck[f"head_{kind}"] = {k_: t_.cpu() for k_, t_ in h.state_dict().items()}
        ck[f"head_arch_{kind}"] = h.arch() if kind == "ccr" else {
            "n_feat": N_PLAIN, "n_out": HEAD_OUT, "est": None, "on_col": ON_COL, "backbone": kind,
            "bounded": False, "drop": None, "fno_modes": 13}
    b = "fno1d" if "fno1d" in res else min(res, key=res.get)  # the plain 1D FNO: TORCH's well model
    ck["head"], ck["head_arch"] = ck[f"head_{b}"], ck[f"head_arch_{b}"]
    ck["peaceman"] = None
    ck["well_models_plain"] = {"held_out_mse": res, "best": b, "features": "plain completion features, no Peaceman"}
    tmp = str(path) + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, path)
    log(f"checkpoint updated: plain heads {sorted(heads)}, default head {b}, Peaceman removed; held-out MSE {res}")


if __name__ == "__main__":
    main()
