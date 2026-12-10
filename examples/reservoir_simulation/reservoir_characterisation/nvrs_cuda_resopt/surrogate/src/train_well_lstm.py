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

"""Train the LSTM well model on Norne's Peaceman data (NVRS-CUDA labels).

Reads ../data/data_train_peaceman.pkl.gz, written by extract_data.py: X (N, steppi, 4 N_pr + 2),
the scaled per-producer completion permeability, field pressure, So, Sg, Sw and time of each
NVRS-CUDA run, and Y (N, steppi, 3 N_pr), the scaled WOPR, WWPR, WGPR.  The same inputs and
labels as Norne's 1-D FNO Peaceman model (train.py) and CCR (moe_ccr.py), so the three are
interchangeable in Forward_model_ensemble (custom.INVERSE_PROBLEM.Train_Moe = "LSTM").

Members are split 80 / 10 / 10: the LSTM trains on the first part; the second (never trained on)
picks its best epoch and then fits the GP layer at the end (--gp, default on): one exact GP per
output on the PCA of the LSTM's last hidden layer, of the LSTM's error there (deep-kernel GP,
resopt/generic_ar/gp_heads.py); the third only checks the result.  The log reports the relative
error per quantity (oil, water, gas), the measure the well models are compared by, and how often
the GP's 95 % band covers the NVRS labels.

    python train_well_lstm.py [--epochs 3000] [--hidden 256] [--gp 1] [--pca 8]
"""

from __future__ import annotations

import argparse
import gzip
import logging
import os
import pickle
import time

import numpy as np
import torch

from utils.model_utils import LSTMWellModel

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "..", "MODELS", "LSTM", "checkpoints_peacemann_lstm")


def setup_logging():
    logger = logging.getLogger("train_well_lstm")
    logger.propagate = False  # own handlers: no second copy via hydra's root logger
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


def rel_err(pred, y, n_pr):
    """Relative L2 error per quantity (oil, water, gas) over members, steps and producers."""
    out = []
    for q in range(3):
        sl = slice(q * n_pr, (q + 1) * n_pr)
        out.append(float(torch.linalg.norm(pred[..., sl] - y[..., sl]) / (torch.linalg.norm(y[..., sl]) + 1e-9)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gp", type=int, default=1, help="fit the GP layer at the end (1) or not (0)")
    ap.add_argument("--pca", type=int, default=8, help="PCA components of the hidden layer the GPs see")
    a = ap.parse_args()
    log = setup_logging()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("|-----------------------------------------------------------------|")
    log.info("|              TRAIN LSTM WELL MODEL (NVRS-CUDA LABELS)           |")
    log.info("|-----------------------------------------------------------------|")
    log.info(f"device {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'}")
    with gzip.open(os.path.join(HERE, "..", "data", "data_train_peaceman.pkl.gz"), "rb") as f:
        d = pickle.load(f)
    X = torch.tensor(np.asarray(d["X"], np.float32), device=dev)
    Y = torch.tensor(np.asarray(d["Y"], np.float32), device=dev)
    N, T, n_in = X.shape
    n_out = Y.shape[-1]
    n_pr = n_out // 3
    rng = np.random.default_rng(a.seed)
    # check set te: the last NORNE_VAL_FRAC of the members (members 100-109 of the 110 set), the
    # members the PINO and the CCR are validated on; va (best epoch + GP fit) is drawn from the rest
    n_va = max(1, int(round(float(os.environ.get("NORNE_VAL_FRAC", "0.1")) * N)))
    te = np.arange(N - n_va, N)
    perm = rng.permutation(N - n_va)
    va, tr = perm[:n_va], perm[n_va:]
    log.info(f"{N} members ({len(tr)} train / {len(va)} best epoch + GP fit / {len(te)} check), {T} steps, {n_in} inputs, "
             f"{n_out} outputs ({n_pr} producers x oil, water, gas)")
    torch.manual_seed(a.seed)
    net = LSTMWellModel(n_in, n_out, hidden=a.hidden, layers=a.layers).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs)
    os.makedirs(OUT_DIR, exist_ok=True)
    best, best_ep = float("inf"), -1
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        idx = tr[rng.permutation(len(tr))]
        for b in range(0, len(idx), a.batch):
            j = idx[b:b + a.batch]
            loss = torch.mean((net(X[j]) - Y[j]) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep % 25 == 0 or ep == a.epochs - 1:
            net.eval()
            with torch.no_grad():
                pv = net(X[va])
                lv = float(torch.mean((pv - Y[va]) ** 2))
                ro, rw, rg = rel_err(pv, Y[va], n_pr)
            if lv < best:
                best, best_ep = lv, ep
                tmp = os.path.join(OUT_DIR, "lstm_peacemann.pt.tmp")
                torch.save({"arch": net.arch(), "state_dict": net.state_dict(), "epoch": ep,
                            "val_mse": lv, "rel_err": {"oil": ro, "water": rw, "gas": rg}}, tmp)
                os.replace(tmp, os.path.join(OUT_DIR, "lstm_peacemann.pt"))
            log.info(f"epoch {ep:5d}  train {float(loss):.3e}  held-out {lv:.3e}  rel err oil {ro:.3f} "
                     f"water {rw:.3f} gas {rg:.3f}  best {best:.3e} @ {best_ep}  ({time.time() - t0:.0f} s)")
    log.info(f"saved {os.path.join(OUT_DIR, 'lstm_peacemann.pt')} (epoch {best_ep}, held-out MSE {best:.3e})")
    if a.gp:
        fit_gp_layer(os.path.join(OUT_DIR, "lstm_peacemann.pt"), X, Y, va, te, n_pr, a.pca, dev, log)


def fit_gp_layer(path, X, Y, va, te, n_pr, n_pca, dev, log):
    """The GP layer at the end of the LSTM: exact GPs of its error on members it never trained on."""
    import sys
    root = os.path.abspath(os.path.join(HERE, "..", ".."))
    if root not in sys.path:
        sys.path.insert(0, root)
    from resopt.generic_ar.gp_heads import ExactGP
    from utils.model_utils import LSTMGPWellModel, lstm_hidden
    ck = torch.load(path, map_location=dev, weights_only=False)
    net = LSTMWellModel(**ck["arch"]).to(dev)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    t0 = time.time()
    with torch.no_grad():
        h, y = lstm_hidden(net, X[va])
    H = h.reshape(-1, h.shape[-1]).double()
    R = (Y[va] - y).reshape(-1, Y.shape[-1]).double()
    mu, sd = H.mean(0), H.std(0) + 1e-6
    Hs = (H - mu) / sd
    _, _, V = torch.linalg.svd(Hs - Hs.mean(0), full_matrices=False)
    k = min(n_pca, V.shape[0])
    pca = V[:k].T.contiguous()
    z = Hs @ pca
    gps = []
    for o in range(R.shape[1]):
        gp = ExactGP(k, dev)
        gp.fit(z, R[:, o])
        gps.append(gp)
    m = LSTMGPWellModel(net, gps, mu.float(), sd.float(), pca.float()).eval()
    with torch.no_grad():
        p0 = net(X[te])
        p1, v1 = m.mean_var(X[te])
    mse0, mse1 = float(torch.mean((p0 - Y[te]) ** 2)), float(torch.mean((p1 - Y[te]) ** 2))
    cover = float(((Y[te] - p1).abs() <= 1.96 * v1.clamp(min=0).sqrt()).float().mean())
    r0, r1 = rel_err(p0, Y[te], n_pr), rel_err(p1, Y[te], n_pr)
    log.info(f"GP layer: {len(gps)} GPs on {k} PCA components of the last hidden layer, fitted on "
             f"{len(va)} members in {time.time() - t0:.0f} s")
    log.info(f"check members: MSE LSTM {mse0:.3e} -> LSTM+GP {mse1:.3e}; rel err oil/water/gas "
             f"{r0[0]:.3f}/{r0[1]:.3f}/{r0[2]:.3f} -> {r1[0]:.3f}/{r1[1]:.3f}/{r1[2]:.3f}; "
             f"95 % band covers {100 * cover:.1f} % of the NVRS labels")
    ck["gp"] = {"gps": [g.state() for g in gps], "h_mu": mu.float().cpu(), "h_sd": sd.float().cpu(),
                "pca": pca.float().cpu(), "check": {"mse_lstm": mse0, "mse_lstm_gp": mse1, "cover95": cover,
                                                    "rel_err_lstm": r0, "rel_err_lstm_gp": r1}}
    tmp = path + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, path)
    log.info(f"saved the GP layer into {path}")


if __name__ == "__main__":
    main()
