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
"""Norne rock-to-rates proxy: an LSTM from each member's rock straight to the producers' WOPR,
WWPR and WGPR, with no pressure or saturation states anywhere in the inputs.

Norne's wells follow the same history schedule in every member, so the rock is the only thing
that changes between members and the well identity carries the controls. Per producer (wells as
the batch, report steps as the sequence):

  static  -- log10 k and porosity at the well's completions (mean, min, max over the completed
             cells); log10 k and porosity averaged over the columns within 2, 5 and 10 cells;
             the 53 fault multipliers (log10); the field means of log10 k and porosity; the
             well's (i, j) position; a one-hot well identity (carries the well's schedule);
  dynamic -- t / T of the report step.

Labels are the NVRS-CUDA rates of ../data/data_train_peaceman.pkl.gz (Y: N x steps x 3 N_pr,
oil | water | gas blocks), the same scaled labels as the 1-D FNO, CCR and LSTM well models.
The held-out members are the LSTM well model's (seed 42, 10 %), so the errors compare directly.

    python train_rate_proxy.py [--backbone lstm|fno1d] [--gp 1] [--epochs 3000] [--hidden 256]
    python train_rate_proxy.py --dump-ccr ../data/data_rock_ccr.pkl.gz   # rows for the rock CCR

--backbone lstm (with a GP layer at the end unless --gp 0, as train_well_lstm.py) or fno1d (the
1-D FNO of the Peaceman well model, create_fno_model dimension 1).  --dump-ccr writes the same rock
features as CCR rows (one per member and report step: every producer's rock features, the 53 fault
multipliers and t / T, reduced by PCA) with the same labels, for moe_ccr.py (NORNE_CCR_DATA).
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
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
SIM = os.path.join(HERE, "..", "simulator_data")
OUT_DIR = os.path.join(HERE, "..", "MODELS", "RATE_PROXY")
NX, NY, NZ = 46, 112, 22


def setup_logging():
    logger = logging.getLogger("train_rate_proxy")
    logger.propagate = False
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


def _int(s, default):
    s = s.strip("'")
    return default if "*" in s else int(s)


def completions(sch, wells):
    """(i, j, k1, k2) rows (0-based) per producer from the COMPDAT records of the schedule."""
    out = {w: [] for w in wells}
    on = False
    with open(sch) as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("--"):
                continue
            if s.startswith("COMPDAT"):
                on = True
                continue
            if on and s.startswith("/"):
                on = False
                continue
            if on:
                p = s.split()
                w = p[0].strip("'")
                if w in out and len(p) >= 5:
                    i, j = _int(p[1], 0) - 1, _int(p[2], 0) - 1
                    k1 = _int(p[3], 1) - 1
                    k2 = _int(p[4], k1 + 1) - 1
                    if i >= 0 and j >= 0:
                        out[w].append((i, j, k1, k2))
    return out


def well_features(logk, poro, comp, fault_log, wells):
    """Static features, shape (N, N_pr, F)."""
    N = logk.shape[0]
    feats = []
    for w in wells:
        rows = comp[w]
        cells = [(i, j, k) for i, j, k1, k2 in rows for k in range(k1, k2 + 1)]
        ii = np.array([c[0] for c in cells]); jj = np.array([c[1] for c in cells])
        kk = np.array([c[2] for c in cells])
        ck, cp = logk[:, ii, jj, kk], poro[:, ii, jj, kk]
        f = [ck.mean(1), ck.min(1), ck.max(1), cp.mean(1), cp.min(1), cp.max(1)]
        ic, jc = int(np.round(ii.mean())), int(np.round(jj.mean()))
        for r in (2, 5, 10):
            sl = (slice(None), slice(max(ic - r, 0), ic + r + 1), slice(max(jc - r, 0), jc + r + 1))
            f += [logk[sl].mean(axis=(1, 2, 3)), poro[sl].mean(axis=(1, 2, 3))]
        f += [logk.mean(axis=(1, 2, 3)), poro.mean(axis=(1, 2, 3))]
        f += [np.full(N, ic / NX), np.full(N, jc / NY)]
        feats.append(np.concatenate([np.stack(f, 1), fault_log], 1))
    return np.stack(feats, 1).astype(np.float32)


class RateProxyLSTM(nn.Module):
    def __init__(self, n_in, n_out=3, hidden=256, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, n_out))

    def forward(self, x):  # x (B, T, F) -> (B, T, 3)
        return self.head(self.lstm(x)[0])


class RateProxyFNO1d(nn.Module):
    """The Peaceman well model's 1-D FNO (create_fno_model, dimension 1) on the rock features:
    per well (B, T, F) -> (B, T, 3), time as the FNO's axis."""

    def __init__(self, n_in, T, dev):
        super().__init__()
        from utils.model_utils import create_fno_model
        self.fno = create_fno_model(n_in, T, 1, dev, num_fno_modes=32, latent_channels=64,
                                    decoder_layer_size=64, padding=54, num_fno_layers=5,
                                    decoder_layers=4, dimension=1, perwell=False)
        self.n_in, self.T = n_in, T
        self.out = nn.Conv1d(1, 3, 1)

    def forward(self, x):  # (B, T, F) -> (B, T, 3)
        y = self.fno(x.transpose(1, 2))          # (B, 1, T)
        return self.out(y).transpose(1, 2)


def dump_ccr(path, S, fault_log, Y, T, n_pr, n_pca, log):
    """Rock CCR rows: X (N, T, n_pca + 1) = PCA of [every producer's rock features, log10 fault
    multipliers] plus t / T; Y (N, T, 3 N_pr) the labels.  moe_ccr.py stacks the members' rows."""
    N = S.shape[0]
    R = np.concatenate([S[:, :, :-fault_log.shape[1]].reshape(N, -1), fault_log], 1)
    R = (R - R.mean(0)) / (R.std(0) + 1e-6)
    _, sv, V = np.linalg.svd(R - R.mean(0), full_matrices=False)
    k = min(n_pca, V.shape[0])
    Z = R @ V[:k].T
    ev = float((sv[:k] ** 2).sum() / (sv ** 2).sum())
    tt = np.broadcast_to((np.arange(1, T + 1, dtype=np.float32) / T)[None, :, None], (N, T, 1))
    X = np.concatenate([np.broadcast_to(Z[:, None, :], (N, T, k)), tt], -1).astype(np.float32)
    with gzip.open(path, "wb") as f:
        pickle.dump({"X": X, "Y": Y, "pca": V[:k], "explained": ev}, f)
    log.info(f"rock CCR rows -> {path}: X {X.shape} ({k} PCA components, {100 * ev:.1f} % of the rock "
             f"feature variance, + t/T), Y {Y.shape}")


def fit_proxy_gp(path, net, X_t, Y_t, va, n_pr, T, Fin, n_pca, dev, log, to_flat):
    """GP layer at the end of the rock LSTM: an exact GP per quantity (oil, water, gas) on the PCA of
    its last hidden layer, of its error on the held-out members (as train_well_lstm.py)."""
    import sys
    root = os.path.abspath(os.path.join(HERE, "..", ".."))
    if root not in sys.path:
        sys.path.insert(0, root)
    from resopt.generic_ar.gp_heads import ExactGP
    net.eval()
    box = {}
    hk = net.head[-1].register_forward_hook(lambda m, i, o: box.__setitem__("h", i[0]))
    with torch.no_grad():
        out = net(X_t[va].reshape(-1, T, Fin))
    hk.remove()
    H = box["h"].reshape(-1, box["h"].shape[-1]).double()
    R = (Y_t[va].reshape(-1, T, 3) - out).reshape(-1, 3).double()
    mu, sd = H.mean(0), H.std(0) + 1e-6
    Hs = (H - mu) / sd
    _, _, V = torch.linalg.svd(Hs - Hs.mean(0), full_matrices=False)
    k = min(n_pca, V.shape[0])
    pca = V[:k].T.contiguous()
    z = Hs @ pca
    gps = []
    for o in range(3):
        g = ExactGP(k, dev)
        g.fit(z, R[:, o])
        gps.append(g)
    ck = torch.load(path, weights_only=False)
    ck["gp"] = {"gps": [g.state() for g in gps], "h_mu": mu.float().cpu(), "h_sd": sd.float().cpu(),
                "pca": pca.float().cpu(), "note": "fitted on the held-out members (no separate check set)"}
    torch.save(ck, path + ".tmp")
    os.replace(path + ".tmp", path)
    log.info(f"GP layer: 3 GPs on {k} PCA components of the last hidden layer, saved into {path}")


def rel_err(pred, y, n_pr):
    """Relative L2 error per quantity (oil, water, gas), as train_well_lstm.py reports it."""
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
    ap.add_argument("--backbone", default="lstm", choices=["lstm", "fno1d"])
    ap.add_argument("--gp", type=int, default=1, help="lstm: fit the GP layer at the end (1) or not (0)")
    ap.add_argument("--pca", type=int, default=8)
    ap.add_argument("--dump-ccr", default="", help="write the rock CCR rows here and stop")
    ap.add_argument("--ccr-pca", type=int, default=40, help="PCA components of the rock CCR inputs")
    a = ap.parse_args()
    log = setup_logging()
    dev = torch.device("cuda")
    log.info("|-----------------------------------------------------------------|")
    log.info("|        TRAIN ROCK-TO-RATES PROXY (NO STATES, NVRS LABELS)       |")
    log.info("|-----------------------------------------------------------------|")
    log.info(f"device {torch.cuda.get_device_name(0)}")

    with gzip.open(os.path.join(DATA, "data_train_peaceman.pkl.gz"), "rb") as f:
        Y = np.asarray(pickle.load(f)["Y"], np.float32)  # (N, T, 3 N_pr)
    with gzip.open(os.path.join(DATA, "static.pkl.gz"), "rb") as f:
        st = pickle.load(f)
    N, T, n_out = Y.shape
    n_pr = n_out // 3
    k = np.asarray(st["ensemble"], np.float32)[:, :N]
    p = np.asarray(st["ensemblep"], np.float32)[:, :N]
    flt = np.asarray(st["ensemblefault"], np.float32)[:, :N]
    logk = np.log10(np.maximum(k, 1e-3)).T.reshape(N, NX, NY, NZ, order="F")
    poro = p.T.reshape(N, NX, NY, NZ, order="F")
    fault_log = np.log10(np.maximum(flt, 1e-6)).T

    # the producer order of the labels: read_compdats2, as extract_data.py and inference.py use
    from compare.sequential.misc_plotting_utils import read_compdats2
    _, producers, _ = read_compdats2(os.path.join(SIM, "NORPT_NOKH.SCH"), os.path.join(SIM, "summaryShort.inc"))
    wells = [e[-1] for e in producers]
    assert len(wells) == n_pr, (len(wells), n_pr)
    comp = completions(os.path.join(SIM, "NORPT_NOKH.SCH"), wells)
    missing = [w for w in wells if not comp[w]]
    assert not missing, f"no COMPDAT rows for {missing}"
    S = well_features(logk, poro, comp, fault_log, wells)  # (N, N_pr, F)
    mu, sd = S.reshape(-1, S.shape[-1]).mean(0), S.reshape(-1, S.shape[-1]).std(0) + 1e-6
    S = (S - mu) / sd
    eye = np.broadcast_to(np.eye(n_pr, dtype=np.float32), (N, n_pr, n_pr))
    tt = np.broadcast_to((np.arange(1, T + 1, dtype=np.float32) / T)[None, None, :, None], (N, n_pr, T, 1))
    Xw = np.concatenate([np.broadcast_to(np.concatenate([S, eye], -1)[:, :, None, :],
                                         (N, n_pr, T, S.shape[-1] + n_pr)), tt], -1)
    # labels per well: (N, N_pr, T, 3) from the oil | water | gas blocks
    Yw = np.stack([Y[..., q * n_pr:(q + 1) * n_pr] for q in range(3)], -1).transpose(0, 2, 1, 3)

    if a.dump_ccr:
        dump_ccr(a.dump_ccr, S, fault_log, Y, T, n_pr, a.ccr_pca, log)
        return
    X_t = torch.tensor(np.ascontiguousarray(Xw), device=dev)
    Y_t = torch.tensor(np.ascontiguousarray(Yw), device=dev)
    rng = np.random.default_rng(a.seed)
    # held out: the last NORNE_VAL_FRAC of the members (members 100-109 of the 110 set), the
    # members the PINO and the CCR are validated on
    n_va = max(1, int(round(float(os.environ.get("NORNE_VAL_FRAC", "0.1")) * N)))
    te = np.arange(N - n_va, N)          # never trained on, reported at the end
    _p = rng.permutation(N - n_va)
    va, tr = _p[:n_va], _p[n_va:]        # va: best epoch and the GP layer
    log.info(f"{N} members ({len(tr)} train / {len(va)} held out, same split as the LSTM well model), "
             f"{T} steps, {n_pr} producers, {Xw.shape[-1]} inputs per well (no states)")

    def to_flat(pw):  # (B, N_pr, T, 3) -> (B, T, 3 N_pr), the layout of Y
        return torch.cat([pw[..., q].transpose(1, 2) for q in range(3)], -1)

    torch.manual_seed(a.seed)
    tag = a.backbone
    if a.backbone == "lstm":
        net = RateProxyLSTM(Xw.shape[-1], 3, a.hidden, a.layers).to(dev)
    else:
        net = RateProxyFNO1d(Xw.shape[-1], T, dev).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs)
    os.makedirs(OUT_DIR, exist_ok=True)
    best, best_ep, t0 = float("inf"), -1, time.time()
    Fin = Xw.shape[-1]
    for ep in range(a.epochs):
        net.train()
        idx = tr[rng.permutation(len(tr))]
        for b in range(0, len(idx), a.batch):
            j = idx[b:b + a.batch]
            pred = net(X_t[j].reshape(-1, T, Fin)).reshape(len(j), n_pr, T, 3)
            loss = torch.mean((pred - Y_t[j]) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep % 25 == 0 or ep == a.epochs - 1:
            net.eval()
            with torch.no_grad():
                pv = net(X_t[va].reshape(-1, T, Fin)).reshape(len(va), n_pr, T, 3)
                lv = float(torch.mean((pv - Y_t[va]) ** 2))
                ro, rw, rg = rel_err(to_flat(pv), to_flat(Y_t[va]), n_pr)
            if lv < best:
                best, best_ep = lv, ep
                tmp = os.path.join(OUT_DIR, f"rate_proxy_{tag}.pt.tmp")
                torch.save({"state_dict": net.state_dict(), "epoch": ep, "val_mse": lv,
                            "rel_err": {"oil": ro, "water": rw, "gas": rg},
                            "arch": {"n_in": Fin, "hidden": a.hidden, "layers": a.layers, "backbone": tag, "T": T},
                            "feat_mu": mu, "feat_sd": sd, "wells": wells}, tmp)
                os.replace(tmp, os.path.join(OUT_DIR, f"rate_proxy_{tag}.pt"))
            log.info(f"epoch {ep:5d}  train {float(loss):.3e}  held-out {lv:.3e}  rel err oil {ro:.3f} "
                     f"water {rw:.3f} gas {rg:.3f}  best {best:.3e} @ {best_ep}  ({time.time() - t0:.0f} s)")
    ck = torch.load(os.path.join(OUT_DIR, f"rate_proxy_{tag}.pt"), weights_only=False)
    e = ck["rel_err"]
    log.info(f"saved {os.path.join(OUT_DIR, 'rate_proxy_lstm.pt')} (epoch {best_ep}, held-out MSE {best:.3e}, "
             f"rel err oil {e['oil']:.3f} water {e['water']:.3f} gas {e['gas']:.3f})")
    net.load_state_dict(ck["state_dict"]); net.eval()
    with torch.no_grad():
        pt = net(X_t[te].reshape(-1, T, Fin)).reshape(len(te), n_pr, T, 3)
        ro, rw, rg = rel_err(to_flat(pt), to_flat(Y_t[te]), n_pr)
    log.info(f"held-out members {te[0]}..{te[-1]}: rel err oil {ro:.3f} water {rw:.3f} gas {rg:.3f}")
    if a.backbone == "lstm" and a.gp:
        net.load_state_dict(ck["state_dict"])
        fit_proxy_gp(os.path.join(OUT_DIR, f"rate_proxy_{tag}.pt"), net, X_t, Y_t, va, n_pr, T, Fin, a.pca, dev, log, to_flat)


if __name__ == "__main__":
    main()
