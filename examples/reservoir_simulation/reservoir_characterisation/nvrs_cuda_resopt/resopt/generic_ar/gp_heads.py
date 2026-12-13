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
# Probabilistic (Gaussian-process) well models, no analytical Peaceman anywhere (the user, 2026-12-05).
# Inputs are the plain completion features of train.well_features without pm (18 columns: mean
# scaled pressure, Sw, Sg, log10 k at the completions, rate target, BHP limit, is_inj, on BHP, T,
# and the flow map's 9 dt features); labels NVRS's delivered oil, water, gas and BHP.
#
#   gp_lstm, gp_fno1d -- deep kernel learning: the trained network (train_heads_plain) learns the
#       features; an exact GP per output on its last hidden layer (PCA-reduced, ARD RBF kernel)
#       models the network's error, fitted on runs the network never saw, so the GP's variance is
#       the network's out-of-sample uncertainty.  Mean = network + GP mean of the residual.
#   gp_ccr -- Etienam's CCR with every polynomial expert replaced by a GP: k-means in the joint
#       (x, y) space, the MLP classifier, and one exact GP per cluster and output on the min-max
#       inputs; soft inference gives a mixture of GPs (mean sum_k w_k mu_k, variance
#       sum_k w_k (s_k^2 + mu_k^2) - mean^2).
#
# GPHead.forward(F) gives the mean (..., 4) in the labels' scaling, so it drops in wherever a well
# model does (train.head_physical); GPHead.mean_var(F) gives the mean and the variance.
#
#   python -m resopt.generic_ar.gp_heads --config config/small3p_mps.yaml
import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn


def log(msg):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} - gp_heads - INFO - {msg}", flush=True)


# ---------------------------------------------------------------------------------- exact GP
class ExactGP(nn.Module):
    """y = m + f(x) + e, f ~ GP(0, s_f^2 exp(-0.5 |(x - x')/l|^2)) (ARD), e ~ N(0, s_n^2); one output.
    Hyperparameters by maximising the log marginal likelihood (Adam), all on the GPU, in float64
    (duplicate rows -- a shut well repeats its features -- make the float32 kernel singular); the
    noise variance is floored at 1e-6 of the signal's."""
    DT = torch.float64

    def __init__(self, d, device):
        super().__init__()
        self.log_l = nn.Parameter(torch.zeros(d, device=device, dtype=self.DT))
        self.log_sf = nn.Parameter(torch.zeros((), device=device, dtype=self.DT))
        self.log_sn = nn.Parameter(torch.tensor(-2.0, device=device, dtype=self.DT))
        self.m = nn.Parameter(torch.zeros((), device=device, dtype=self.DT))
        for b in ("X", "alpha", "L"):
            self.register_buffer(b, torch.zeros(0, device=device, dtype=self.DT))

    def K(self, A, B):
        l_ = self.log_l.exp()
        return self.log_sf.exp() ** 2 * torch.exp(-0.5 * torch.cdist(A / l_, B / l_) ** 2)

    def _sn2(self):
        return self.log_sn.exp() ** 2 + 1e-6 * self.log_sf.exp() ** 2 + 1e-10

    def fit(self, X, y, iters=150, lr=0.05, n_hyp=1500, n_max=3000, seed=0):
        X, y = X.to(self.DT), y.to(self.DT)
        g = torch.Generator(device=X.device).manual_seed(seed)
        if len(X) > n_max:
            i = torch.randperm(len(X), generator=g, device=X.device)[:n_max]
            X, y = X[i], y[i]
        with torch.no_grad():
            self.m.fill_(float(y.mean()))
            self.log_sf.fill_(math.log(float(y.std()) + 1e-6))
            self.log_sn.fill_(math.log(0.1 * float(y.std()) + 1e-6))
            self.log_l.fill_(math.log(float(X.std(0).mean()) + 1e-3))
        Xh, yh = X, y
        if len(X) > n_hyp:
            i = torch.randperm(len(X), generator=g, device=X.device)[:n_hyp]
            Xh, yh = X[i], y[i]
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        I = torch.eye(len(Xh), device=X.device)
        for _ in range(iters):
            opt.zero_grad()
            Kh = self.K(Xh, Xh) + self._sn2() * I
            L = torch.linalg.cholesky(Kh)
            r = (yh - self.m)[:, None]
            a = torch.cholesky_solve(r, L)
            nll = 0.5 * (r * a).sum() + torch.log(torch.diagonal(L)).sum()
            nll.backward()
            opt.step()
        with torch.no_grad():
            Kx = self.K(X, X) + self._sn2() * torch.eye(len(X), device=X.device, dtype=self.DT)
            L = torch.linalg.cholesky(Kx)
            self.X, self.L = X.clone(), L
            self.alpha = torch.cholesky_solve((y - self.m)[:, None], L)[:, 0]
        return float(nll) / len(Xh)

    @torch.no_grad()
    def predict(self, Xs, chunk=8192):
        dt0, Xs = Xs.dtype, Xs.to(self.DT)
        mu, var = [], []
        for b in range(0, len(Xs), chunk):
            ks = self.K(Xs[b:b + chunk], self.X)
            mu.append(self.m + ks @ self.alpha)
            v = torch.cholesky_solve(ks.T, self.L)
            var.append((self.log_sf.exp() ** 2 - (ks * v.T).sum(1)).clamp(min=0) + self._sn2())
        return torch.cat(mu).to(dt0), torch.cat(var).to(dt0)

    def state(self):
        return {k: v.detach().cpu() for k, v in self.state_dict().items()}

    @classmethod
    def from_state(cls, s, device):
        gp = cls(len(s["log_l"]), device)
        for k in ("X", "alpha", "L"):
            setattr(gp, k, s[k].to(device))
        gp.load_state_dict({k: v.to(device) for k, v in s.items()})
        return gp


# ---------------------------------------------------------------------------------- the heads
def _last_layer(head):
    """The well model's last linear / 1x1-conv layer (its input is the network's last hidden layer)."""
    last = None
    for m in head.modules():
        if isinstance(m, (nn.Linear, nn.Conv1d)):
            last = m
    return last


class GPHead(nn.Module):
    """A probabilistic well model: ``kind`` dkl (network + GP on its hidden features) or ccr (CCR
    with GP experts).  forward -> mean; mean_var -> (mean, variance), labels' scaling."""

    def __init__(self, kind, base, gps, extra, device):
        super().__init__()
        self.kind, self.base, self.extra = kind, base, extra
        self.gps = nn.ModuleList(gps)
        self.n_out, self.on_col, self.pm, self.backbone = base.n_out, base.on_col, None, "gp_" + base.backbone
        self.n_feat = base.n_feat
        self.dev = device

    def _hidden(self, F):
        """(rows, n_hidden) last hidden layer of the network for F (..., n_feat), and its output."""
        box = {}
        lay = _last_layer(self.base)
        hk = lay.register_forward_hook(lambda m, i, o: box.__setitem__("h", i[0]))
        try:
            out = self.base(F)
        finally:
            hk.remove()
        h = box["h"]
        if isinstance(lay, nn.Conv1d):  # 1D FNO: (wells, channels, time) -> (time, wells, channels)
            h = h.permute(2, 0, 1)[:out.shape[0]] if out.dim() == 3 else h.permute(2, 0, 1)[:1]
        h = h.reshape(-1, h.shape[-1])
        assert len(h) == out.reshape(-1, out.shape[-1]).shape[0], (h.shape, out.shape)
        return h, out

    def _z(self, h):
        e = self.extra
        return ((h - e["h_mu"]) / e["h_sd"]) @ e["pca"]

    @torch.no_grad()
    def mean_var(self, F):
        sh = F.shape[:-1]
        if self.kind == "dkl":
            h, out = self._hidden(F)
            z = self._z(h)
            mu = out.reshape(-1, self.n_out).clone()
            var = torch.zeros_like(mu)
            for o, gp in enumerate(self.gps):
                m_, v_ = gp.predict(z)
                mu[:, o] += m_
                var[:, o] = v_
        else:  # CCR with GP experts, soft mixture
            c = self.base
            x = c._sel(F.reshape(-1, c.n_feat))
            xn = c._xn(x)
            w = torch.softmax(c.cls(xn).view(-1, c.n_out, c.K), -1)
            span = (c.y_hi - c.y_lo).clamp(min=1e-9)
            mu = torch.zeros(len(xn), c.n_out, device=xn.device)
            m2 = torch.zeros_like(mu)
            for o in range(c.n_out):
                for k in range(c.K):
                    gp = self.extra["idx"].get((o, k))
                    if gp is None:
                        continue
                    m_, v_ = self.gps[gp].predict(xn)
                    mu[:, o] += w[:, o, k] * m_
                    m2[:, o] += w[:, o, k] * (v_ + m_ ** 2)
                tot = w[:, o, [k for k in range(c.K) if (o, k) in self.extra["idx"]]].sum(1).clamp(min=1e-9)
                mu[:, o] /= tot
                m2[:, o] /= tot
            var = (m2 - mu ** 2).clamp(min=0) * span ** 2
            mu = mu * span + c.y_lo
        return mu.reshape(*sh, self.n_out), var.reshape(*sh, self.n_out)

    def forward(self, F):
        return self.mean_var(F)[0]

    # -- save / load -------------------------------------------------------------------------
    def state(self):
        ex = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in self.extra.items()}
        return {"kind": self.kind, "gps": [g.state() for g in self.gps], "extra": ex}


def load_gp_head(ck, name, device):
    """GPHead ``name`` (gp_lstm, gp_fno1d, gp_ccr) from a checkpoint (ck['gp_heads'])."""
    from .model import build_head
    s = ck["gp_heads"][name]
    base_kind = name.split("_", 1)[1]
    base = build_head(dict(ck, head=ck[f"head_gpbase_{base_kind}"], head_arch=ck[f"head_arch_gpbase_{base_kind}"],
                           peaceman=None), device).eval()
    base.pm = None
    gps = [ExactGP.from_state(g, device) for g in s["gps"]]
    ex = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in s["extra"].items()}
    return GPHead(s["kind"], base, gps, ex, device).eval()


# ---------------------------------------------------------------------------------- training
def _rows(data, sel=None):
    F = torch.cat([f[m[..., 0] > 0] for f, _, m in (data if sel is None else [data[i] for i in sel])])
    Y = torch.cat([y[m[..., 0] > 0] for _, y, m in (data if sel is None else [data[i] for i in sel])])
    return F, Y


def build_dkl(base, data_gp, dev, n_pca=8):
    """GP of the network's held-out error on its (PCA-reduced) last hidden layer."""
    base.eval()
    tmp = GPHead("dkl", base, [], {}, dev)
    H, R = [], []
    with torch.no_grad():
        for f, y, m in data_gp:
            h, out = tmp._hidden(f)
            sel = (m[..., 0] > 0).reshape(-1)
            H.append(h[sel]); R.append((y.reshape(-1, base.n_out) - out.reshape(-1, base.n_out))[sel])
    H, R = torch.cat(H), torch.cat(R)
    mu, sd = H.mean(0), H.std(0) + 1e-6
    Hs = (H - mu) / sd
    _, _, V = torch.linalg.svd(Hs - Hs.mean(0), full_matrices=False)
    pca = V[:n_pca].T.contiguous()
    tmp.extra = {"h_mu": mu, "h_sd": sd, "pca": pca}
    z = tmp._z(H)
    gps = []
    for o in range(base.n_out):
        gp = ExactGP(n_pca, dev)
        gp.fit(z, R[:, o])
        gps.append(gp)
    return GPHead("dkl", base, gps, tmp.extra, dev)


def build_gp_ccr(ccr, X, Y, dev, min_rows=10):
    """The CCR's k-means clusters and classifier kept; every expert a GP on the min-max inputs."""
    c = ccr.eval()
    with torch.no_grad():
        x = c._sel(X)
        xn, yn = c._xn(x), c._yn(Y)
        lab = c.labels(xn, yn)
    gps, idx = [], {}
    for o in range(c.n_out):
        for k in range(c.K):
            sel = lab[:, o] == k
            if int(sel.sum()) < min_rows:
                continue
            gp = ExactGP(xn.shape[1], dev)
            gp.fit(xn[sel], yn[sel, o])
            idx[(o, k)] = len(gps)
            gps.append(gp)
    return GPHead("ccr", c, gps, {"idx": idx}, dev)


@torch.no_grad()
def calibration(head, data):
    """Held-out MSE (labels' scaling), share of labels inside the 95 % band, and mean NLL."""
    F, Y = _rows(data)
    mu, var = head.mean_var(F)
    var = var.clamp(min=1e-10)
    z = (Y - mu) / var.sqrt()
    return {"mse": float(((Y - mu) ** 2).mean()), "cover95": float((z.abs() <= 1.96).float().mean()),
            "nll": float((0.5 * (z ** 2 + torch.log(2 * math.pi * var))).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/small3p_mps.yaml")
    ap.add_argument("--gp-runs", type=int, default=10, help="NVRS runs the networks never saw: the GP's data")
    ap.add_argument("--test", type=int, default=5, help="NVRS runs for the calibration check only")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--kinds", default="lstm,fno1d,ccr", help="which GP well models to build")
    a = ap.parse_args()
    from pathlib import Path
    from resopt.hm.param import _device
    from resopt.study import Study, load_cfg
    from .dataset import load_run, scaled
    from .infer import Scales
    from .train import head_targets_seq, well_features_seq
    from .train_heads_plain import build, masked_mse
    st = Study(load_cfg(a.config))
    st.log = lambda *x, **k: None
    dev = _device()
    path = st.surrogate_path()
    ck = torch.load(path, map_location="cpu", weights_only=False)
    s = Scales.from_dict(ck["scales"])
    outs = [o for o in st.state["prior_outputs"] if o]
    data = []
    with torch.no_grad():
        for o in outs:
            deck = Path(o).parent / "FIELD.DATA"
            run = load_run(Path(o), deck if deck.exists() else Path(outs[0]).parent / "FIELD.DATA")
            if not run.wells:
                continue
            u, q = scaled(run, s)
            F = well_features_seq(torch.tensor(u, device=dev)[1:], torch.tensor(run.static, device=dev), run.wells,
                                  torch.tensor(q, device=dev), s, run, None)
            Y, M = head_targets_seq(run, s, dev)
            T = min(len(F), len(Y))
            data.append((F[:T].float(), Y[:T], M[:T]))
    n = len(data)
    te = data[n - a.test:]
    gpd = data[n - a.test - a.gp_runs:n - a.test]
    tr = data[:n - a.test - a.gp_runs]
    log(f"{n} NVRS runs: {len(tr)} train the networks, {len(gpd)} (never seen by them) fit the GPs, "
        f"{len(te)} only check the calibration; plain features, no Peaceman")
    res, store = {}, {}
    for kind in [k_.strip() for k_ in a.kinds.split(",") if k_.strip()]:
        torch.manual_seed(0)
        h = build(kind, dev)
        if kind == "ccr":
            X, Yr = _rows(tr)
            h.fit(X, Yr)
            h.fit_classifier(X, Yr)
        opt = torch.optim.AdamW(h.parameters(), lr=1e-3 if kind != "ccr" else 3e-4, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
        best, best_sd = np.inf, None
        for ep in range(a.epochs):
            h.train()
            for i in torch.randperm(len(tr)).tolist():
                f, y, m = tr[i]
                loss = masked_mse(h(f), y, m) + (h.ce(f, y, m) if kind == "ccr" else 0.0)
                opt.zero_grad(); loss.backward(); opt.step()
            sch.step()
            h.eval()
            with torch.no_grad():
                v = float(np.mean([float(masked_mse(h(f), y, m)) for f, y, m in gpd]))
            if v < best:
                best, best_sd = v, {k_: t_.detach().clone() for k_, t_ in h.state_dict().items()}
        h.load_state_dict(best_sd)
        h.eval()
        t0 = time.time()
        if kind == "ccr":
            X, Yr = _rows(tr + gpd)
            g = build_gp_ccr(h, X, Yr, dev)
        else:
            g = build_dkl(h, gpd, dev)
        with torch.no_grad():
            Fte, Yte = _rows(te)
            base_mse = float(((h(Fte) - Yte) ** 2).mean())
        c = calibration(g, te)
        res[f"gp_{kind}"] = dict(c, base_mse=base_mse, n_gps=len(g.gps), fit_s=time.time() - t0)
        log(f"gp_{kind}: {len(g.gps)} GPs fitted in {time.time() - t0:.1f}s; held-out MSE {c['mse']:.4e} "
            f"(network alone {base_mse:.4e}), 95 % band covers {100 * c['cover95']:.1f} % of the NVRS labels, NLL {c['nll']:.3f}")
        ck[f"head_gpbase_{kind}"] = {k_: t_.cpu() for k_, t_ in h.state_dict().items()}
        ck[f"head_arch_gpbase_{kind}"] = h.arch() if kind == "ccr" else {
            "n_feat": h.n_feat, "n_out": h.n_out, "est": None, "on_col": h.on_col, "backbone": kind,
            "bounded": False, "drop": None, "fno_modes": 13}
        store[f"gp_{kind}"] = g.state()
    ck["gp_heads"] = store
    ck["gp_heads_report"] = res
    tmp = str(path) + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, path)
    log(f"checkpoint updated with gp_lstm, gp_fno1d, gp_ccr: {res}")


if __name__ == "__main__":
    main()
