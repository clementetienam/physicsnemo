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

"""DDPM-DSI (Zhang, Zhao, Liu et al., Water Resources Research 62, e2025WR041822, 2026).

The paper's workflow (its section 2.6), implemented here:

  1. Simulate N_prior prior models (here: NVRS-CUDA) to get COMPLETE production data
     d_i = [d_hist ; d_pred] for each m_i.
  2. Train a conditional DDPM to generate the reduced parameter field from an encoding
     of the complete production series.
       * parameter reduction: PCA for Gaussian-like fields, VQ-VAE (K = 1024 codes,
         d_e = 4, commitment beta = 0.25; eqs 16-19) for channelised fields
       * production-data encoder: Informer-style ProbSparse self-attention
         (Zhou et al. 2021; eqs 13-15): Conv1d embedding (kernel 3) to 128 channels,
         sinusoidal positions, 3 encoder layers with 8 heads, FFN 512, dropout 0.1,
         conv + adaptive pooling, linear projection to a 32-d condition
       * denoiser eps_theta(x_t, t, c): residual blocks with GroupNorm/SiLU and
         FiLM (scale-shift) injection of [t-embedding, c]; a conditional U-Net over the
         latent grid for VQ-VAE latents, an MLP-ResNet for PCA coefficient vectors
       * cosine noise schedule, loss E||eps - eps_hat||^2   (eq 10)
  3. Data-space inversion (DSI, eqs 20-25): from the short observed history and the
     prior production ensemble, sample the posterior of the COMPLETE production vector:
       normal-score transform each data component, PCA to latent xi ~ N(0, I),
       RML:  xi_rml = argmin 1/2 ||H f(xi) - d*_obs||^2_{C_D^-1} + 1/2 ||xi - xi*||^2
       with xi* ~ N(0, I), d*_obs ~ N(d_obs, C_D).
  4. Feed each posterior production sample through the encoder into the reverse
     diffusion (eq 8, Sigma_t = (1 - abar_{t-1})/(1 - abar_t) beta_t, eq 7) to obtain
     equiprobable posterior parameter fields; simulate them with NVRS to verify.

Because the diffusion model is conditioned on the complete production series and
the history-to-complete mapping is done in data space by DSI, a new assimilation
window needs only a new DSI step, not retraining (paper, contribution 1).

Settings above follow the paper's Table 1 and section 2.4 where it states them; the
U-Net widths are scaled to the latent grid size, and NVRS supplies the forward runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# ======================================================================== config
@dataclass
class DDPMDSIConfig:
    reduction: str = "PCA"  # "PCA" | "VQVAE"
    pca_rank: int = 64
    # VQ-VAE (paper section 2.4)
    vq_codes: int = 1024
    vq_dim: int = 4
    vq_beta: float = 0.25
    vq_channels: int = 64
    vq_epochs: int = 200
    # encoder (Table 1)
    enc_model: int = 128
    enc_heads: int = 8
    enc_layers: int = 3
    enc_ffn: int = 512
    enc_dropout: float = 0.1
    cond_dim: int = 32
    probsparse_c: float = 5.0
    # diffusion
    T: int = 1000
    width: int = 256
    epochs: int = 2000
    batch: int = 64
    lr: float = 2e-4
    # DSI
    dsi_rank: int = 0  # 0 = keep 99.5 % of data variance
    rml_iters: int = 300
    seed: int = 0


# ================================================================ DSI (data space)
class NormalScore:
    """Per-component empirical-CDF normal-score transform (the paper's mapping of
    prior data towards a multivariate Gaussian before PCA)."""

    def fit(self, D):
        self.sorted = np.sort(D, axis=0)
        return self

    def forward(self, D):
        from scipy.stats import norm
        n = self.sorted.shape[0]
        Z = np.empty_like(D, dtype=float)
        for j in range(D.shape[1]):
            r = np.searchsorted(self.sorted[:, j], D[:, j], side="right")
            Z[:, j] = norm.ppf(np.clip((r - 0.5) / n, 0.5 / n, 1 - 0.5 / n))
        return Z

    def inverse_torch(self, Z):
        """Differentiable inverse: piecewise-linear interpolation of the sorted prior."""
        import torch
        n = self.sorted.shape[0]
        q = torch.special.ndtr(Z) * n - 0.5  # fractional rank
        q = q.clamp(0, n - 1)
        i0 = q.floor().long().clamp(max=n - 2)
        w = q - i0
        S = torch.as_tensor(self.sorted, dtype=Z.dtype, device=Z.device)
        cols = torch.arange(S.shape[1], device=Z.device).expand_as(i0)
        return S[i0, cols] * (1 - w) + S[i0 + 1, cols] * w


class DSI:
    """Data-space inversion with RML sampling (paper eqs 20-25)."""

    def __init__(self, rank=0, iters=300, seed=0):
        self.rank, self.iters, self.seed = rank, iters, seed

    def fit(self, D_prior: np.ndarray):
        self.ns = NormalScore().fit(D_prior)
        Z = self.ns.forward(D_prior)
        self.z_mean = Z.mean(0)
        U, S, _ = np.linalg.svd((Z - self.z_mean).T / math.sqrt(len(Z) - 1), full_matrices=False)
        if self.rank <= 0:
            e = np.cumsum(S**2) / np.sum(S**2)
            self.rank = int(np.searchsorted(e, 0.995) + 1)
        self.Phi = U[:, : self.rank] * S[: self.rank]  # z = z_mean + Phi xi, xi ~ N(0, I)
        return self

    def f(self, xi):
        import torch
        z = torch.as_tensor(self.z_mean, dtype=xi.dtype, device=xi.device) + xi @ torch.as_tensor(
            self.Phi.T, dtype=xi.dtype, device=xi.device)
        return self.ns.inverse_torch(z)

    def sample(self, obs_idx: np.ndarray, d_obs: np.ndarray, Cd_diag: np.ndarray, n: int) -> np.ndarray:
        """n posterior samples of the COMPLETE data vector given d_obs at indices obs_idx."""
        import torch
        g = torch.Generator().manual_seed(self.seed)
        dt = torch.float64
        xi_star = torch.randn(n, self.rank, generator=g, dtype=dt)
        sd = torch.as_tensor(np.sqrt(Cd_diag), dtype=dt)
        d_star = torch.as_tensor(d_obs, dtype=dt) + torch.randn(n, len(d_obs), generator=g, dtype=dt) * sd
        idx = torch.as_tensor(obs_idx)
        xi = xi_star.clone().requires_grad_(True)
        opt = torch.optim.LBFGS([xi], lr=1.0, max_iter=self.iters, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            r = (self.f(xi)[:, idx] - d_star) / sd
            loss = 0.5 * (r**2).sum() + 0.5 * ((xi - xi_star) ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            return self.f(xi).numpy()


# ============================================================ encoder (Informer)
def _encoder(n_vars, cfg: DDPMDSIConfig):
    import torch
    import torch.nn as nn

    class ProbSparseAttention(nn.Module):
        """Informer ProbSparse self-attention: keep u = c ln L most informative queries
        by M(q, K) = max_j q k_j / sqrt(d) - mean_j q k_j / sqrt(d)   (eq 14-15);
        the others take the mean of V (the 'lazy' queries)."""

        def __init__(self, d, h, c, drop):
            super().__init__()
            self.h, self.dk, self.c = h, d // h, c
            self.qkv = nn.Linear(d, 3 * d)
            self.o = nn.Linear(d, d)
            self.drop = nn.Dropout(drop)

        def forward(self, x):
            B, L, D = x.shape
            q, k, v = self.qkv(x).view(B, L, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
            u = min(L, max(1, int(self.c * math.ceil(math.log(L + 1)))))
            n_sample = min(L, max(1, int(self.c * math.ceil(math.log(L + 1)))))
            ks = k[:, :, torch.randint(L, (n_sample,), device=x.device)]
            s = q @ ks.transpose(-1, -2) / math.sqrt(self.dk)
            M = s.max(-1).values - s.mean(-1)
            top = M.topk(u, dim=-1).indices  # (B, h, u)
            out = v.mean(2, keepdim=True).expand(B, self.h, L, self.dk).clone()
            qt = torch.gather(q, 2, top[..., None].expand(-1, -1, -1, self.dk))
            att = self.drop(torch.softmax(qt @ k.transpose(-1, -2) / math.sqrt(self.dk), -1))
            out.scatter_(2, top[..., None].expand(-1, -1, -1, self.dk), att @ v)
            return self.o(out.transpose(1, 2).reshape(B, L, D))

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            d = cfg.enc_model
            self.att = ProbSparseAttention(d, cfg.enc_heads, cfg.probsparse_c, cfg.enc_dropout)
            self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.ff = nn.Sequential(nn.Linear(d, cfg.enc_ffn), nn.GELU(), nn.Dropout(cfg.enc_dropout),
                                    nn.Linear(cfg.enc_ffn, d))
            self.drop = nn.Dropout(cfg.enc_dropout)

        def forward(self, x):
            x = self.n1(x + self.drop(self.att(x)))
            return self.n2(x + self.drop(self.ff(x)))

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            d = cfg.enc_model
            self.embed = nn.Conv1d(n_vars, d, 3, padding=1)
            self.layers = nn.ModuleList(Layer() for _ in range(cfg.enc_layers))
            self.out = nn.Conv1d(d, 64, 1)
            self.proj = nn.Linear(64, cfg.cond_dim)

        def forward(self, x):  # x: (B, n_vars, L)
            h = self.embed(x).transpose(1, 2)
            L, d = h.shape[1], h.shape[2]
            pos = torch.arange(L, device=x.device)[:, None]
            div = torch.exp(torch.arange(0, d, 2, device=x.device) * (-math.log(1e4) / d))
            pe = torch.zeros(L, d, device=x.device)
            pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
            h = h + pe
            for lay in self.layers:
                h = lay(h)
            h = torch.nn.functional.adaptive_avg_pool1d(self.out(h.transpose(1, 2)), 1)[..., 0]
            return self.proj(h)

    return Encoder()


# ===================================================================== VQ-VAE
def _vqvae(in_ch, cfg: DDPMDSIConfig, dims3d: bool):
    import torch
    import torch.nn as nn
    Conv = nn.Conv3d if dims3d else nn.Conv2d

    def res(c):
        return nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), Conv(c, c, 3, padding=1),
                             nn.GroupNorm(8, c), nn.SiLU(), Conv(c, c, 3, padding=1))

    class Res(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.b = res(c)

        def forward(self, x):
            return x + self.b(x)

    class VQVAE(nn.Module):
        def __init__(self):
            super().__init__()
            c = cfg.vq_channels
            self.enc = nn.Sequential(Conv(in_ch, c, 3, padding=1), Res(c), Res(c),
                                     Conv(c, 2 * c, 4, stride=2, padding=1), Res(2 * c), Res(2 * c),
                                     Conv(2 * c, 64, 3, padding=1), nn.GroupNorm(8, 64))
            self.pre = Conv(64, cfg.vq_dim, 1)
            self.codebook = nn.Embedding(cfg.vq_codes, cfg.vq_dim)
            self.codebook.weight.data.uniform_(-1 / cfg.vq_codes, 1 / cfg.vq_codes)
            self.post = Conv(cfg.vq_dim, 64, 1)
            Up = nn.ConvTranspose3d if dims3d else nn.ConvTranspose2d
            self.dec = nn.Sequential(Conv(64, 2 * c, 3, padding=1), Res(2 * c), Res(2 * c),
                                     Up(2 * c, c, 4, stride=2, padding=1), Res(c), Res(c), Conv(c, in_ch, 3, padding=1))

        def quantise(self, ze):
            flat = ze.movedim(1, -1).reshape(-1, ze.shape[1])
            idx = torch.cdist(flat, self.codebook.weight).argmin(1)  # eq 16
            zq = self.codebook(idx).view(*ze.movedim(1, -1).shape).movedim(-1, 1)
            return zq, idx

        def encode(self, x):
            return self.pre(self.enc(x))

        def decode(self, z):
            return self.dec(self.post(z))

        def forward(self, x):
            ze = self.encode(x)
            zq, _ = self.quantise(ze)
            l_vq = ((zq - ze.detach()) ** 2).mean() + cfg.vq_beta * ((ze - zq.detach()) ** 2).mean()  # eq 18
            zq_st = ze + (zq - ze).detach()  # straight-through
            xh = self.decode(zq_st)
            return xh, ((x - xh) ** 2).mean() + l_vq  # eq 19

    return VQVAE()


# ================================================================== denoisers
def _sinus(t, dim=128):
    import torch
    half = dim // 2
    f = torch.exp(-math.log(1e4) * torch.arange(half, device=t.device) / half)
    a = t[:, None].float() * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


def _denoiser(latent_shape, cfg: DDPMDSIConfig):
    import torch
    import torch.nn as nn
    w = cfg.width
    emb_in = 128 + cfg.cond_dim

    if len(latent_shape) == 1:  # PCA coefficient vector
        zdim = latent_shape[0]

        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Sequential(nn.Linear(emb_in, w), nn.SiLU(), nn.Linear(w, w))
                self.inp = nn.Linear(zdim, w)
                self.blocks = nn.ModuleList(nn.ModuleDict({"n": nn.GroupNorm(8, w), "f": nn.Sequential(
                    nn.SiLU(), nn.Linear(w, 2 * w), nn.SiLU(), nn.Linear(2 * w, w)), "film": nn.Linear(w, 2 * w)})
                    for _ in range(6))
                self.out = nn.Sequential(nn.GroupNorm(8, w), nn.SiLU(), nn.Linear(w, zdim))

            def forward(self, x, t, c):
                e = self.emb(torch.cat([_sinus(t), c], 1))
                h = self.inp(x)
                for b in self.blocks:
                    g, s = b["film"](e).chunk(2, 1)
                    h = h + b["f"](b["n"](h) * (1 + g) + s)
                return self.out(h)

        return MLP()

    dims3d = len(latent_shape) == 4
    Conv = nn.Conv3d if dims3d else nn.Conv2d
    C = latent_shape[0]

    class ResBlock(nn.Module):
        def __init__(self, ci, co):
            super().__init__()
            self.n1, self.c1 = nn.GroupNorm(8, ci), Conv(ci, co, 3, padding=1)
            self.n2, self.c2 = nn.GroupNorm(8, co), Conv(co, co, 3, padding=1)
            self.film = nn.Linear(w, 2 * co)
            self.skip = Conv(ci, co, 1) if ci != co else nn.Identity()

        def forward(self, x, e):
            h = self.c1(nn.functional.silu(self.n1(x)))
            g, s = self.film(e).chunk(2, 1)
            sh = (slice(None), slice(None)) + (None,) * (h.dim() - 2)
            h = self.n2(h) * (1 + g[sh]) + s[sh]
            return self.skip(x) + self.c2(nn.functional.silu(h))

    class Attn(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.n, self.a = nn.GroupNorm(8, c), nn.MultiheadAttention(c, 4, batch_first=True)

        def forward(self, x):
            B, c = x.shape[:2]
            h = self.n(x).flatten(2).transpose(1, 2)
            return x + self.a(h, h, h)[0].transpose(1, 2).view_as(x)

    class UNet(nn.Module):
        """Two-level conditional U-Net: res blocks + spatial attention, FiLM conditioning."""

        def __init__(self):
            super().__init__()
            ch = (64, 128)
            self.emb = nn.Sequential(nn.Linear(emb_in, w), nn.SiLU(), nn.Linear(w, w))
            self.inp = Conv(C, ch[0], 3, padding=1)
            self.d1 = nn.ModuleList([ResBlock(ch[0], ch[0]), ResBlock(ch[0], ch[0])])
            self.down = Conv(ch[0], ch[1], 3, stride=2, padding=1)
            self.mid = nn.ModuleList([ResBlock(ch[1], ch[1]), ResBlock(ch[1], ch[1])])
            self.attn = Attn(ch[1])
            self.up = nn.Upsample(scale_factor=2, mode="nearest")
            self.u1 = nn.ModuleList([ResBlock(ch[1] + ch[0], ch[0]), ResBlock(ch[0], ch[0])])
            self.out = nn.Sequential(nn.GroupNorm(8, ch[0]), nn.SiLU(), Conv(ch[0], C, 3, padding=1))

        def forward(self, x, t, c):
            e = self.emb(torch.cat([_sinus(t), c], 1))
            h0 = self.inp(x)
            for b in self.d1:
                h0 = b(h0, e)
            h = self.down(h0)
            for b in self.mid:
                h = b(h, e)
            h = self.attn(h)
            h = self.up(h)[(slice(None), slice(None)) + tuple(slice(0, s) for s in h0.shape[2:])]
            h = torch.cat([h, h0], 1)
            for b in self.u1:
                h = b(h, e)
            return self.out(h)

    return UNet()


def _cosine_betas(T, s=0.008):
    t = np.linspace(0, T, T + 1)
    f = np.cos(((t / T) + s) / (1 + s) * math.pi / 2) ** 2
    abar = f / f[0]
    return np.clip(1 - abar[1:] / abar[:-1], 1e-5, 0.999)


# ==================================================================== DDPM-DSI
class DDPMDSI:
    """fit(M, D_series) then posterior(obs_idx, d_obs, Cd, n).

    M:        (N, n_m) prior parameter vectors (e.g. log-permeability, active cells), or
              (N, *grid) arrays for the VQ-VAE path.
    D_series: (N, n_vars, L) complete production series (rates per well and time).
    """

    def __init__(self, cfg: DDPMDSIConfig | None = None, device=None):
        import torch
        self.cfg = cfg or DDPMDSIConfig()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(self.cfg.seed)

    # --- parameter reduction ------------------------------------------------
    def _fit_reduction(self, M):
        import torch
        cfg = self.cfg
        if cfg.reduction.upper() == "PCA":
            Mf = M.reshape(len(M), -1)
            self.m_mean = Mf.mean(0)
            U, S, _ = np.linalg.svd((Mf - self.m_mean).T, full_matrices=False)
            r = min(cfg.pca_rank, U.shape[1])
            self.U = U[:, :r]
            Z = (Mf - self.m_mean) @ self.U
            self.z_sd = Z.std(0) + 1e-8
            self.pca_energy = float((S[:r] ** 2).sum() / (S**2).sum())
            return Z / self.z_sd
        # VQ-VAE on the grid: M is (N, *grid)
        dims3d = M.ndim == 4
        X = torch.tensor(M[:, None], dtype=torch.float32, device=self.device)
        self.m_mu, self.m_sd = float(X.mean()), float(X.std() + 1e-8)
        X = (X - self.m_mu) / self.m_sd
        self.vq = _vqvae(1, cfg, dims3d).to(self.device)
        opt = torch.optim.Adam(self.vq.parameters(), lr=2e-4)
        for _ in range(cfg.vq_epochs):
            for b in torch.randperm(len(X)).split(8):
                _, loss = self.vq(X[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            Z = torch.cat([self.vq.quantise(self.vq.encode(X[b]))[0] for b in torch.arange(len(X)).split(16)])
        self.z_scale = float(Z.std() + 1e-8)
        self._vq_latent_shape = tuple(Z.shape[1:])
        return (Z / self.z_scale).cpu().numpy()

    def _decode(self, Z):
        import torch
        if self.cfg.reduction.upper() == "PCA":
            return self.m_mean + (Z * self.z_sd) @ self.U.T
        with torch.no_grad():
            z = torch.tensor(Z * self.z_scale, dtype=torch.float32, device=self.device)
            zq, _ = self.vq.quantise(z)  # snap to the codebook before decoding
            return (self.vq.decode(zq) * self.m_sd + self.m_mu)[:, 0].cpu().numpy()

    # --- training -----------------------------------------------------------
    def fit(self, M: np.ndarray, D_series: np.ndarray, log_every=0):
        import torch
        cfg = self.cfg
        Z = self._fit_reduction(np.asarray(M, np.float64))
        self.d_shape = D_series.shape[1:]
        self.d_mu = D_series.mean(axis=(0, 2), keepdims=True)
        self.d_sd = D_series.std(axis=(0, 2), keepdims=True) + 1e-8
        Dn = (D_series - self.d_mu) / self.d_sd
        self.dsi = DSI(cfg.dsi_rank, cfg.rml_iters, cfg.seed).fit(D_series.reshape(len(D_series), -1))
        self.enc = _encoder(D_series.shape[1], cfg).to(self.device)
        self.net = _denoiser(Z.shape[1:], cfg).to(self.device)
        betas = _cosine_betas(cfg.T)
        self.beta = torch.tensor(betas, dtype=torch.float32, device=self.device)
        self.abar = torch.cumprod(1 - self.beta, 0)
        params = list(self.enc.parameters()) + list(self.net.parameters())
        opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=1e-4)
        Zt = torch.tensor(Z, dtype=torch.float32, device=self.device)
        Dt = torch.tensor(Dn, dtype=torch.float32, device=self.device)
        N = len(Zt)
        self.loss_history = []
        for ep in range(cfg.epochs):
            idx = torch.randint(0, N, (min(cfg.batch, N),), device=self.device)
            x0, c = Zt[idx], self.enc(Dt[idx])
            t = torch.randint(0, cfg.T, (len(idx),), device=self.device)
            eps = torch.randn_like(x0)
            ab = self.abar[t].view(-1, *([1] * (x0.dim() - 1)))
            xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps  # eq 4
            loss = ((self.net(xt, t, c) - eps) ** 2).mean()  # eq 10
            opt.zero_grad()
            loss.backward()
            opt.step()
            self.loss_history.append(float(loss))
            if log_every and ep % log_every == 0:
                print(f"  [ddpm-dsi] epoch {ep:5d}  loss {float(loss):.4f}", flush=True)
        return self

    # --- generation ---------------------------------------------------------
    def generate(self, D_series: np.ndarray) -> np.ndarray:
        """One parameter field per production series (reverse diffusion, eq 8)."""
        import torch
        self.enc.eval()
        with torch.no_grad():
            c = self.enc(torch.tensor((D_series - self.d_mu) / self.d_sd, dtype=torch.float32, device=self.device))
            n = len(c)
            shape = (n, *self._latent_shape())
            x = torch.randn(shape, device=self.device)
            for t in reversed(range(self.cfg.T)):
                tt = torch.full((n,), t, device=self.device, dtype=torch.long)
                eps = self.net(x, tt, c)
                b, ab = self.beta[t], self.abar[t]
                ab_prev = self.abar[t - 1] if t > 0 else torch.tensor(1.0, device=self.device)
                x = (x - b / (1 - ab).sqrt() * eps) / (1 - b).sqrt()
                if t > 0:
                    x = x + ((1 - ab_prev) / (1 - ab) * b).sqrt() * torch.randn_like(x)  # eq 7
        self.enc.train()
        return self._decode(x.cpu().numpy())

    def _latent_shape(self):
        if self.cfg.reduction.upper() == "PCA":
            return (self.U.shape[1],)
        return tuple(self._vq_latent_shape)

    def posterior(self, obs_idx: np.ndarray, d_obs: np.ndarray, Cd_diag: np.ndarray, n: int):
        """DSI on the observed history -> n complete production samples -> n parameter fields.

        ``obs_idx`` indexes the flattened (n_vars * L) production vector."""
        D_post = self.dsi.sample(obs_idx, d_obs, Cd_diag, n).reshape(n, *self.d_shape)
        return self.generate(D_post), D_post
