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

"""Parameterisations of non-Gaussian rock fields for history matching.

An ensemble method (aREKI, ES-MDA, EnKF, EnRML, IES) or DGN updates a latent vector z;
the forward model sees the field decode(z).  Kalman-type updates are linear and
Gaussian, so a channelised field updated directly loses its channels; updating a
latent space that the decoder maps back onto the prior's geology keeps them.  This
follows the 2D GenAI workflow (physicsnemo-sym, GenAI_workflows/2D/src/Inverse_problem.py)
and extends it to 3D (layers as channels).

    P = make("vcae", dims=(nx, ny, nz), lo=ln(kmin), hi=ln(kmax))
    P.fit(library)            # (n_lib, n) log-permeability realisations of the prior
    Z = P.encode(M)           # (N, n) -> (N, d)
    M = P.decode(Z)           # (N, d) -> (N, n), clipped to [lo, hi]

Methods (``METHODS``):
  none          the field itself
  pca           principal components of the library, whitened scores, 99.9% energy
  dct           2-D DCT per layer, the lowest ``dct_keep`` fraction of frequencies in x and y
  ksvd          sparse coding over a learned overcomplete dictionary (orthogonal matching
                pursuit, ``ksvd_sparsity`` atoms)
  kmeans        coefficients over K-means cluster centres of the library (least squares)
  normal_score  per-value quantile transform to a standard normal (and back)
  logit         logit of the field scaled to its bounds
  level_set     signed distance to the sand/non-sand boundary (facies by K-means), decoded
                through a smoothed Heaviside to facies, and facies to property means
  autoencoder   convolutional autoencoder (deterministic latent)
  vcae          variational convolutional autoencoder (the mean of q(z|x) as the latent)
  gan           DCGAN generator; encode by optimising z to reproduce the field
  wgan          Wasserstein GAN with gradient penalty; encode as for gan
  ddim          denoising diffusion model; encode by deterministic DDIM inversion to noise,
                decode by DDIM sampling from it

Everything is PyTorch on ``device`` (the Ada GPU by default): no scikit-learn, SciPy or CuPy.
"""

from __future__ import annotations

import math
import os

import numpy as np

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

METHODS = ("none", "pca", "dct", "ksvd", "kmeans", "normal_score", "logit", "level_set",
           "autoencoder", "vcae", "gan", "wgan", "ddim", "direct")


def _device(dev=None):
    """The GPU to use: ``dev`` if given, else the one named by RESOPT_GPU_NAME (default Ada)."""
    import torch
    if dev:
        return torch.device(dev)
    if not torch.cuda.is_available():
        return torch.device("cpu")
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    want = os.environ.get("RESOPT_GPU_NAME", "Ada")
    for i, n in enumerate(names):
        if want.lower() in n.lower():
            return torch.device(f"cuda:{i}")
    return torch.device("cuda:0")


class Param:
    """Everything runs in PyTorch on ``device``; numpy in and out."""
    name = "none"
    neural = False

    def __init__(self, dims, lo, hi, **kw):
        import torch
        self.torch = torch
        self.dims = tuple(dims)
        self.n = int(np.prod(dims))
        self.lo, self.hi = float(lo), float(hi)
        self.kw = kw
        self.dev = _device(kw.get("device"))
        self.dt = torch.float32

    def T(self, x):
        return self.torch.as_tensor(np.asarray(x, float), dtype=self.dt, device=self.dev)

    @staticmethod
    def N(x):
        return x.detach().cpu().numpy().astype(float)

    def fit(self, lib):
        return self

    def _enc(self, M):
        return M

    def _dec(self, Z):
        return Z

    def encode(self, M):
        with self.torch.no_grad():
            return self.N(self._enc(self.T(np.atleast_2d(M))))

    def decode(self, Z):
        with self.torch.no_grad():
            X = self._dec(self.T(np.atleast_2d(Z)))
            X = self.torch.nan_to_num(X, nan=0.5 * (self.lo + self.hi))
            return self.N(X.clamp(self.lo, self.hi))

    @property
    def dim(self):
        return self.n


# ----------------------------------------------------------------- linear / transform methods
class PCA(Param):
    name = "pca"

    def fit(self, lib):
        torch = self.torch
        L = self.T(lib)
        self.mu = L.mean(0)
        U, s, Vt = torch.linalg.svd(L - self.mu, full_matrices=False)
        e = torch.cumsum(s ** 2, 0) / torch.sum(s ** 2)
        k = int(min(int(torch.searchsorted(e, torch.tensor(self.kw.get("energy", 0.999), device=self.dev))) + 1,
                    self.kw.get("max_components", 400), len(s)))
        self.B = (s[:k, None] / math.sqrt(len(lib) - 1)) * Vt[:k]  # m = mu + z B, z ~ N(0, I)
        self.Bp = torch.linalg.pinv(self.B)
        return self

    def _enc(self, M):
        return (M - self.mu) @ self.Bp

    def _dec(self, Z):
        return self.mu + Z @ self.B

    @property
    def dim(self):
        return self.B.shape[0]


def _dct_matrix(n, dev, dt):
    """Orthonormal DCT-II matrix C (n, n): X = C x."""
    import torch
    k = torch.arange(n, device=dev, dtype=dt)[:, None]
    i = torch.arange(n, device=dev, dtype=dt)[None]
    C = torch.cos(math.pi * (2 * i + 1) * k / (2 * n)) * math.sqrt(2.0 / n)
    C[0] /= math.sqrt(2.0)
    return C


class DCT(Param):
    name = "dct"

    def fit(self, lib=None):
        nx, ny, _ = self.dims
        p = float(self.kw.get("dct_keep", 0.3))
        self.kx, self.ky = max(1, math.ceil(p * nx)), max(1, math.ceil(p * ny))
        self.Cx = _dct_matrix(nx, self.dev, self.dt)[:self.kx]  # (kx, nx): the low frequencies
        self.Cy = _dct_matrix(ny, self.dev, self.dt)[:self.ky]
        return self

    def _enc(self, M):
        nx, ny, nz = self.dims
        G = M.reshape(-1, nz, ny, nx)
        return (self.Cy @ G @ self.Cx.T).reshape(len(M), -1)  # (N, nz, ky, kx)

    def _dec(self, Z):
        nx, ny, nz = self.dims
        C = Z.reshape(-1, nz, self.ky, self.kx)
        return (self.Cy.T @ C @ self.Cx).reshape(len(Z), -1)

    @property
    def dim(self):
        return self.kx * self.ky * self.dims[2]


def _omp(D, X, s):
    """Batched orthogonal matching pursuit: codes (N, k) with ``s`` atoms each, X ~ codes D.
    D (k, n) has unit-norm rows."""
    import torch
    N, k = X.shape[0], D.shape[0]
    R = X.clone()
    idx = torch.zeros(N, 0, dtype=torch.long, device=X.device)
    coef = None
    G = D @ D.T
    for _ in range(min(s, k)):
        c = (R @ D.T).abs()
        c.scatter_(1, idx, -1.0)  # never pick an atom twice
        idx = torch.cat([idx, c.argmax(1, keepdim=True)], 1)
        A = D[idx]  # (N, j, n)
        Gs = G[idx[:, :, None], idx[:, None, :]] + 1e-6 * torch.eye(idx.shape[1], device=X.device)
        b = torch.einsum("bjn,bn->bj", A, X)
        coef = torch.linalg.solve(Gs, b)
        R = X - torch.einsum("bj,bjn->bn", coef, A)
    Z = torch.zeros(N, k, device=X.device, dtype=X.dtype)
    if coef is not None:
        Z.scatter_(1, idx, coef)
    return Z


class KSVD(Param):
    """K-SVD dictionary learning with OMP sparse codes (Aharon, Elad & Bruckstein 2006): the
    sparsity is honoured (the 2D script's lasso solver ignored it)."""
    name = "ksvd"

    def fit(self, lib):
        torch = self.torch
        L = self.T(lib)
        self.mu = L.mean(0)
        X = L - self.mu
        k = int(min(self.kw.get("ksvd_atoms", 100), len(X)))
        self.s = int(self.kw.get("ksvd_sparsity", 20))
        g = torch.Generator(device="cpu").manual_seed(0)
        D = X[torch.randperm(len(X), generator=g)[:k].to(self.dev)].clone()
        D = D / D.norm(dim=1, keepdim=True).clamp(min=1e-9)
        for _ in range(int(self.kw.get("ksvd_iters", 10))):
            Z = _omp(D, X, self.s)
            for j in range(k):
                users = torch.nonzero(Z[:, j]).squeeze(1)
                if len(users) == 0:
                    D[j] = X[torch.randint(len(X), (1,), generator=g).item()]
                    D[j] /= D[j].norm().clamp(min=1e-9)
                    continue
                Z[users, j] = 0
                E = X[users] - Z[users] @ D  # residual without atom j
                U, S, Vt = torch.linalg.svd(E, full_matrices=False)  # rank-1 update
                D[j] = Vt[0]
                Z[users, j] = S[0] * U[:, 0]
        self.D = D
        return self

    def _enc(self, M):
        return _omp(self.D, M - self.mu, self.s)

    def _dec(self, Z):
        return self.mu + Z @ self.D

    @property
    def dim(self):
        return self.D.shape[0]


def _kmeans(X, k, iters=100, seed=0):
    """k-means++ initialisation, then Lloyd iterations, on the GPU."""
    import torch
    g = torch.Generator(device="cpu").manual_seed(seed)
    C = X[torch.randint(len(X), (1,), generator=g).item()][None]
    for _ in range(1, k):
        d = torch.cdist(X, C).min(1).values ** 2
        p = (d / d.sum()).cpu()
        C = torch.cat([C, X[torch.multinomial(p, 1, generator=g).item()][None]])
    for _ in range(iters):
        lab = torch.cdist(X, C).argmin(1)
        Cn = torch.zeros_like(C).index_add_(0, lab, X)
        cnt = torch.bincount(lab, minlength=k).clamp(min=1)[:, None].to(X.dtype)
        Cn = Cn / cnt
        if torch.allclose(Cn, C):
            break
        C = Cn
    return C, lab


class KMeans(Param):
    name = "kmeans"

    def fit(self, lib):
        L = self.T(lib)
        self.C, _ = _kmeans(L, int(min(self.kw.get("kmeans_clusters", 100), len(L))))
        self.Cp = self.torch.linalg.pinv(self.C)
        return self

    def _enc(self, M):
        return M @ self.Cp

    def _dec(self, Z):
        return Z @ self.C

    @property
    def dim(self):
        return self.C.shape[0]


class NormalScore(Param):
    """Empirical CDF of the library values -> standard normal quantiles (and back)."""
    name = "normal_score"

    def fit(self, lib):
        torch = self.torch
        v = self.T(lib).reshape(-1)
        q = torch.linspace(0, 1, 2001, device=self.dev)[1:-1]
        self.xq = torch.quantile(v[torch.randperm(len(v), device=self.dev)[:1_000_000]], q)
        self.zq = math.sqrt(2) * torch.erfinv(2 * q - 1)
        return self

    @staticmethod
    def _interp(x, xp, fp):
        import torch
        i = torch.searchsorted(xp, x.contiguous()).clamp(1, len(xp) - 1)
        x0, x1, f0, f1 = xp[i - 1], xp[i], fp[i - 1], fp[i]
        w = ((x - x0) / (x1 - x0).clamp(min=1e-12)).clamp(0, 1)
        return f0 + w * (f1 - f0)

    def _enc(self, M):
        return self._interp(M, self.xq, self.zq)

    def _dec(self, Z):
        return self._interp(Z, self.zq, self.xq)


class Logit(Param):
    name = "logit"

    def _enc(self, M):
        j = ((M - self.lo) / (self.hi - self.lo)).clamp(1e-6, 1 - 1e-6)
        return self.torch.log(j / (1 - j))

    def _dec(self, Z):
        return self.lo + (self.hi - self.lo) * self.torch.sigmoid(Z)


class LevelSet(Param):
    """Two facies (sand / non-sand, split by 2-means on the library values): the latent is
    the signed distance (cells, per layer) to the sand boundary -- negative inside sand --
    computed exactly on the GPU; decoding applies a smoothed Heaviside H_eps(-phi) and maps
    facies to the library's facies means."""
    name = "level_set"

    def fit(self, lib):
        torch = self.torch
        L = self.T(lib)
        v = L.reshape(-1, 1)[torch.randperm(L.numel(), device=self.dev)[:200_000]]
        C, _ = _kmeans(v, 2)
        self.cut = float(C.mean())
        self.m_lo = float(L[L < self.cut].mean())
        self.m_hi = float(L[L >= self.cut].mean())
        self.eps = float(self.kw.get("levelset_eps", 1.0))
        nx, ny, _ = self.dims
        yy, xx = torch.meshgrid(torch.arange(ny, device=self.dev), torch.arange(nx, device=self.dev), indexing="ij")
        self.P = torch.stack([yy.reshape(-1), xx.reshape(-1)], 1).to(self.dt)  # (ny*nx, 2)
        self.Dm = torch.cdist(self.P, self.P)  # pairwise cell distances of a layer
        return self

    def _enc(self, M):
        torch = self.torch
        nx, ny, nz = self.dims
        S = (M >= self.cut).reshape(-1, nz, ny * nx)  # (N, nz, cells)
        big = torch.tensor(1e6, device=self.dev, dtype=self.dt)
        out = torch.empty(S.shape, device=self.dev, dtype=self.dt)
        for b in range(S.shape[0]):
            for k in range(nz):
                s = S[b, k]
                d_to_sand = torch.where(s[None], self.Dm, big).min(1).values      # 0 in sand
                d_to_shale = torch.where(~s[None], self.Dm, big).min(1).values    # 0 in shale
                phi = torch.where(s, -d_to_shale, d_to_sand)
                if s.all():
                    phi = torch.full_like(phi, -5.0)
                elif not s.any():
                    phi = torch.full_like(phi, 5.0)
                out[b, k] = phi
        return out.reshape(len(M), -1)

    def _dec(self, Z):
        H = 0.5 * (1 + (2 / math.pi) * self.torch.atan(-Z / self.eps))
        return self.m_lo + (self.m_hi - self.m_lo) * H


# ----------------------------------------------------------------- neural methods
class _Neural(Param):
    neural = True

    joint = False  # perm and porosity together (fit with poro=): two channels per layer

    def _setup(self, lib, poro=None):
        import torch
        self.mu, self.sd = float(lib.mean()), float(lib.std() + 1e-9)
        self.ld = int(self.kw.get("latent_dim", 128))
        self.epochs = int(self.kw.get("epochs", 300))
        nx, ny, nz = self.dims
        self.shape = (nz, ny, nx)
        X = (lib.reshape(-1, nz, ny, nx) - self.mu) / self.sd
        self.joint = poro is not None
        if self.joint:  # porosity as the second channel of every layer, standardised on its own
            from collections import OrderedDict
            poro = np.asarray(poro, float)
            self.mup, self.sdp = float(poro.mean()), float(poro.std() + 1e-9)
            self.plo, self.phi_ = (float(v) for v in self.kw.get("poro_bounds", (0.02, 0.35)))
            self._pc = OrderedDict()  # ln k row (hash) -> its decoded / given porosity
            X = np.stack([X, (poro.reshape(-1, nz, ny, nx) - self.mup) / self.sdp], 2)  # (N, nz, 2, ny, nx)
        return torch.tensor(X, dtype=torch.float32, device=self.dev)

    # -- the porosity that goes with an ln k field (joint): kept beside the field it came with
    @staticmethod
    def _key(row):
        import hashlib
        return hashlib.blake2b(np.ascontiguousarray(np.asarray(row, float).ravel()).tobytes(), digest_size=16).digest()

    def remember(self, M, P):
        for m, p in zip(np.atleast_2d(M), np.atleast_2d(P)):
            self._pc[self._key(m)] = np.asarray(p, np.float32).ravel()
            self._pc.move_to_end(self._key(m))
        while len(self._pc) > int(self.kw.get("poro_cache", 6000)):
            self._pc.popitem(last=False)

    def poro_for(self, m):
        """The porosity decoded (or given) with this ln k field, or None."""
        return self._pc.get(self._key(m)) if self.joint else None

    def decode(self, Z):
        X = np.nan_to_num(self._decode(np.atleast_2d(np.asarray(Z, float))), nan=0.5 * (self.lo + self.hi))
        X = np.clip(X, self.lo, self.hi)
        if self.joint:
            self.remember(X, np.clip(np.nan_to_num(self._last_poro, nan=0.5 * (self.plo + self.phi_)), self.plo, self.phi_))
        return X

    def _to_field(self, x):
        return (x.detach().cpu().numpy().reshape(len(x), -1) * self.sd + self.mu)

    def _to_net(self, M):
        nz, ny, nx = self.shape
        return self.torch.tensor((np.asarray(M, float).reshape(-1, nz, ny, nx) - self.mu) / self.sd,
                                 dtype=self.torch.float32, device=self.dev)

    @property
    def dim(self):
        return self.ld


def _nets(nz, ny, nx, ld, variational=False):
    """Encoder / decoder for (nz, ny, nx) fields with layers as channels."""
    import torch.nn as nn
    h, w = math.ceil(ny / 4), math.ceil(nx / 4)

    class Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Sequential(nn.Conv2d(nz, 32, 3, 1, 1), nn.GELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(),
                                   nn.Conv2d(64, 64, 3, 2, 1), nn.GELU(), nn.Flatten())
            self.f = nn.Linear(64 * h * w, ld * (2 if variational else 1))

        def forward(self, x):
            return self.f(self.c(x))

    class Dec(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(nn.Linear(ld, 64 * h * w), nn.GELU())
            self.c = nn.Sequential(nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.GELU(),
                                   nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.GELU(), nn.Conv2d(32, nz, 3, 1, 1))

        def forward(self, z):
            y = self.c(self.f(z).view(-1, 64, h, w))
            return y[:, :, :ny, :nx]

    return Enc(), Dec()


class Autoencoder(_Neural):
    """Convolutional (variational) autoencoder of ln k.  ``per_layer`` (default Yes): one 2-D network
    shared by all layers, each layer its own sample with its own ``layer_latent`` code (the code of
    a field is the layers' codes side by side).  The MPS prior simulates every layer independently,
    so this is exact for it and gives nz times the training images: a 3-D network on 500 stacks
    memorised them (reconstruction RMSE 0.8 on the library, 3.3 on unseen prior members, worse
    than the mean field's 2.7)."""
    name = "autoencoder"
    variational = False

    def _pl(self):
        return str(self.kw.get("per_layer", "Yes")).lower() in ("yes", "true", "1")

    def fit(self, lib, poro=None):
        X = self._setup(lib, poro)
        torch = self.torch
        nz, ny, nx = self.shape
        ch = 2 if self.joint else 1
        if self._pl():
            self.ll = int(self.kw.get("layer_latent", 32))
            X = X.reshape(-1, ch, ny, nx)
        elif self.joint:
            raise ValueError("the joint perm + porosity autoencoder is per layer (per_layer: Yes)")
        self._build()
        params = list(self.enc.parameters()) + list(self.dec.parameters())
        opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=float(self.kw.get("weight_decay", 1e-4)))
        beta = float(self.kw.get("vae_beta", 1e-3))
        flips = str(self.kw.get("augment_flips", "No")).lower() in ("yes", "true", "1")
        bs = 64 if not self._pl() else 256
        steps = self.epochs * max(1, math.ceil(len(X) / bs))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for ep in range(self.epochs):
            perm = torch.randperm(len(X), device=self.dev)
            for b in range(0, len(X), bs):
                x = X[perm[b:b + bs]]
                if flips:  # mirror images keep a channel prior's statistics (not a transpose)
                    if torch.rand(()) < 0.5:
                        x = x.flip(-1)
                    if torch.rand(()) < 0.5:
                        x = x.flip(-2)
                h = self.enc(x)
                if self.variational:
                    m, lv = h.chunk(2, 1)
                    z = m + torch.exp(0.5 * lv) * torch.randn_like(m)
                    kl = -0.5 * torch.mean(1 + lv - m ** 2 - lv.exp())
                else:
                    z, kl = h, 0.0
                loss = torch.mean((self.dec(z) - x) ** 2) + beta * kl
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        self.train_loss = float(loss.detach())
        return self

    def _build(self):
        """The encoder and decoder for the fitted shapes (fit, and restoring a saved fit)."""
        nz, ny, nx = self.shape
        if self._pl():
            nets = _nets(2 if self.joint else 1, ny, nx, self.ll, self.variational)
        else:
            nets = _nets(nz, ny, nx, self.ld, self.variational)
        self.enc, self.dec = (m.to(self.dev) for m in nets)

    @property
    def dim(self):
        return self.shape[0] * self.ll if self._pl() else self.ld

    def encode(self, M, poro=None):
        """Codes of ln k fields M (and, joint, their porosity: ``poro``, else the porosity kept
        with each field, else ``poro_fn`` -- the study's ln k fit)."""
        nz, ny, nx = self.shape
        with self.torch.no_grad():
            x = self._to_net(M)
            n = len(x)
            out = []
            if self.joint:
                M2 = np.atleast_2d(np.asarray(M, float))
                if poro is None:
                    fb = self.kw.get("poro_fn")
                    poro = [self.poro_for(m) if self.poro_for(m) is not None else fb(m) for m in M2]
                poro = np.asarray(poro, float).reshape(n, -1)
                self.remember(M2, poro)
                xp = self.torch.tensor((poro.reshape(n, nz, ny, nx) - self.mup) / self.sdp,
                                       dtype=self.torch.float32, device=self.dev)
                x = self.torch.stack([x, xp], 2)  # (n, nz, 2, ny, nx)
            ch = 2 if self.joint else 1
            xs = x.reshape(-1, ch, ny, nx) if self._pl() else x
            for b in range(0, len(xs), 2048):
                h = self.enc(xs[b:b + 2048])
                out.append(h.chunk(2, 1)[0] if self.variational else h)
            z = self.torch.cat(out)
        return z.reshape(n, -1).cpu().numpy().astype(float)

    def _decode(self, Z):
        nz, ny, nx = self.shape
        with self.torch.no_grad():
            z = self.torch.tensor(np.asarray(Z), dtype=self.torch.float32, device=self.dev)
            n = len(z)
            if self._pl():
                z = z.reshape(n * nz, self.ll)
            out = self.torch.cat([self.dec(z[b:b + 2048]) for b in range(0, len(z), 2048)])
            if self.joint:
                out = out.reshape(n, nz, 2, ny, nx)
                self._last_poro = (out[:, :, 1].reshape(n, -1).cpu().numpy() * self.sdp + self.mup)
                out = out[:, :, 0]
            return self._to_field(out.reshape(n, nz, ny, nx))


class Direct(_Neural):
    """No parameterisation, perm and porosity together (the user, 2026-12-05): the state is the
    ln k field and the porosity field side by side (2 x n cells), updated directly; decode clips
    each to its bounds and keeps the porosity with its ln k field (as the joint VCAE)."""
    name = "direct"
    neural = False

    def fit(self, lib, poro=None):
        from collections import OrderedDict
        nx, ny, nz = self.dims
        self.shape = (nz, ny, nx)
        self.joint = True
        self.plo, self.phi_ = (float(v) for v in self.kw.get("poro_bounds", (0.02, 0.35)))
        self._pc = OrderedDict()
        return self

    @property
    def dim(self):
        return 2 * self.n

    def encode(self, M, poro=None):
        M2 = np.atleast_2d(np.asarray(M, float))
        if poro is None:
            fb = self.kw.get("poro_fn")
            poro = [self.poro_for(m) if self.poro_for(m) is not None else fb(m) for m in M2]
        poro = np.asarray(poro, float).reshape(len(M2), -1)
        self.remember(M2, poro)
        return np.hstack([M2, poro])

    def decode(self, Z):
        Z = np.atleast_2d(np.asarray(Z, float))
        X = np.clip(np.nan_to_num(Z[:, :self.n], nan=0.5 * (self.lo + self.hi)), self.lo, self.hi)
        P = np.clip(np.nan_to_num(Z[:, self.n:], nan=0.5 * (self.plo + self.phi_)), self.plo, self.phi_)
        self.remember(X, P)
        return X


class VCAE(Autoencoder):
    name = "vcae"
    variational = True


class GAN(_Neural):
    """DCGAN (``wasserstein=False``) or WGAN-GP; encode by optimising z (Adam) so that
    G(z) reproduces the field, with a N(0, I) penalty on z."""
    name = "gan"
    wasserstein = False

    def fit(self, lib):
        import torch.nn as nn
        X = self._setup(lib)
        torch = self.torch
        enc, self.G = _nets(*self.shape, self.ld)
        D = nn.Sequential(enc, nn.GELU(), nn.Linear(self.ld, 1)).to(self.dev)
        self.G = self.G.to(self.dev)
        lr = 1e-4 if self.wasserstein else 2e-4
        oG = torch.optim.Adam(self.G.parameters(), lr=lr, betas=(0.5, 0.9))
        oD = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.9))
        bce = nn.BCEWithLogitsLoss()
        n_critic = 5 if self.wasserstein else 1
        for ep in range(self.epochs):
            perm = torch.randperm(len(X), device=self.dev)
            for b in range(0, len(X), 64):
                x = X[perm[b:b + 64]]
                for _ in range(n_critic):
                    z = torch.randn(len(x), self.ld, device=self.dev)
                    fake = self.G(z).detach()
                    if self.wasserstein:
                        a = torch.rand(len(x), 1, 1, 1, device=self.dev)
                        xi = (a * x + (1 - a) * fake).requires_grad_(True)
                        g = torch.autograd.grad(D(xi).sum(), xi, create_graph=True)[0]
                        gp = ((g.flatten(1).norm(dim=1) - 1) ** 2).mean()
                        lD = D(fake).mean() - D(x).mean() + 10 * gp
                    else:
                        lD = bce(D(x), torch.ones(len(x), 1, device=self.dev)) + bce(D(fake), torch.zeros(len(x), 1, device=self.dev))
                    oD.zero_grad()
                    lD.backward()
                    oD.step()
                z = torch.randn(len(x), self.ld, device=self.dev)
                out = D(self.G(z))
                lG = -out.mean() if self.wasserstein else bce(out, torch.ones(len(x), 1, device=self.dev))
                oG.zero_grad()
                lG.backward()
                oG.step()
        return self

    def encode(self, M, steps=None):
        torch = self.torch
        x = self._to_net(M)
        z = torch.zeros(len(x), self.ld, device=self.dev, requires_grad=True)
        opt = torch.optim.Adam([z], lr=0.05)
        for _ in range(int(steps or self.kw.get("gan_encode_steps", 300))):
            loss = torch.mean((self.G(z) - x) ** 2) + 1e-3 * torch.mean(z ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return z.detach().cpu().numpy().astype(float)

    def _decode(self, Z):
        with self.torch.no_grad():
            return self._to_field(self.G(self.torch.tensor(np.asarray(Z), dtype=self.torch.float32, device=self.dev)))


class WGAN(GAN):
    name = "wgan"
    wasserstein = True


class DDIM(_Neural):
    """A small denoiser eps(x_t, t) with layers as channels; DDIM (eta = 0) gives a
    deterministic map between noise x_T and fields x_0 both ways.  The latent is x_T
    (the field's own dimension)."""
    name = "ddim"

    def fit(self, lib):
        import torch.nn as nn
        X = self._setup(lib)
        torch = self.torch
        nz = self.shape[0]
        T = int(self.kw.get("ddim_T", 400))
        b = torch.linspace(1e-4, 0.02, T, device=self.dev)
        self.abar = torch.cumprod(1 - b, 0)
        self.T = T

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                c = 64
                self.inp = nn.Conv2d(nz + 1, c, 3, 1, 1)
                self.blocks = nn.ModuleList([nn.Sequential(nn.GroupNorm(8, c), nn.GELU(), nn.Conv2d(c, c, 3, 1, d, dilation=d))
                                             for d in (1, 2, 4, 8, 4, 2, 1)])
                self.out = nn.Conv2d(c, nz, 3, 1, 1)

            def forward(self, x, t):
                tt = (t.float() / T)[:, None, None, None].expand(-1, 1, x.shape[2], x.shape[3])
                h = self.inp(torch.cat([x, tt], 1))
                for blk in self.blocks:
                    h = h + blk(h)
                return self.out(h)

        self.net = Net().to(self.dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=2e-4)
        for ep in range(self.epochs):
            perm = torch.randperm(len(X), device=self.dev)
            for i in range(0, len(X), 32):
                x0 = X[perm[i:i + 32]]
                t = torch.randint(0, T, (len(x0),), device=self.dev)
                e = torch.randn_like(x0)
                a = self.abar[t][:, None, None, None]
                loss = torch.mean((self.net(a.sqrt() * x0 + (1 - a).sqrt() * e, t) - e) ** 2)
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    def _ts(self):
        k = int(self.kw.get("ddim_steps", 50))
        return np.linspace(0, self.T - 1, k).round().astype(int)

    def _step(self, x, t_from, t_to):
        torch = self.torch
        tt = torch.full((len(x),), int(t_from), device=self.dev)
        e = self.net(x, tt)
        a0, a1 = self.abar[t_from], self.abar[t_to]
        x0 = (x - (1 - a0).sqrt() * e) / a0.sqrt()
        return a1.sqrt() * x0 + (1 - a1).sqrt() * e

    def encode(self, M):
        ts = self._ts()
        with self.torch.no_grad():
            x = self._to_net(M)
            for a, b in zip(ts[:-1], ts[1:]):
                x = self._step(x, a, b)
        return x.cpu().numpy().reshape(len(x), -1).astype(float)

    def _decode(self, Z):
        ts = self._ts()[::-1]
        nz, ny, nx = self.shape
        with self.torch.no_grad():
            x = self.torch.tensor(np.asarray(Z).reshape(-1, nz, ny, nx), dtype=self.torch.float32, device=self.dev)
            for a, b in zip(ts[:-1], ts[1:]):
                x = self._step(x, a, b)
        return self._to_field(x)

    @property
    def dim(self):
        return self.n


_REG = {c.name: c for c in (Param, PCA, DCT, KSVD, KMeans, NormalScore, Logit, LevelSet,
                            Autoencoder, VCAE, GAN, WGAN, DDIM, Direct)}


def make(name: str, dims, lo, hi, **kw) -> Param:
    key = str(name).lower().replace("-", "_").replace(" ", "_")
    key = {"ae": "autoencoder", "vae": "vcae", "levelset": "level_set", "normalscore": "normal_score",
           "k_means": "kmeans", "k_svd": "ksvd", "diffusion": "ddim"}.get(key, key)
    if key not in _REG:
        raise ValueError(f"unknown parameterisation {name}: one of {', '.join(METHODS)}")
    return _REG[key](dims, lo, hi, **kw)
