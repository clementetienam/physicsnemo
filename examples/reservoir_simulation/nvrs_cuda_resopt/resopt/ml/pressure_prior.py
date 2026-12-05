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

"""Pressure priors for the Newton initial iterate (NVRS keyword PRESSUREPRIOR).

Three predictors of p^{n+1} given the state at t^n, in increasing cost:

  ``Extrapolate``  p^{n+1} = p^n + (dt_{n+1}/dt_n)(p^n - p^{n-1})       (no learning)
  ``PODRidge``     project Delta p on the leading POD modes of training snapshots,
                   regress the coefficients on [POD(p^n), schedule features] (ridge)
  ``FNO3dPrior``   3-D Fourier neural operator on the (nz, nx, ny) grid:
                   inputs  log K, phi, actnum, p^n, Sw^n, Sg^n, well-source map, dt
                   output  Delta p = p^{n+1} - p^n (scaled by a fixed reference)

The exported file is what ``pressure_prior.cu`` reads:
    int32 ncell, int32 nt, float64 t[nt], float64 p[nt][ncell]   (active cells)

Why the prior helps the AMG solve.  Newton's first linear system is
J(u0) du = -R(u0).  With u0 = (p^n, S^n) the pressure part of R is dominated by the
smooth, long-wavelength response to the well controls, which is exactly the part
a coarse-grid-dominated AMG correction resolves last.  A prior that captures it
leaves a residual that is small and high-frequency, which the smoother damps in
one or two V-cycles, so the FP32 hierarchy reaches the forcing tolerance in fewer
Krylov iterations.  The converged answer is unchanged because R itself is.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


# ------------------------------------------------------------- ECLIPSE binary
def read_ecl(path: Path) -> list[tuple[str, np.ndarray]]:
    """Read an unformatted ECLIPSE file (UNRST, INIT, EGRID): list of (keyword, array)."""
    data = Path(path).read_bytes()
    out, i = [], 0
    dtypes = {"INTE": ">i4", "REAL": ">f4", "DOUB": ">f8", "LOGI": ">i4", "CHAR": "S8"}
    while i + 24 <= len(data):
        # header record: [16] kw(8) count(i4) type(4) [16]
        kw = data[i + 4:i + 12].decode(errors="replace").strip()
        (cnt,) = struct.unpack(">i", data[i + 12:i + 16])
        typ = data[i + 16:i + 20].decode(errors="replace")
        i += 24
        if typ == "MESS" or cnt == 0:
            out.append((kw, np.array([])))
            continue
        if typ.startswith("C0"):
            dtype, item = f"S{int(typ[1:])}", int(typ[1:])
        else:
            dtype = dtypes.get(typ, ">i4")
            item = np.dtype(dtype).itemsize
        chunks, got = [], 0
        while got < cnt:  # data is split into Fortran records of <= 1000 items
            (blk,) = struct.unpack(">i", data[i:i + 4])
            chunks.append(data[i + 4:i + 4 + blk])
            i += 4 + blk + 4
            got += blk // item
        arr = np.frombuffer(b"".join(chunks), dtype=dtype)[:cnt]
        if typ in ("REAL", "DOUB"):
            arr = arr.astype(np.float64)
        elif typ in ("INTE", "LOGI"):
            arr = arr.astype(np.int64)
        out.append((kw, arr))
    return out


def restart_series(unrst: Path) -> dict[str, np.ndarray]:
    """Pressure/SWAT/SGAS per report step and the step times (days) from an UNRST."""
    recs = read_ecl(unrst)
    t, P, SW, SG, X3, XM = [], [], [], [], [], []
    for kw, a in recs:
        if kw == "DOUBHEAD":
            t.append(float(a[0]))
        elif kw == "PRESSURE":
            P.append(a)
        elif kw == "SWAT":
            SW.append(a)
        elif kw == "SGAS":
            SG.append(a)
        elif kw == "XPRIM3":  # NVRS: raw third primary (Sg, Rs or Rv by cell)
            X3.append(a)
        elif kw == "XMEAN":   # NVRS: its meaning, 0 Sg / 1 Rs / 2 Rv
            XM.append(a)
    P = np.array(P)
    out = {"t": np.array(t[:len(P)]), "p": P,
           "sw": np.array(SW) if SW else np.zeros_like(P),
           "sg": np.array(SG) if SG else np.zeros_like(P)}
    if len(X3) == len(P) and len(XM) == len(P):
        X3, XM = np.array(X3), np.array(XM)
        out["rs"] = np.where((XM > 0.5) & (XM < 1.5), X3, np.nan)  # Rs where it is primary
    return out


def write_prior_state(path: Path, t: np.ndarray, p, sw, sg, rs=None) -> None:
    """Multi-variable PRESSUREPRIOR file: int32 -2, ncell, nt, nvar, float64 t[nt],
    float64 x[nt][nvar][ncell], variables p, Sw, Sg (, Rs with NaN where not primary)."""
    t = np.asarray(t, "<f8")
    vars_ = [p, sw, sg] + ([rs] if rs is not None else [])
    X = np.stack([np.asarray(v, "<f8") for v in vars_], axis=1)  # (nt, nvar, ncell)
    assert X.shape[0] == t.size and np.all(np.diff(t) > 0)
    with open(path, "wb") as f:
        f.write(struct.pack("<iiii", -2, X.shape[2], t.size, X.shape[1]))
        f.write(t.tobytes())
        f.write(np.ascontiguousarray(X).tobytes())


def write_prior(path: Path, t: np.ndarray, p: np.ndarray) -> None:
    """Write the PRESSUREPRIOR file (little-endian, as pressure_prior.cu reads it)."""
    t = np.asarray(t, "<f8")
    p = np.asarray(p, "<f8")
    assert p.shape[0] == t.size and np.all(np.diff(t) > 0)
    with open(path, "wb") as f:
        f.write(struct.pack("<ii", p.shape[1], t.size))
        f.write(t.tobytes())
        f.write(p.tobytes())


def read_prior(path: Path):
    b = Path(path).read_bytes()
    nc, nt = struct.unpack("<ii", b[:8])
    t = np.frombuffer(b, "<f8", nt, 8)
    p = np.frombuffer(b, "<f8", nt * nc, 8 + 8 * nt).reshape(nt, nc)
    return t, p


# ----------------------------------------------------------------- predictors
class Extrapolate:
    def predict_next(self, p_prev, p_now, dt_prev, dt_next):
        return p_now + (dt_next / max(dt_prev, 1e-12)) * (p_now - p_prev)


class PODRidge:
    """Delta p ~ U a,  a = W [U^T p^n ; z ; 1]  with U the r leading POD modes."""

    def __init__(self, rank=24, alpha=1e-3):
        self.r, self.alpha = rank, alpha

    def fit(self, series: list[dict], feats: list[np.ndarray] | None = None):
        dP, Xs = [], []
        for s_i, s in enumerate(series):
            P = s["p"]
            for k in range(len(P) - 1):
                dP.append(P[k + 1] - P[k])
                Xs.append((P[k], None if feats is None else feats[s_i][k + 1]))
        D = np.array(dP)
        self.mean_p = np.mean([x[0] for x in Xs], axis=0)
        U, S, _ = np.linalg.svd((D - D.mean(0)).T, full_matrices=False)
        self.U = U[:, : self.r]
        self.dmean = D.mean(0)
        Up, _, _ = np.linalg.svd(np.array([x[0] - self.mean_p for x in Xs]).T, full_matrices=False)
        self.Up = Up[:, : self.r]
        A = self._design(Xs)
        Y = (D - self.dmean) @ self.U
        self.W = np.linalg.solve(A.T @ A + self.alpha * np.eye(A.shape[1]), A.T @ Y)
        self.energy = float((S[: self.r] ** 2).sum() / (S ** 2).sum())
        return self

    def _design(self, Xs):
        rows = []
        for p, z in Xs:
            a = (p - self.mean_p) @ self.Up
            rows.append(np.concatenate([a, [] if z is None else z, [1.0]]))
        return np.array(rows)

    def predict_next(self, p_now, z=None):
        a = self._design([(p_now, z)]) @ self.W
        return p_now + self.dmean + (a @ self.U.T)[0]


def make_fno3d(in_ch=8, width=24, modes=(8, 12, 12), layers=4):
    import torch
    import torch.nn as nn

    class Spectral3d(nn.Module):
        def __init__(self, c, m):
            super().__init__()
            self.m = m
            s = 1 / (c * c)
            self.w = nn.ParameterList(
                nn.Parameter(s * torch.randn(c, c, *m, dtype=torch.cfloat)) for _ in range(4))

        def forward(self, x):
            B, C, Z, X, Y = x.shape
            F = torch.fft.rfftn(x, dim=(-3, -2, -1))
            mz, mx, my = (min(self.m[0], Z // 2), min(self.m[1], X // 2), min(self.m[2], Y // 2 + 1))
            out = torch.zeros_like(F)
            e = "bixyz,ioxyz->boxyz"
            w = [p[..., :mz, :mx, :my] for p in self.w]
            out[:, :, :mz, :mx, :my] = torch.einsum(e, F[:, :, :mz, :mx, :my], w[0])
            out[:, :, -mz:, :mx, :my] = torch.einsum(e, F[:, :, -mz:, :mx, :my], w[1])
            out[:, :, :mz, -mx:, :my] = torch.einsum(e, F[:, :, :mz, -mx:, :my], w[2])
            out[:, :, -mz:, -mx:, :my] = torch.einsum(e, F[:, :, -mz:, -mx:, :my], w[3])
            return torch.fft.irfftn(out, s=(Z, X, Y), dim=(-3, -2, -1))

    class FNO3dPrior(nn.Module):
        def __init__(self):
            super().__init__()
            self.lift = nn.Conv3d(in_ch, width, 1)
            self.spec = nn.ModuleList(Spectral3d(width, modes) for _ in range(layers))
            self.loc = nn.ModuleList(nn.Conv3d(width, width, 1) for _ in range(layers))
            self.proj = nn.Sequential(nn.Conv3d(width, 64, 1), nn.GELU(), nn.Conv3d(64, 1, 1))

        def forward(self, x):
            h = self.lift(x)
            for s, l in zip(self.spec, self.loc):
                h = nn.functional.gelu(s(h) + l(h))
            return self.proj(h)[:, 0]

    return FNO3dPrior()


class FNO3dPrior:
    """Grid-based prior. ``to_grid`` maps active-cell vectors to (nz, nx, ny)."""

    def __init__(self, active_index: np.ndarray, dims: tuple[int, int, int], dp_ref=50.0,
                 epochs=300, lr=2e-3, device=None, **net_kw):
        import torch
        self.idx = np.asarray(active_index)  # flat (i + nx*(j + ny*k)) of each active cell
        self.nx, self.ny, self.nz = dims
        self.dp_ref = dp_ref
        self.epochs, self.lr = epochs, lr
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net_kw = net_kw

    def to_grid(self, v, fill=0.0):
        g = np.full(self.nx * self.ny * self.nz, fill, np.float32)
        g[self.idx] = v
        return g.reshape(self.nz, self.ny, self.nx).transpose(0, 2, 1)  # (nz, nx, ny)

    def to_cells(self, g):
        return g.transpose(0, 2, 1).reshape(-1)[self.idx]

    def _inputs(self, static, p, sw, sg, q, dt):
        logk, phi = static
        act = self.to_grid(np.ones(len(self.idx)))
        ch = [self.to_grid(np.log10(np.maximum(logk, 1e-3))), self.to_grid(phi), act,
              self.to_grid((p - self.p_mu) / self.p_sd), self.to_grid(sw), self.to_grid(sg),
              self.to_grid(np.sign(q) * np.log1p(np.abs(q))), np.full_like(act, np.log(dt))]
        return np.stack(ch)

    def fit(self, samples):
        """samples: list of dict(static=(K, phi), p, sw, sg, q, dt, p_next)."""
        import torch
        allp = np.concatenate([s["p"] for s in samples])
        self.p_mu, self.p_sd = float(allp.mean()), float(allp.std() + 1e-6)
        X = np.stack([self._inputs(s["static"], s["p"], s["sw"], s["sg"], s["q"], s["dt"]) for s in samples])
        Y = np.stack([self.to_grid((s["p_next"] - s["p"]) / self.dp_ref) for s in samples])
        M = torch.tensor(self.to_grid(np.ones(len(self.idx))), device=self.device)
        Xt = torch.tensor(X, device=self.device)
        Yt = torch.tensor(Y, device=self.device)
        self.net = make_fno3d(in_ch=X.shape[1], **self.net_kw).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, total_steps=self.epochs * len(X))
        self.history = []
        for ep in range(self.epochs):
            perm = torch.randperm(len(X))
            tot = 0.0
            for b in perm:
                opt.zero_grad()
                yh = self.net(Xt[b:b + 1])[0]
                loss = (((yh - Yt[b]) * M) ** 2).sum() / M.sum()
                loss.backward()
                opt.step()
                sch.step()
                tot += float(loss)
            self.history.append(tot / len(X))
        return self

    def predict_next(self, static, p, sw, sg, q, dt):
        import torch
        x = torch.tensor(self._inputs(static, p, sw, sg, q, dt)[None], device=self.device)
        with torch.no_grad():
            d = self.net(x)[0].cpu().numpy()
        return p + self.dp_ref * self.to_cells(d)


def prior_quality(p_prior: np.ndarray, p_true: np.ndarray, p_prev: np.ndarray) -> dict:
    """How much of the Newton pressure correction the prior removes.

    gain = 1 - ||p_true - p_prior|| / ||p_true - p_prev||:  1 = perfect, 0 = no better
    than starting from p^n, < 0 = worse (PRIORBLEND / PRIORMAXDP then protect Newton)."""
    e0 = np.linalg.norm(p_true - p_prev)
    e1 = np.linalg.norm(p_true - p_prior)
    return {"gain": float(1 - e1 / max(e0, 1e-30)), "err_prior": float(e1), "err_start": float(e0)}
