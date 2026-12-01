"""Grid-agnostic autoregressive flow map for any NVRS-CUDA case.

    u_{k+1} = u_k + G_theta( static, u_k, q_k, phi(dt_k) )

u = (p_hat, Sw, Sg); So = 1 - Sw - Sg is never predicted, so the saturation
closure holds by construction (fixes A3).  The network predicts the increment
(fixes A5), has no absolute-time input and sees dt only through
phi(dt) = [log(dt/1 day), Fourier features] (fixes A1).  One trunk, one forward
pass per step, three output channels (fixes A6's four passes per step).

Any (nz, nx, ny) works: the spectral layers keep min(mode, size/2) modes per
axis, and inactive cells are masked in the loss.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

N_DT = 9  # log-dt + 4 sin/cos pairs


def dt_features(dt: torch.Tensor, dt_ref: float = 1.0) -> torch.Tensor:
    """(B,) days -> (B, 9): [log(dt/dt_ref), sin/cos of 4 octaves]."""
    tau = torch.log(dt / dt_ref)
    f = [tau]
    for k in range(4):
        a = tau * (2.0**k) / 4
        f += [torch.sin(a), torch.cos(a)]
    return torch.stack(f, -1)


def legacy_features(t: torch.Tensor, dt: torch.Tensor, maxT: float) -> torch.Tensor:
    """The Norne encoding, for comparison: [t/maxT, dt/maxT, 0 ...] (B, 9)."""
    z = torch.zeros(t.shape[0], N_DT - 2, device=t.device)
    return torch.cat([(t / maxT)[:, None], (dt / maxT)[:, None], z], 1)


class Spectral3d(nn.Module):
    def __init__(self, c, modes):
        super().__init__()
        self.modes = modes
        s = 1.0 / (c * c)
        self.w = nn.ParameterList(nn.Parameter(s * torch.randn(c, c, *modes, dtype=torch.cfloat)) for _ in range(4))

    def forward(self, x):
        B, C, Z, X, Y = x.shape
        F = torch.fft.rfftn(x, dim=(-3, -2, -1))
        mz, mx, my = min(self.modes[0], max(1, Z // 2)), min(self.modes[1], max(1, X // 2)), min(self.modes[2], Y // 2 + 1)
        out = torch.zeros_like(F)
        e = "bixyz,ioxyz->boxyz"
        w = [p[..., :mz, :mx, :my] for p in self.w]
        out[:, :, :mz, :mx, :my] = torch.einsum(e, F[:, :, :mz, :mx, :my], w[0])
        out[:, :, -mz:, :mx, :my] = torch.einsum(e, F[:, :, -mz:, :mx, :my], w[1])
        out[:, :, :mz, -mx:, :my] = torch.einsum(e, F[:, :, :mz, -mx:, :my], w[2])
        out[:, :, -mz:, -mx:, :my] = torch.einsum(e, F[:, :, -mz:, -mx:, :my], w[3])
        return torch.fft.irfftn(out, s=(Z, X, Y), dim=(-3, -2, -1))


class FlowMap(nn.Module):
    """Inputs per cell: static (n_static) + state (3) + controls (n_ctrl) + dt features (9)."""

    def __init__(self, n_static: int, n_ctrl: int, width=32, modes=(6, 12, 12), layers=4):
        super().__init__()
        cin = n_static + 3 + n_ctrl + N_DT
        self.lift = nn.Conv3d(cin, width, 1)
        self.spec = nn.ModuleList(Spectral3d(width, modes) for _ in range(layers))
        self.loc = nn.ModuleList(nn.Conv3d(width, width, 1) for _ in range(layers))
        self.norm = nn.ModuleList(nn.GroupNorm(4, width) for _ in range(layers))
        self.proj = nn.Sequential(nn.Conv3d(width, 64, 1), nn.GELU(), nn.Conv3d(64, 3, 1))

    def forward(self, static, u, q, feat):
        """static (B,S,Z,X,Y), u (B,3,Z,X,Y), q (B,Q,Z,X,Y), feat (B,9) -> (B,3,Z,X,Y)."""
        B, _, Z, X, Y = u.shape
        f = feat[:, :, None, None, None].expand(B, N_DT, Z, X, Y)
        h = self.lift(torch.cat([static, u, q, f], 1))
        for s, l, n in zip(self.spec, self.loc, self.norm):
            h = h + nn.functional.gelu(n(s(h) + l(h)))
        return self.proj(h)

    def step(self, static, u, q, dt, mask, feat=None, residual=True):
        """One step with the saturation box enforced: Sw, Sg in [0,1], Sw + Sg <= 1.

        Default: increment map with dt features.  ``feat``/``residual=False`` reproduce
        the legacy Norne formulation (absolute state from [t/maxT, dt/maxT])."""
        f = dt_features(dt) if feat is None else feat
        out = self.forward(static, u, q, f)
        v = (u + out * mask) if residual else out * mask
        p, sw, sg = v[:, :1], v[:, 1:2].clamp(0, 1), v[:, 2:3].clamp(0, 1)
        excess = (sw + sg - 1).clamp(min=0)
        sw = sw - 0.5 * excess
        sg = sg - 0.5 * excess
        return torch.cat([p, sw, sg], 1)


class WellHead(nn.Module):
    """Per-well rates from the predicted state at the well's completions.

    features = [mean p_hat, mean Sw, mean Sg, mean log k, control rate, is_injector] over
    completion cells -> (oil, water, gas) surface rates (scaled).  Shared across wells,
    so it applies to any number of wells and any deck."""

    def __init__(self, n_feat=6, width=128):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(n_feat, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                               nn.Linear(width, 3))

    def forward(self, feats):
        return self.f(feats)


def substeps(dt: float, dt_max: float) -> list[float]:
    m = max(1, math.ceil(dt / dt_max - 1e-9))
    return [dt / m] * m
