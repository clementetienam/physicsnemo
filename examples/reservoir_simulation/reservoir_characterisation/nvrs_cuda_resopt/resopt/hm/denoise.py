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
# In-loop denoising for direct assimilation (parameterisation: direct, the state is [ln k,
# porosity] cell by cell): after every ensemble update each member's fields are filtered layer by
# layer to remove the update's Gaussian sampling noise, and the next update repairs the data
# match.  All on the GPU, numpy in -> numpy out.
#   median   : k x k median per layer (history_matching.denoise_size, default 3)
#   oriented : anisotropic Gaussian, long along the local channel axis (structure tensor)
import numpy as np
import torch
import torch.nn.functional as F

METHODS = ("median", "oriented")


def _median(x, k):
    p = k // 2
    u = F.unfold(F.pad(x, (p, p, p, p), mode="replicate"), k)
    return u.median(1).values.reshape(x.shape)


def _gauss(x, s):
    r = int(3 * s)
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * s * s))
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.reshape(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.reshape(1, 1, -1, 1))


def _oriented(x, length=4.0, across=0.7, s_tensor=4.0):
    B, _, ny, nx = x.shape
    kx = torch.tensor([[[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]]], dtype=x.dtype, device=x.device) / 8
    xp = F.pad(x, (1, 1, 1, 1), mode="replicate")
    gx, gy = F.conv2d(xp, kx), F.conv2d(xp, kx.transpose(2, 3))
    th = 0.5 * torch.atan2(2 * _gauss(gx * gy, s_tensor), _gauss(gx * gx, s_tensor) - _gauss(gy * gy, s_tensor)) + np.pi / 2
    cx, cy = torch.cos(th)[:, 0], torch.sin(th)[:, 0]
    yy, xx = torch.meshgrid(torch.arange(ny, device=x.device, dtype=x.dtype),
                            torch.arange(nx, device=x.device, dtype=x.dtype), indexing="ij")
    out, ws = torch.zeros_like(x), 0.0
    for a in range(-int(np.ceil(2.5 * length)), int(np.ceil(2.5 * length)) + 1):
        for b in range(-int(np.ceil(2.5 * across)), int(np.ceil(2.5 * across)) + 1):
            w = float(np.exp(-a * a / (2 * length ** 2) - b * b / (2 * across ** 2)))
            g = torch.stack([2 * (xx + a * cx - b * cy) / (nx - 1) - 1, 2 * (yy + a * cy + b * cx) / (ny - 1) - 1], -1)
            out = out + w * F.grid_sample(x, g, mode="bilinear", padding_mode="border", align_corners=True)
            ws += w
    return out / ws


def denoise_fields(X, dims, method="median", size=3, n_fields=2, chunk=128, dev=None):
    """X (N, n_fields * nx * ny * nz) -> the same, each field of each member filtered per layer."""
    from resopt.hm.param import _device
    dev = dev or _device()
    nx, ny, nz = dims
    X = np.asarray(X, float)
    out = np.empty_like(X)
    for s in range(0, len(X), chunk):
        x = torch.as_tensor(X[s:s + chunk], dtype=torch.float32, device=dev)
        B = x.shape[0]
        x = x.reshape(B * n_fields * nz, 1, ny, nx)
        y = _median(x, int(size)) if method == "median" else _oriented(x)
        out[s:s + chunk] = y.reshape(B, -1).cpu().numpy()
    return out
