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

import torch

from resopt.physics.blackoil_residual import Grid, PVTTable, RelPerm, blackoil_residual, residual_loss


def _pvt():
    p = torch.tensor([50.0, 150.0, 250.0, 350.0], dtype=torch.float64)
    return PVTTable(
        p=p,
        bo=1.0 / torch.tensor([1.10, 1.20, 1.30, 1.29], dtype=torch.float64),
        bg=1.0 / torch.tensor([0.025, 0.008, 0.005, 0.0045], dtype=torch.float64),
        rs=torch.tensor([20.0, 60.0, 100.0, 100.0], dtype=torch.float64),
        mu_o=torch.tensor([1.2, 0.9, 0.7, 0.72], dtype=torch.float64),
        mu_g=torch.tensor([0.013, 0.016, 0.020, 0.022], dtype=torch.float64),
    )


def _kr(model="stone2"):
    s = torch.linspace(0.0, 1.0, 11, dtype=torch.float64)
    return RelPerm(
        sw=s, krw=(s.clamp(0.2, 1) - 0.2) ** 2 / 0.64, krow=(1 - s).clamp(min=0) ** 2,
        sg=s, krg=s**2, krog=(1 - s).clamp(min=0) ** 2, swc=0.2, sorw=0.2, model=model,
    )


def _column(n=10, dz=5.0):
    return Grid(
        pore_volume=torch.full((n,), 1.0e4, dtype=torch.float64),
        depth=torch.arange(n, dtype=torch.float64) * dz + 2500.0,
        conn_i=torch.arange(n - 1), conn_j=torch.arange(1, n),
        trans=torch.full((n - 1,), 50.0, dtype=torch.float64),
    )


def test_flux_conserves_mass():
    torch.manual_seed(0)
    g = _column()
    p = 250 + 10 * torch.rand(10, dtype=torch.float64)
    sw = 0.2 + 0.5 * torch.rand(10, dtype=torch.float64)
    sg = 0.1 * torch.rand(10, dtype=torch.float64)
    r = blackoil_residual(p, sw, sg, p, sw, sg, 1.0, g, _pvt(), _kr())
    for k in "wog":  # no accumulation change and no wells: sum of divergences is 0
        assert abs(float(r[k].sum())) < 1e-9 * float(r[k].abs().sum() + 1)


def test_hydrostatic_column_has_zero_residual():
    g = _column()
    pvt, kr = _pvt(), _kr()
    sw = torch.full((10,), 1.0, dtype=torch.float64)  # pure water column
    sg = torch.zeros(10, dtype=torch.float64)
    p = torch.empty(10, dtype=torch.float64)
    p[0] = 250.0
    rho_w = lambda x: 1033.0 * pvt(x.reshape(1))["bw"][0]  # noqa: E731
    for k in range(1, 10):  # p_k = p_{k-1} + rho_face g dz, solved by fixed point
        p[k] = p[k - 1]
        for _ in range(50):
            p[k] = p[k - 1] + 0.5 * (rho_w(p[k - 1]) + rho_w(p[k])) * g.gravity * 5.0
    r = blackoil_residual(p, sw, sg, p, sw, sg, 1.0, g, pvt, kr)
    assert float(r["w"].abs().max()) < 1e-8
    assert residual_loss(r, g, 1.0) < 1e-20


def test_stone2_endpoints():
    kr = _kr("stone2")
    sw = torch.tensor([0.2], dtype=torch.float64)
    sg = torch.tensor([0.0], dtype=torch.float64)
    _, kro, _ = kr(sw, sg)
    # At Sg = 0 Stone II reduces to the water-oil curve k_row(Sw)
    assert torch.allclose(kro, kr._interp(sw, kr.sw, kr.krow))
