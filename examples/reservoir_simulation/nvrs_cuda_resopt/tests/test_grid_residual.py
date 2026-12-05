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

"""Structured-grid TPFA residual: conservation, equilibrium, and wells."""

import torch

from resopt.physics.grid_residual import (
    DeckPVT, GridGeometry, blackoil_residual_grid, scaled_residuals, stone2_tables,
)


def _pvt():
    p = torch.tensor([100.0, 200.0, 300.0, 400.0])
    return DeckPVT(
        p_o=p, rs=torch.tensor([40.0, 90.0, 140.0, 190.0]), bo=1 / torch.tensor([1.15, 1.25, 1.35, 1.45]),
        mu_o=torch.tensor([1.2, 0.9, 0.7, 0.6]), p_g=p, bg=1 / torch.tensor([0.012, 0.006, 0.0045, 0.0038]),
        mu_g=torch.tensor([0.015, 0.019, 0.024, 0.029]), pw_ref=277.0, bw_ref=1 / 1.038, cw=4.67e-5, mu_w=0.318,
        rho_sc=(859.5, 1033.0, 0.854), p_ref_rock=277.0, c_rock=4.84e-5,
    )


def _kr(sw, sg):
    swow = torch.tensor([[0.1, 1.0, 0.0], [0.5, 0.3, 0.2], [0.9, 0.0, 0.8]])
    swog = torch.tensor([[0.0, 1.0, 0.0], [0.4, 0.2, 0.3], [0.9, 0.0, 0.9]])
    return stone2_tables(sw, sg, swow, swog)


def _state(shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    p = 250 + 20 * torch.rand(shape, generator=g)
    sw = 0.2 + 0.5 * torch.rand(shape, generator=g)
    sg = 0.1 * torch.rand(shape, generator=g)
    return p, sw, sg


def test_fluxes_conserve_mass():
    shape = (1, 1, 4, 5, 6)
    p1, sw1, sg1 = _state(shape)
    perm = 100 + 400 * torch.rand(shape)
    ones = torch.ones(shape)
    res, pv, m, _ = blackoil_residual_grid(p1, sw1, sg1, p1, sw1, sg1, 1.0, perm, 0.25 * ones, ones, ones,
                                           _pvt(), _kr, GridGeometry(dx=50.0, dy=50.0, dz=5.0))
    for k in ("w", "o", "g"):  # no accumulation and no wells: the net flux sums to zero
        assert abs(float(res[k].sum())) < 1e-3 * float(res[k].abs().sum() + 1)


def test_hydrostatic_equilibrium_is_a_zero_residual():
    nz, shape = 6, (1, 1, 6, 3, 3)
    pvt, geom = _pvt(), GridGeometry(dx=50.0, dy=50.0, dz=4.0)
    sw = torch.full(shape, 0.1)  # connate water (krw = 0): with no Pc only one phase can be static
    sg = torch.zeros(shape)
    p = torch.empty(shape)
    p[:, :, 0] = 250.0
    for k in range(1, nz):  # integrate dp/dz = rho_o g with the face-average density used by the residual
        prev = p[:, :, k - 1]
        guess = prev.clone()
        for _ in range(30):
            ro = lambda q: pvt(q)["bo"] * (pvt.rho_sc[0] + pvt(q)["rs"] * pvt.rho_sc[2])
            guess = prev + 0.5 * (ro(prev) + ro(guess)) * 0.0980665e-3 * 4.0
        p[:, :, k] = guess
    ones = torch.ones(shape)
    res, pv, m, pr = blackoil_residual_grid(p, sw, sg, p, sw, sg, 10.0, 200 * ones, 0.2 * ones, ones, ones,
                                            pvt, _kr, geom)
    s = scaled_residuals(res, pv, m, pr, 10.0, pvt)
    assert float(s["pressured"].abs().max()) < 1e-3


def test_injection_balances_accumulation():
    shape = (1, 1, 1, 1, 1)
    pvt, geom = _pvt(), GridGeometry(dx=10.0, dy=10.0, dz=1.0)
    p, sg = torch.full(shape, 250.0), torch.zeros(shape)
    sw0, dt = torch.full(shape, 0.3), 2.0
    pv = 100.0 * 0.2
    q = 1.5  # sm3/day of water
    sw1 = sw0 + q * dt / (pv * pvt(p)["bw"] * pvt.rock_mult(p))
    ones = torch.ones(shape)
    res, *_ = blackoil_residual_grid(p, sw1, sg, p, sw0, sg, dt, 100 * ones, 0.2 * ones, ones, ones,
                                     pvt, _kr, geom, qw_inj=torch.full(shape, q))
    assert abs(float(res["w"])) < 1e-4
