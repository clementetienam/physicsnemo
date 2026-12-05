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

"""Net present value of a field-development plan, with water-handling constraints.

    NPV = sum_k  [ r_o Q_o,k  +  r_g Q_g,k  -  c_wp Q_wp,k  -  c_wi Q_wi,k  -  OPEX_k ]
                 * dt_k / (1 + d)^(t_k / 365)
          - CAPEX(wells)  -  penalty(constraints)

Q are field surface rates over report interval k (length dt_k days, ending at
t_k). Water constraints are handled by an exact penalty: every barrel of
produced water above the treatment capacity W_max costs mu_w, and every
barrel of injection above the injection capacity costs mu_i.  With mu at least
the largest marginal revenue, the penalised optimum is feasible whenever a
feasible plan exists (exact-penalty theorem), and the optimiser never sees a
discontinuity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Economics:
    oil_price: float = 70.0  # $/stb (or $/sm3 if the deck is METRIC: set accordingly)
    gas_price: float = 3.0  # $/Mscf
    water_prod_cost: float = 6.0  # $/stb produced water treated
    water_inj_cost: float = 2.0  # $/stb injected
    opex_per_well_day: float = 2000.0
    capex_producer: float = 30e6
    capex_injector: float = 25e6
    discount_rate: float = 0.10  # per year
    water_treatment_capacity: float = 60_000.0  # stb/day, field produced water
    injection_capacity: float = 90_000.0  # stb/day, field injected water
    penalty_water: float = 200.0  # $/stb above capacity (exact penalty)
    penalty_inj: float = 200.0


@dataclass
class Profile:
    """Field rate profile returned by a forward run."""

    t: np.ndarray  # (K,) days, end of each report interval
    qo: np.ndarray  # (K,) field oil production rate
    qg: np.ndarray  # (K,) field gas production rate
    qwp: np.ndarray  # (K,) field water production rate
    qwi: np.ndarray  # (K,) field water injection rate
    n_prod: int = 0
    n_inj: int = 0
    extra: dict = field(default_factory=dict)


def npv(p: Profile, e: Economics) -> tuple[float, dict]:
    t = np.asarray(p.t, float)
    dt = np.diff(np.concatenate([[0.0], t]))
    disc = (1.0 + e.discount_rate) ** (-t / 365.0)
    opex = e.opex_per_well_day * (p.n_prod + p.n_inj)
    cash = (e.oil_price * p.qo + e.gas_price * p.qg - e.water_prod_cost * p.qwp
            - e.water_inj_cost * p.qwi - opex)
    over_w = np.clip(p.qwp - e.water_treatment_capacity, 0, None)
    over_i = np.clip(p.qwi - e.injection_capacity, 0, None)
    pen = e.penalty_water * over_w + e.penalty_inj * over_i
    capex = e.capex_producer * p.n_prod + e.capex_injector * p.n_inj
    value = float(np.sum((cash - pen) * dt * disc) - capex)
    return value, {
        "revenue": float(np.sum((e.oil_price * p.qo + e.gas_price * p.qg) * dt * disc)),
        "water_cost": float(np.sum((e.water_prod_cost * p.qwp + e.water_inj_cost * p.qwi) * dt * disc)),
        "penalty": float(np.sum(pen * dt * disc)),
        "capex": capex,
        "max_water_prod": float(p.qwp.max(initial=0)),
        "max_water_inj": float(p.qwi.max(initial=0)),
        "feasible": bool(over_w.max(initial=0) <= 0 and over_i.max(initial=0) <= 0),
    }
