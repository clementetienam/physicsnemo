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

import numpy as np

from resopt.optim.forward import CRMProxy
from resopt.optim.npv import Economics, Profile, npv
from resopt.optim.wells import Space, ga, pso


def _field(seed=0):
    rng = np.random.default_rng(seed)
    nx, ny, nz = 20, 30, 5
    perm = np.exp(rng.normal(5, 1, (nx, ny, nz)))
    perm[12:, :, :] *= 0.05  # a poor-quality region the optimiser should avoid
    act = np.ones((nx, ny, nz), bool)
    act[:2, :5, :] = False
    return perm, act


def test_npv_penalises_water_above_capacity():
    e = Economics(water_treatment_capacity=1000.0)
    t = np.array([100.0, 200.0])
    ok = Profile(t, np.array([500.0, 500.0]), np.zeros(2), np.array([900.0, 900.0]), np.zeros(2), 1, 0)
    bad = Profile(t, np.array([500.0, 500.0]), np.zeros(2), np.array([1500.0, 1500.0]), np.zeros(2), 1, 0)
    v_ok, i_ok = npv(ok, e)
    v_bad, i_bad = npv(bad, e)
    assert i_ok["feasible"] and not i_bad["feasible"] and v_bad < v_ok


def test_decode_is_valid_deck_locations():
    perm, act = _field()
    s = Space(act, n_prod=3, n_inj=2)
    plan = s.decode(np.random.default_rng(1).random(s.dim))
    for w in plan.wells:
        assert act[w.i - 1, w.j - 1, w.k1 - 1] and act[w.i - 1, w.j - 1, w.k2 - 1]
        assert w.k1 <= w.k2
    assert "COMPDAT" in plan.schedule(150, 450)


def test_ga_and_pso_improve_on_random():
    perm, act = _field()
    s = Space(act, n_prod=2, n_inj=1)
    fwd = CRMProxy(perm, act, n_steps=20)
    e = Economics(capex_producer=5e6, capex_injector=5e6)
    r_ga = ga(s, fwd, e, pop=12, gens=8, seed=0, workers=1)
    r_ps = pso(s, fwd, e, swarm=12, iters=8, seed=0, workers=1)
    for r in (r_ga, r_ps):
        assert r.history[-1]["best"] >= r.history[0]["best"]
        assert r.best_npv == max(h["best"] for h in r.history) or r.best_npv >= r.history[-1]["best"]
    # producers should land in the good region (i < 12)
    assert all(w.i <= 12 for w in r_ga.best_plan.wells if w.kind == "PROD")


def test_enopt_robust_over_realisations():
    from resopt.optim.enopt import enopt
    from resopt.optim.npv import npv
    rng = np.random.default_rng(3)
    perm0, act = _field()
    reals = [perm0 * np.exp(0.3 * rng.standard_normal(perm0.shape)) for _ in range(4)]
    s = Space(act, n_prod=2, n_inj=1)
    e = Economics(capex_producer=5e6, capex_injector=5e6)
    fwds = [CRMProxy(k, act, n_steps=15) for k in reals]
    obj = lambda u, j: npv(fwds[j](s.decode(u)), e)[0]  # noqa: E731
    r = enopt(obj, np.full(s.dim, 0.5), n_real=4, N=12, iters=8, workers=1)
    assert r.history[-1]["J"] >= r.history[0]["J"]
