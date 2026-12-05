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
import pytest

from resopt.hm.ensemble import gaspari_cohn, history_match
from resopt.hm.priors import channel_training_image, direct_sampling_2d, two_point_ensemble


def _linear_problem(seed=0, n_m=30, n_d=12):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n_d, n_m))
    m_true = rng.standard_normal(n_m)
    sd = 0.05
    d_obs = A @ m_true + sd * rng.standard_normal(n_d)
    return A, m_true, d_obs, np.full(n_d, sd**2)


@pytest.mark.parametrize("method", ["aREKI", "ESMDA"])
def test_hm_reduces_misfit_on_linear_problem(method):
    A, m_true, d_obs, Cd = _linear_problem()
    prior = np.random.default_rng(1).standard_normal((200, A.shape[1]))
    res = history_match(prior, lambda M: M @ A.T, d_obs, Cd, method=method)
    assert res.misfit_mean[-1] < 0.05 * res.misfit_mean[0]
    if method == "aREKI":
        assert abs(sum(1 / a for a in res.alphas) - 1) < 1e-9


def test_gaspari_cohn_support():
    r = np.array([0, 0.5, 1, 1.5, 2, 3])
    g = gaspari_cohn(r)
    assert g[0] == 1 and g[-1] == 0 and g[-2] == 0 and np.all(np.diff(g) <= 1e-12)


def test_two_point_ensemble_stats():
    dims = (20, 30, 3)
    act = np.ones(np.prod(dims))
    perm, poro, f = two_point_ensemble(dims, act, np.full(act.size, 0.2), np.full(act.size, np.log(100)), 8)
    assert perm.shape == (8, act.size) and f.shape == (8, 53)
    c = np.corrcoef(np.log(perm[0]), poro[0])[0, 1]
    assert c > 0.4  # rho = 0.7 coupling, minus clipping


def test_direct_sampling_reproduces_facies_proportion():
    ti = channel_training_image(60, 60, n_channels=5, seed=1)
    rng = np.random.default_rng(0)
    sims = [direct_sampling_2d(ti, (30, 30), rng=rng, max_frac=0.2) for _ in range(6)]
    assert not any(np.isnan(s).any() for s in sims)
    assert abs(np.mean(sims) - ti.mean()) < 0.12  # proportion over realisations
