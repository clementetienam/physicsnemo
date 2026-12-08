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

"""The permeability variable the history matching updates, m, and its map to permeability k (mD).

    log   m = ln k                  (the default; a log-normal prior is Gaussian in m)
    kmax  m = k / maxK              (Norne's perm / maxK; the user, 2026-12-06: the actual
                                     permeability -- a Gaussian prior in k stays Gaussian in m)

Set once per study (Study.__init__, history_matching.perm_space); every place that turns m into a
deck, a surrogate input or a gradient goes through to_k / to_m / dlnk_dm, so the ensemble methods,
the samplers and the gradient methods all work in the same space.
"""

from __future__ import annotations

import numpy as np

_MODE = ["log"]
_KMAX = [1.0]
EPS = 1e-6  # m floor in kmax space (k >= EPS * maxK)


def set_space(mode: str = "log", k_max: float | None = None):
    mode = str(mode or "log").lower()
    if mode not in ("log", "kmax"):
        raise ValueError(f"perm_space must be log or kmax, not {mode}")
    if mode == "kmax" and not k_max:
        raise ValueError("perm_space kmax needs maxK")
    _MODE[0], _KMAX[0] = mode, float(k_max or 1.0)


def mode() -> str:
    return _MODE[0]


def k_max() -> float:
    return _KMAX[0]


def name() -> str:
    return "ln k" if _MODE[0] == "log" else "k / maxK"


def to_k(m):
    """m -> permeability (mD); numpy or torch."""
    if _MODE[0] == "log":
        return m.exp() if hasattr(m, "exp") and not isinstance(m, np.ndarray) else np.exp(m)
    if hasattr(m, "clamp") and not isinstance(m, np.ndarray):
        return m.clamp(min=EPS) * _KMAX[0]
    return np.maximum(np.asarray(m, float), EPS) * _KMAX[0]


def to_m(k):
    """permeability (mD) -> m; numpy."""
    k = np.asarray(k, float)
    if _MODE[0] == "log":
        return np.log(np.maximum(k, 1e-3))
    return k / _KMAX[0]


def dlnk_dm(m):
    """d ln k / d m, for gradients given with respect to ln k (the NVRS adjoint's chain_to_lnk)."""
    if _MODE[0] == "log":
        return np.ones_like(np.asarray(m, float))
    return 1.0 / np.maximum(np.asarray(m, float), EPS)
