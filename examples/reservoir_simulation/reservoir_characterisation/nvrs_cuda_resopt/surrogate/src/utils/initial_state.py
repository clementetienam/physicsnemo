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
"""The initial pressure and water saturation the surrogate was trained on.

Training (forward/utils/sequential/seq_misc_operation_1.py) feeds the "pini" and "sini"
channels from data_train.pkl.gz: Pini = NVRS-CUDA's initial pressure / maxP (conversions.mat)
and Sini = NVRS-CUDA's initial water saturation, both per member and cell. Inference and the
history match must feed the same fields, not the PROPS placeholders (3000 psi on a deck in bar,
Sw = 0.2), which the trained model never saw.

build_reference() stores them once in ../data/initial_state_ref.pkl.gz, in the training layout
(N, 1, nz, nx, ny). training_initial_state() returns, for Ne members:
  * the stored fields of training member NORNE_INIT_MEMBER, when that is set (inference on a
    training member: exactly the training inputs);
  * otherwise the mean over the training members (new rock, e.g. the history match). Pini
    varies by at most 0.016 (scaled) between members, so its mean is effectively exact; Sini
    depends on the rock and its mean is an approximation.
"""

from __future__ import annotations

import gzip
import os
import pickle

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "..", "..", "data", "initial_state_ref.pkl.gz")
TRAIN = os.path.join(HERE, "..", "..", "data", "data_train.pkl.gz")
_CACHE = {}


def build_reference(train_path: str = TRAIN, out_path: str = REF) -> str:
    """Write Pini and Sini of every training member, in the training layout (N, 1, nz, nx, ny)."""
    with gzip.open(train_path, "rb") as f:
        d = pickle.load(f)
    ref = {}
    for key, name in (("Pini", "pini"), ("Sini", "sini")):
        a = np.asarray(d[key], np.float32)  # (N, 1, nx, ny, nz), as stored by extract_data.py
        a[~np.isfinite(a)] = 0.0
        ref[name] = np.ascontiguousarray(a.transpose(0, 1, 4, 2, 3))  # -> (N, 1, nz, nx, ny)
    with gzip.open(out_path, "wb") as f:
        pickle.dump(ref, f, protocol=4)
    return out_path


def _load():
    if "ref" not in _CACHE:
        # if not os.path.exists(REF):
        # rebuilt whenever the labelled data is newer (2026-12-14: a relabel left a stale reference behind,
        # so inference fed the pre-fix initial state while training read the new one)
        if not os.path.exists(REF) or (os.path.exists(TRAIN) and os.path.getmtime(TRAIN) > os.path.getmtime(REF)):
            build_reference()
        with gzip.open(REF, "rb") as f:
            _CACHE["ref"] = pickle.load(f)
    return _CACHE["ref"]


def training_initial_state(name: str, Ne: int, nz: int, nx: int, ny: int) -> np.ndarray:
    """(Ne, 1, nz, nx, ny) float32 field for "pini" or "sini", as the surrogate was trained."""
    a = _load()[name]
    assert a.shape[2:] == (nz, nx, ny), (a.shape, (nz, nx, ny))
    m = None if os.environ.get("NORNE_INIT_MEAN") == "1" else os.environ.get("NORNE_INIT_MEMBER")
    one = a[int(m)] if m not in (None, "") else a.mean(axis=0)
    return np.ascontiguousarray(np.broadcast_to(one[None], (Ne, 1, nz, nx, ny))).astype(np.float32)
