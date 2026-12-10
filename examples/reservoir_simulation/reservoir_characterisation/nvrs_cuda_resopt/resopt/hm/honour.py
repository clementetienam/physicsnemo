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

"""Honour the well data (C. Etienam's honour2.m): the permeability and porosity of every well
voxel, in all layers, are known from the well logs and are kept at those values in every
member -- in the initial ensemble and after every update.

    from resopt.hm.honour import Honour
    h = Honour(dims, wells_ij, truth_lnk, truth_poro)
    K, P = h(K, P)                       # (N, n) ln k and porosity, well voxels reset

Check that a run kept them (every MEMBER.INC of every iteration against the well logs):

    python -m resopt.hm.honour config/small3p.yaml hm_nvrs_ELS-ESMDA_level_set_norne
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from resopt import permspace as ps  # m <-> k: ln k or k / maxK


def well_cells(dims, wells_ij):
    """Natural-order indices of the well voxels: the column of each well (I, J, 1-based) in
    every layer."""
    nx, ny, nz = dims
    return np.array(sorted({k * nx * ny + (int(j) - 1) * nx + (int(i) - 1) for i, j in wells_ij for k in range(nz)}),
                    dtype=np.int64)


class Honour:
    """Resets the well voxels of ln k and porosity to the well-log values (numpy or torch)."""

    def __init__(self, dims, wells_ij, lnk_log, poro_log):
        self.idx = well_cells(dims, wells_ij)
        self.k = np.asarray(lnk_log, float).ravel()[self.idx]
        self.p = np.asarray(poro_log, float).ravel()[self.idx]

    def __call__(self, K, P):
        return self.apply(K, self.k), self.apply(P, self.p)

    def apply(self, F, v):
        try:
            import torch
            if torch.is_tensor(F):
                F = F.clone()
                F[:, torch.as_tensor(self.idx, device=F.device)] = torch.as_tensor(v, dtype=F.dtype, device=F.device)
                return F
        except ImportError:
            pass
        F = np.array(F, float, copy=True)
        F[:, self.idx] = v
        return F

    def error(self, K, P):
        """Largest deviation at the well voxels: (|ln k - log|, |poro - log|)."""
        K, P = np.atleast_2d(K), np.atleast_2d(P)
        return float(np.abs(K[:, self.idx] - self.k).max()), float(np.abs(P[:, self.idx] - self.p).max())


def check_run(cfg_path, tag):
    """Reads every MEMBER.INC of the run and reports the largest well-voxel deviation per
    iteration (0 = the well data were honoured)."""
    from resopt.hm.adjoint_report import _read_inc
    from resopt.study import Study, load_cfg
    st = Study(load_cfg(cfg_path))
    tk = ps.to_m(np.load(st.case.field.parent / "truth_perm.npy")).ravel()
    tp = np.asarray(_read_inc(st.case.field.parent / "ROCK.INC", "PORO"), float).ravel()
    h = Honour(st.dims, [(i, j) for _w, i, j, _k in st.syn.WELLS], tk, tp)
    ok = True
    for it in sorted((st.out / tag).glob("iter*")):
        dk = dp = 0.0
        n = 0
        for m in sorted(it.glob("M*")):
            inc = m / "MEMBER.INC"
            if not inc.exists():
                continue
            K = np.log(np.asarray(_read_inc(inc, "PERMX"), float).ravel())[None]
            P = np.asarray(_read_inc(inc, "PORO"), float).ravel()[None]
            e = h.error(K, P)
            dk, dp, n = max(dk, e[0]), max(dp, e[1]), n + 1
        good = dk < 1e-3 and dp < 1e-4
        ok &= good
        print(f"{tag}/{it.name}: {n} members, {len(h.idx)} well voxels; max |ln k - log| {dk:.2e}, "
              f"max |poro - log| {dp:.2e} -> {'honoured' if good else 'NOT honoured'}")
    return ok


if __name__ == "__main__":
    sys.exit(0 if check_run(sys.argv[1], sys.argv[2]) else 1)
