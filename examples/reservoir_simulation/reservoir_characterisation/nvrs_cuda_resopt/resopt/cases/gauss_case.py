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

"""SMALL3P_GAUSS: the SMALL3P field (grid, wells, fluids, schedule of resopt.cases.synthetic) with
Gaussian rock (the user, 2026-12-06: no channels), made the Norne way
(norne/src/data_extract/opm_extract_props_geostats.py, initial_ensemble_gaussian): gstools SRF with
a 3-D Gaussian covariance (variance 5, length scale 4 cells), seeds from MasterRNG(20170519), each
realisation min-max scaled into the permeability range and, from the same field, the porosity range.
The ranges are the SMALL3P_MPS facies values: perm 5 - 1200 mD (shale, sand), porosity 0.08 - 0.27.
Realisation 100 is the truth (the user, 2026-12-06) and the other n-1 the prior, so the truth is a
draw of the prior's own distribution.

    python -m resopt.cases.gauss_case [n_realisations] [truth]      (defaults 1501, 100)

Writes decks/SMALL3P_GAUSS.DATA, decks/SMALL3P_GAUSS/{SMALL3P_GAUSS_FIELD.DATA, ROCK.INC,
truth_perm.npy, prior_rock.npz (perm, poro of the prior members)}.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

PERM_RANGE = (5.0, 1200.0)  # mD
PORO_RANGE = (0.08, 0.27)
VAR, LEN_SCALE, SEED = 5, 4, 20170519  # Norne's initial_ensemble_gaussian
TRUTH = 100  # the realisation that is the truth (the user, 2026-12-06)


def gaussian_ensemble(nx, ny, nz, n, perm_range=PERM_RANGE, poro_range=PORO_RANGE, seed=SEED):
    """Norne's initial_ensemble_gaussian: (n, nx*ny*nz) perm and porosity, natural order (i fastest)."""
    from gstools import SRF, Gaussian
    from gstools.random import MasterRNG
    x, y, z = np.arange(nx), np.arange(ny), np.arange(nz)
    srf = SRF(Gaussian(dim=3, var=VAR, len_scale=LEN_SCALE))
    rng = MasterRNG(seed)
    perm = np.zeros((n, nx * ny * nz))
    poro = np.zeros((n, nx * ny * nz))
    for k in range(n):
        f = np.reshape(srf.structured([x, y, z], seed=rng()), -1, "F")  # (nx, ny, nz) -> i fastest
        u = (f - f.min()) / max(f.max() - f.min(), 1e-12)  # MinMaxScaler, per realisation
        perm[k] = perm_range[0] + u * (perm_range[1] - perm_range[0])
        poro[k] = poro_range[0] + u * (poro_range[1] - poro_range[0])
    return perm, poro


def _write(path: Path, text: str):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def main(argv=None):
    from resopt.cases import synthetic as syn
    argv = argv if argv is not None else sys.argv[1:]
    n = int(argv[0]) if argv else 1501
    t = int(argv[1]) if len(argv) > 1 else TRUTH
    perm, poro = gaussian_ensemble(syn.NX, syn.NY, syn.NZ, n)
    write_case(perm, poro, t)


def write_case(perm, poro, t=TRUTH):
    """Realisation t the truth, the others (in order) the prior."""
    from resopt.cases import synthetic as syn
    n = len(perm)
    decks = Path("decks")
    out = decks / "SMALL3P_GAUSS"
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "ROCK.INC", syn.rock_include(perm[t], poro[t]))
    np.save(out / "truth_perm.npy", perm[t].astype(np.float32))
    tmp = out / "prior_rock.tmp.npz"
    rest = np.delete(np.arange(n), t)
    np.savez_compressed(tmp, perm=perm[rest].astype(np.float32), poro=poro[rest].astype(np.float32))
    os.replace(tmp, out / "prior_rock.npz")
    _write(out / "SMALL3P_GAUSS_FIELD.DATA", syn.field_deck().replace("SMALL3P synthetic", "SMALL3P_GAUSS (Gaussian rock) synthetic"))
    run = syn.RUN_DECK.replace("FIELDDECK  SMALL3P/SMALL3P_FIELD.DATA", "FIELDDECK  SMALL3P_GAUSS/SMALL3P_GAUSS_FIELD.DATA")
    run = run.replace("CASENAME   SMALL3P", "CASENAME   SMALL3P_GAUSS")
    assert "SMALL3P_GAUSS/SMALL3P_GAUSS_FIELD.DATA" in run and "CASENAME   SMALL3P_GAUSS" in run
    _write(decks / "SMALL3P_GAUSS.DATA", run)
    print(f"SMALL3P_GAUSS: truth = realisation {t} (mean perm {perm[t].mean():.0f} mD, mean poro {poro[t].mean():.3f}); "
          f"prior = {n - 1} realisations (gstools Gaussian, variance {VAR}, length scale {LEN_SCALE} cells)")


if __name__ == "__main__":
    main()
