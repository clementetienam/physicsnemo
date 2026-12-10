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

"""SMALL3P_MPS: the SMALL3P field (grid, wells, fluids, schedule of resopt.cases.synthetic) with
rock from an MPSlib ensemble (resopt.cases.mps_ensemble).  Of the n realisations, realisation
0 is the truth and 1 .. n-1 the prior ensemble, so the truth is a draw of the prior's own
distribution.  Facies -> rock as resopt.hm.priors.mpslib_ensemble: shale ln k ~ N(ln 5, 0.5),
poro ~ N(0.08, 0.02); sand ln k ~ N(ln 1200, 0.35), poro ~ N(0.27, 0.02).

    python -m resopt.cases.mps_case decks/SMALL3P_MPS/mps_ensemble.npz

Writes decks/SMALL3P_MPS.DATA, decks/SMALL3P_MPS/{SMALL3P_MPS_FIELD.DATA, ROCK.INC,
truth_perm.npy, truth_facies.npy, prior_rock.npz (perm, poro, facies of the prior members)}.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

FACIES_PROPS = {0: (np.log(5), 0.5, 0.08, 0.02), 1: (np.log(1200), 0.35, 0.27, 0.02)}


def rock_of(facies, seed=0):
    """(n, n_cells) facies -> perm (mD), poro, drawn per facies (seeded)."""
    rng = np.random.default_rng(seed)
    F = np.asarray(facies)
    perm, poro = np.zeros(F.shape), np.zeros(F.shape)
    for code, (mk, sk, mp, sp) in FACIES_PROPS.items():
        m = F == code
        perm[m] = np.exp(mk + sk * rng.standard_normal(m.sum()))
        poro[m] = np.clip(mp + sp * rng.standard_normal(m.sum()), 0.02, 0.35)
    return perm, poro


def _write(path: Path, text: str):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def main(argv=None):
    from resopt.cases import synthetic as syn
    argv = argv or sys.argv[1:]
    src = Path(argv[0] if argv else "decks/SMALL3P_MPS/mps_ensemble.npz")
    z = np.load(src)
    F = z["facies"].astype(np.int16)
    perm, poro = rock_of(F, seed=int(z["seed"]) + 77)
    decks = src.parent.parent
    out = decks / "SMALL3P_MPS"
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "ROCK.INC", syn.rock_include(perm[0], poro[0]))
    np.save(out / "truth_perm.npy", perm[0].astype(np.float32))
    np.save(out / "truth_facies.npy", F[0])
    tmp = out / "prior_rock.tmp.npz"
    np.savez_compressed(tmp, perm=perm[1:].astype(np.float32), poro=poro[1:].astype(np.float32), facies=F[1:])
    os.replace(tmp, out / "prior_rock.npz")
    _write(out / "SMALL3P_MPS_FIELD.DATA", syn.field_deck().replace("SMALL3P synthetic", "SMALL3P_MPS (MPSlib rock) synthetic"))
    run = syn.RUN_DECK.replace("FIELDDECK  SMALL3P/SMALL3P_FIELD.DATA", "FIELDDECK  SMALL3P_MPS/SMALL3P_MPS_FIELD.DATA")
    run = run.replace("CASENAME   SMALL3P", "CASENAME   SMALL3P_MPS")
    assert "SMALL3P_MPS/SMALL3P_MPS_FIELD.DATA" in run and "CASENAME   SMALL3P_MPS" in run
    _write(decks / "SMALL3P_MPS.DATA", run)
    print(f"SMALL3P_MPS: truth = realisation 0 (sand {np.mean(F[0]):.3f}, mean perm {perm[0].mean():.0f} mD, "
          f"mean poro {poro[0].mean():.3f}); prior = {len(F) - 1} realisations (sand {np.mean(F[1:]):.3f})")


if __name__ == "__main__":
    main()
