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
#
# Author: Clement Etienam
"""Redraw the history-matched rock maps from the saved HM results, without rerunning the HM.

HM_RESULTS/HM_MODELS.joblib -> HM_RESULTS/Reservoir_models_PERM.png and _PORO.png: true | champion |
best | mean | P10 | P50 | P90 | prior mean, 3-D on Norne's corner-point grid (jet, wells, one shared
colour range per figure).  PERM in mD, PORO as is.  Plotting only (CPU).
"""
from __future__ import annotations

import gzip
import pickle
import sys
from pathlib import Path

import joblib
import numpy as np
import scipy.io as sio

HERE = Path(__file__).resolve().parent
SUR = HERE.parents[1] / "surrogate"
sys.path.insert(0, str(HERE / "viz"))
sys.path.insert(0, str(SUR / "src"))
import norne3d  # noqa: E402
from inverse.inversion_operation_misc import read_until_line  # noqa: E402

NX, NY, NZ = 46, 112, 22


def main():
    hm_dir = SUR / "RESULTS" / "HM_RESULTS"
    hm = joblib.load(hm_dir / "HM_MODELS.joblib")
    maxK = float(np.ravel(sio.loadmat(SUR / "data" / "conversions.mat")["maxK"])[0])
    with gzip.open(SUR / "data" / "static.pkl.gz", "rb") as f:
        act = np.asarray(pickle.load(f)["ensemble"])[:, 0] != 0
    truth = {"PERM": SUR / "simulator_data" / "permx.dat", "PORO": SUR / "simulator_data" / "porosity.dat"}
    names = [("CHAMPION", "Champion"), ("BEST", "Best"), ("MEAN", "Mean"), ("P10", "P10"), ("P50", "P50"),
             ("P90", "P90"), ("PRIOR_MEAN", "Prior mean"), ("PRIOR", "Prior mean")]
    print("models in HM_MODELS.joblib:", [k for k in hm if k != "meta"])
    for key, unit in (("PERM", "mD"), ("PORO", "porosity")):
        fields = [("True", np.asarray(read_until_line(str(truth[key])), float).ravel())]
        seen = set()
        for k, lab in names:
            if k in hm and isinstance(hm[k], dict) and key in hm[k] and lab not in seen:
                fields.append((lab, np.asarray(hm[k][key], float).ravel()))
                seen.add(lab)
        ff = []
        for lab, v in fields:
            v = np.array(v, float)[: NX * NY * NZ]
            if key == "PERM" and lab != "True" and np.nanmax(v) <= 1.0 + 1e-6:
                v = v * maxK  # the HM variable k / maxK -> mD
            v[~act[: v.size]] = np.nan
            ff.append((lab, "jet", v.reshape((NX, NY, NZ), order="F")))
        p = hm_dir / f"Reservoir_models_{key}.png"
        norne3d.rock_grid(str(p), f"{key} ({unit}): true and history-matched models", ff, ncols=4, unit=unit)
        print(f"  figure: {p.name} ({len(ff)} panels: {', '.join(l for l, _, _ in ff)})")


if __name__ == "__main__":
    main()
