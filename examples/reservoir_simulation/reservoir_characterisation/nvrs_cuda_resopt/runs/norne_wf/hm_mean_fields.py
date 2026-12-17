# SPDX-FileCopyrightText: Copyright (c) 2024 - 2027 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Author: Clement Etienam
#
"""(user 2026-12-17) Mean permeability and porosity of three history matches against the prior mean and the
true Norne rock, on the 3-D corner-point grid (jet, elev 30, azim 45, one colour range per property):
prior mean, true, aREKI + 0.05 C_m mean, aREKI (no C_m) mean, SMC + C_m mean.
Each panel title carries R2 and 3-D SSIM against the truth (from reports/bayes.html's table).
Writes surrogate/docs_figs/dec2026/hm_mean_fields_{perm,poro}.png
    python runs/norne_wf/hm_mean_fields.py          # WSL, physicsnemo venv
"""
import gzip, pickle, sys
from pathlib import Path
import numpy as np, joblib

H = Path(__file__).resolve().parent
SUR = H.parents[1] / "surrogate"
RES = SUR / "RESULTS"
OUT = SUR / "docs_figs" / "dec2026"
sys.path.insert(0, str(H / "viz"))
import norne3d  # noqa: E402

nx, ny, nz = 46, 112, 22


def hm_dir(tag):
    """a run's folder: HM_RESULTS/<tag>, or the store while placement has HM_RESULTS swapped; aREKI = HM_RESULTS_INSIDE."""
    if tag == "INSIDE":
        return RES / "HM_RESULTS_INSIDE"
    for base in ("HM_RESULTS", "HM_RESULTS_store_during_placement"):
        if (RES / base / tag / "HM_MODELS.joblib").exists():
            return RES / base / tag
    raise FileNotFoundError(tag)


# name, folder tag, (PERM R2, PERM SSIM, PORO R2, PORO SSIM) of the mean model (bayes.html, 2026-12-17)
RUNS = [("aREKI + 0.05 C_m", "AREKI_CMS", (0.703, 0.778, 0.760, 0.903)),
        ("aREKI, no C_m", "INSIDE", (-0.215, 0.519, -1.357, 0.610)),
        ("SMC + C_m", "SMC_CM", (0.273, 0.575, -0.015, 0.706))]
M = {tag: joblib.load(hm_dir(tag) / "HM_MODELS.joblib") for _, tag, _ in RUNS}
with gzip.open(SUR / "data" / "static.pkl.gz", "rb") as f:
    act = np.asarray(pickle.load(f)["ensemble"])[:, 0] != 0
rd = lambda p: np.asarray([float(x) for x in Path(p).read_text().split() if x.replace(".", "", 1).replace("e", "", 1).replace("-", "").replace("+", "").isdigit()])  # noqa: E731
TRUE = {"PERM": rd(SUR / "simulator_data" / "permx.dat")[:nx * ny * nz],
        "PORO": rd(SUR / "simulator_data" / "porosity.dat")[:nx * ny * nz]}

for key, unit, k in (("PERM", "mD", 0), ("PORO", "fraction", 2)):
    fields = [("Prior mean", np.asarray(M["AREKI_CMS"]["PRIOR"][key], float).ravel()), ("True", TRUE[key])]
    for name, tag, s in RUNS:
        fields.append((f"{name}, mean\nR2 {s[k]:.2f}, SSIM {s[k + 1]:.2f}", np.asarray(M[tag]["MEAN"][key], float).ravel()))
    out = []
    for lab, v in fields:
        v = np.array(v, float)
        v[~act] = np.nan
        out.append((lab, "jet", v.reshape((nx, ny, nz), order="F")))
    p = OUT / f"hm_mean_fields_{key.lower()}.png"
    norne3d.rock_grid(str(p), f"{key} ({unit}): prior mean, true, and the mean models of three history matches",
                      out, ncols=3, shared=True, unit=unit)
    print("wrote", p)
