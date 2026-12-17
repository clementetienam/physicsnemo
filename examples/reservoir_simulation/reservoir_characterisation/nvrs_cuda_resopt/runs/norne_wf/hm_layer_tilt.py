# SPDX-FileCopyrightText: Copyright (c) 2024 - 2027 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Author: Clement Etienam
#
"""(user 2026-12-17) Permeability layer by layer: rows prior mean, true, aREKI + 0.05 C_m mean, aREKI (no C_m)
mean, SMC + C_m mean; columns every fifth layer (1, 6, 11, 16, 21). Each layer is a flat 2-D map tilted back
45 degrees, jet, one linear mD colour range for every panel, inactive cells blank.
Writes surrogate/docs_figs/dec2026/hm_layers_tilt_{perm,poro}.png
    python runs/norne_wf/hm_layer_tilt.py
"""
import gzip, pickle, sys
from pathlib import Path
import numpy as np, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors

H = Path(__file__).resolve().parent
SUR = H.parents[1] / "surrogate"
RES = SUR / "RESULTS"
OUT = SUR / "docs_figs" / "dec2026"
nx, ny, nz = 46, 112, 22
# LAYERS = [1, 6, 11, 16, 21]  # (2026-12-17) every fifth layer
# (user 2026-12-17) the five layers with the most spread in the TRUE field, so every column shows structure
# PICK = {"PERM": [9, 13, 16, 18, 22], "PORO": [1, 7, 12, 13, 18]}
# (user 2026-12-17) layers with the most high values (reds) in the TRUE field: share above 2000 mD / 0.33
PICK = {"PERM": [9, 13, 16, 18, 22], "PORO": [1, 2, 13, 14, 16]}


def hm_dir(tag):
    if tag == "INSIDE":
        return RES / "HM_RESULTS_INSIDE"
    for base in ("HM_RESULTS", "HM_RESULTS_store_during_placement"):
        if (RES / base / tag / "HM_MODELS.joblib").exists():
            return RES / base / tag
    raise FileNotFoundError(tag)


RUNS = [("aREKI + 0.05 C_m", "AREKI_CMS"), ("aREKI, no C_m", "INSIDE"), ("SMC + C_m", "SMC_CM")]
M = {tag: joblib.load(hm_dir(tag) / "HM_MODELS.joblib") for _, tag in RUNS}
with gzip.open(SUR / "data" / "static.pkl.gz", "rb") as f:
    act = np.asarray(pickle.load(f)["ensemble"])[:, 0] != 0
rd = lambda p: np.asarray([float(x) for x in Path(p).read_text().split() if x.replace(".", "", 1).replace("e", "", 1).replace("-", "").replace("+", "").isdigit()])  # noqa: E731
TRUE = {"PERM": rd(SUR / "simulator_data" / "permx.dat")[:nx * ny * nz],
        "PORO": rd(SUR / "simulator_data" / "porosity.dat")[:nx * ny * nz]}
I, J = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), indexing="ij")

for key, unit in (("PERM", "mD"), ("PORO", "fraction")):
    LAYERS = PICK[key]
    # rows = [("Prior mean", M["AREKI_CMS"]["PRIOR"][key]), ("True", TRUE[key])] + \
    rows = [("True", TRUE[key])] + \
           [(f"{name} mean", M[tag]["MEAN"][key]) for name, tag in RUNS]
    cubes = []
    for lab, v in rows:
        v = np.array(np.asarray(v, float).ravel(), float)
        if key == "PERM":  # (user 2026-12-17) ln k for this figure
            v = np.log(np.maximum(v, 1e-3))
        v[~act] = np.nan
        cubes.append((lab, v.reshape((nx, ny, nz), order="F")))
    allv = np.concatenate([c[:, :, [k - 1 for k in LAYERS]][np.isfinite(c[:, :, [k - 1 for k in LAYERS]])] for _, c in cubes])
    # norm = colors.Normalize(*np.nanpercentile(allv, [1, 99]))
    # (user 2026-12-17) colour range from the TRUE field only, so its reds read red; values above it saturate
    tv = cubes[0][1][:, :, [k - 1 for k in LAYERS]]  # the truth (prior row removed)
    # norm = colors.Normalize(*np.nanpercentile(tv[np.isfinite(tv)], [1, 95]))  # top 5 % of the truth reads dark red
    norm = colors.Normalize(*np.nanpercentile(tv[np.isfinite(tv)], [1, 99]))  # ln k: the truth's full range
    fig = plt.figure(figsize=(16, 14), dpi=110)
    for r, (lab, c) in enumerate(cubes):
        for q, k in enumerate(LAYERS):
            ax = fig.add_subplot(len(cubes), len(LAYERS), r * len(LAYERS) + q + 1, projection="3d")
            z = c[:, :, k - 1]
            fc = cm.jet(norm(np.nan_to_num(z, nan=norm.vmin)))
            fc[~np.isfinite(z)] = (1, 1, 1, 0)
            ax.plot_surface(I, J, np.zeros_like(I, float), facecolors=fc, rstride=1, cstride=1,
                            linewidth=0, antialiased=False, shade=False)
            ax.view_init(elev=45, azim=-60)  # map tilted 45 degrees, seen from the side so the tilt shows
            ax.set_box_aspect((nx, ny, 1), zoom=1.9)
            ax.set_axis_off()
            if r == 0:
                ax.set_title(f"layer {k}", fontsize=17, fontweight="bold", pad=0)
            if q == 0:
                ax.text2D(-0.12, 0.5, lab.replace("C_m", "$C_M$"), transform=ax.transAxes, rotation=90,
                          ha="center", va="center", fontsize=16, fontweight="bold")
    fig.subplots_adjust(left=0.04, right=0.89, top=0.93, bottom=0.01, wspace=0.0, hspace=0.0)
    cax = fig.add_axes([0.9, 0.25, 0.018, 0.5])
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap="jet"), cax=cax)
    cb.set_label("ln k (k in mD)" if key == "PERM" else f"porosity ({unit})", fontsize=16)
    cb.ax.tick_params(labelsize=14)
    fig.suptitle(f"{'ln k' if key == 'PERM' else 'Porosity'} in the five layers richest in high values: true and three "
                 "history-matched means", fontsize=19, fontweight="bold")
    p = OUT / f"hm_layers_tilt_{key.lower()}.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    print("wrote", p)
