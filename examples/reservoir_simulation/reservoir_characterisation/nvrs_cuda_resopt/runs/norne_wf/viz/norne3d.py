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

"""3-D Norne field figures for the HTML reports: the corner-point renderer of the NVRS-CUDA vs OPM
ablation report (ablation_compare.py, matplotlib), on Norne's own geometry (norne_geom/cgrid.bin)
with the well heads, colour map jet throughout.  The default for every Norne result page.

    compare_panel(path, title, rows, ref="NVRS-CUDA", cmp="surrogate")
        rows: (label, cmap, ref_xyz, cmp_xyz) with fields (nx, ny, nz), NaN where inactive;
        columns ref | cmp | ref - cmp, shared colour range per row
    rock_panel(path, title, fields): one row of (label, cmap, field_xyz)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GEOM = HERE / "norne_geom"
DIMS = (22, 112, 46)  # (nz, ny, nx), as ablation_compare takes them


def _lib(ref, cmp):
    sys.path.insert(0, str(HERE))
    os.environ.pop("NVRS_REF_LABEL", None)
    import ablation_compare as ac
    ac.DIFF_CMAP = "jet"  # the user's standard: jet for every field and difference
    # Column titles: the renderer writes "OPM Flow", "NVRS-CUDA", "OPM − NVRS" and relabels them in
    # order; a non-breaking hyphen in the reference name keeps the second rule off the first title.
    r = ref.replace("-", "\u2011")
    ac._RELABEL[:] = [("OPM − NVRS", f"{r} − {cmp}"), ("OPM - NVRS", f"{r} - {cmp}"),
                      ("NVRS-CUDA", cmp), ("OPM Flow", r)]
    if not getattr(ac, "_norne3d_hooked", False):
        import matplotlib.text as mtext
        _set = mtext.Text.set_text
        mtext.Text.set_text = lambda self, s: _set(self, ac.relabel(s) if isinstance(s, str) else s)
        ac._norne3d_hooked = True
    return ac


def wells():
    m = json.loads((GEOM / "meta.json").read_text())
    return [w for w in m.get("wells", []) if "i" in w and "j" in w]


def _zyx(a):
    return np.asarray(a, float).transpose(2, 1, 0)


def compare_panel(path, title, rows, ref="NVRS-CUDA", cmp="surrogate", elev=30, azim=45):
    ac = _lib(ref, cmp)
    rr = []
    for label, cmap, a, b in rows:
        cmap = "jet"
        a, b = _zyx(a), _zyx(b)
        lo, hi = np.nanpercentile(np.concatenate([a[np.isfinite(a)], b[np.isfinite(b)]]), [1, 99])
        d = a - b
        m = float(np.nanpercentile(np.abs(d[np.isfinite(d)]), 99)) or 1e-30
        rr.append((label, cmap, a, b, d, float(lo), float(hi), m))
    job = (str(path), title, rr, wells(), elev, azim, str(GEOM / "cgrid.bin"), DIMS, None)
    return ac._panel_worker(job)


def rock_panel(path, title, fields, elev=30, azim=45):
    ac = _lib("NVRS-CUDA", "surrogate")
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors
    geom = ac._corner_point(str(GEOM / "cgrid.bin"), DIMS)
    fig = plt.figure(figsize=(9.0 * len(fields), 8.0), dpi=95)
    for c, (label, cmap, f) in enumerate(fields):
        cmap = "jet"
        f = _zyx(f)
        lo, hi = np.nanpercentile(f[np.isfinite(f)], [1, 99])
        ax = fig.add_subplot(1, len(fields), c + 1, projection="3d")
        ac._draw_structure(ax, geom, f, lo, hi, cmap, wells(), elev, azim, label_sep=0.07, label_wells=(c == 0))
        ax.set_title(label, fontsize=15, fontweight="bold")
        sm = cm.ScalarMappable(cmap=plt.get_cmap(cmap), norm=colors.Normalize(lo, hi)); sm.set_array([])
        fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.08, shrink=0.6, label=label)
    if len(fields) > 1:
        fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    ac.place_well_labels(fig)  # the well names, laid out as compare.py does
    fig.savefig(path, dpi=ac.PANEL_DPI, bbox_inches="tight")
    plt.close(fig)
    return path

def rock_grid(path, title, fields, ncols=4, elev=30, azim=45, shared=True, unit=""):
    """Several rock fields on Norne's corner-point grid in a grid of panels (jet), one shared colour
    range (1st-99th percentile of all panels) so the panels compare directly; wells drawn on each."""
    ac = _lib("NVRS-CUDA", "surrogate")
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors
    geom = ac._corner_point(str(GEOM / "cgrid.bin"), DIMS)
    ff = [(lab, _zyx(f)) for lab, _c, f in fields]
    allv = np.concatenate([f[np.isfinite(f)].ravel() for _, f in ff])
    glo, ghi = np.nanpercentile(allv, [1, 99])
    nrow = int(np.ceil(len(ff) / ncols))
    fig = plt.figure(figsize=(8.0 * ncols, 7.4 * nrow), dpi=95)
    for c, (label, f) in enumerate(ff):
        lo, hi = (glo, ghi) if shared else np.nanpercentile(f[np.isfinite(f)], [1, 99])
        ax = fig.add_subplot(nrow, ncols, c + 1, projection="3d")
        ac._draw_structure(ax, geom, f, lo, hi, "jet", wells(), elev, azim, label_sep=0.07, label_wells=(c == 0))
        ax.set_title(label, fontsize=20, fontweight="bold")
        if not shared:
            sm = cm.ScalarMappable(cmap=plt.get_cmap("jet"), norm=colors.Normalize(lo, hi)); sm.set_array([])
            cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.08, shrink=0.6)
            cb.ax.tick_params(labelsize=16)  # legible ticks (user 2026-12-12)
            if unit:
                cb.set_label(unit, fontsize=18, fontweight="bold")
    if shared:
        sm = cm.ScalarMappable(cmap=plt.get_cmap("jet"), norm=colors.Normalize(glo, ghi)); sm.set_array([])
        cb = fig.colorbar(sm, ax=fig.axes, fraction=0.015, pad=0.02, shrink=0.7)
        cb.ax.tick_params(labelsize=18)  # legible ticks (user 2026-12-12)
        if unit:
            cb.set_label(unit, fontsize=20, fontweight="bold")
    fig.suptitle(title, fontsize=24, fontweight="bold")
    ac.place_well_labels(fig)
    fig.savefig(path, dpi=ac.PANEL_DPI, bbox_inches="tight")
    plt.close(fig)
    return path
