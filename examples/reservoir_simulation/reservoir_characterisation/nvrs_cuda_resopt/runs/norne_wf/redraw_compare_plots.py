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
"""Redraw the 10-step comparison figures from the saved rates (no surrogate run): the 5x5 WOPR, WWPR and
WGPR panels of every well head (plot_rsm_percentile: per-well R2, overall R2 pooled over all wells and
steps) and the well-model comparison Histogram.png (RMSE row and R2 row).  Reads each head's
PhysicsNeMo.xlsx and NVRS-CUDA.xlsx (Flow.xlsx in older runs) under surrogate/RESULTS/FORWARD_RESULTS/RESULTS/COMPARE_RESULTS/PINO, or
an ALL_STEPS_<n> folder given as the first argument.  Then rebuilds the GUI page (section_reports.py)."""
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "surrogate" / "src"
sys.path.insert(0, str(SRC))
from compare.sequential.misc_operations import plot_rsm_percentile, rmse_r2_histogram  # noqa: E402

BASE = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    SRC.parent / "RESULTS" / "FORWARD_RESULTS" / "RESULTS" / "COMPARE_RESULTS" / "PINO")
HEADS = {"PEACEMANN_CCR": "Neural Operator - CCR", "PEACEMANN_FNO": "Neural Operator - FNO",
         "PEACEMANN_FNO_CCR": "Neural Operator - FNO+CCR", "PEACEMANN_HYBRID": "HYBRID well model (per quantity)"}


def read(f):
    """write_rsm sheet: row 0 holds the well names, column 0 the time; 3 N_pr rate columns."""
    x = pd.read_excel(f, header=None).values
    names = [str(v) for v in x[1, 1:]]
    v = pd.DataFrame(x[2:]).apply(pd.to_numeric, errors="coerce").values
    v = v[np.isfinite(v).all(1)]  # empty rows at the end of the sheet
    return v[:, 0], names, v[:, 1:]


preds, truths = {}, None
for h, lab in HEADS.items():
    d = BASE / h
    if not (d / "PhysicsNeMo.xlsx").exists():
        continue
    t, names, P = read(d / "PhysicsNeMo.xlsx")
    _, _, Y = read(d / "NVRS-CUDA.xlsx" if (d / "NVRS-CUDA.xlsx").exists() else d / "Flow.xlsx")
    n = P.shape[1] // 3
    wells = names[:n]
    q = {k: (P[:, i * n:(i + 1) * n], Y[:, i * n:(i + 1) * n]) for i, k in enumerate(("WOPR", "WWPR", "WGPR"))}
    cwd = os.getcwd()
    os.chdir(d)
    for k, (p, y) in q.items():
        plot_rsm_percentile(p, y, t, wells, n, k)
    os.chdir(cwd)
    preds[lab] = {k.lower(): v[0] for k, v in q.items()}
    truths = {k.lower(): v[1] for k, v in q.items()}
    print(f"{h}: panels redrawn", flush=True)
if preds:
    r = rmse_r2_histogram(preds, truths, str(BASE.parent / "Histogram.png"))
    for k in ("wopr", "wwpr", "wgpr"):
        print(k, "R2 %:", {m: round(v, 1) for m, v in zip(r["models"], r["r2"][k])})
subprocess.call([sys.executable, str(HERE / "section_reports.py"), "compare"], cwd=HERE)
