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
"""One HTML page for a forecast: field rates of every test rock, and the scores where an NVRS-CUDA run exists."""
import base64
import glob
import io
import os
import pickle
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import states  # noqa: E402
from rates import well_rates  # noqa: E402

OUT = sys.argv[1]
IDS = [int(i) for i in sys.argv[2:]]


def main():
    groups = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(OUT + "/rates_*.pkl"))]
    where = {n: (g, m) for g in groups for m, n in enumerate(g["names"])}
    table, pictures = [], []
    for i in IDS:
        name = f"m{i:03d}"
        g, m = where[name]
        days = np.asarray(g["days"])
        wells, q = well_rates(os.path.join(os.environ["EQ_WORK"], "rocks", name), g, m)
        z = np.load(glob.glob(f"{OUT}/walk_{name}.npz")[0])
        field = states.score(name, [z["p"], z["sw"], z["sg"]], z["steps"])
        truth = states.rates(i, days)
        rate = None
        fig, ax = plt.subplots(1, 3, figsize=(11, 3.2), constrained_layout=True)
        for p, title in enumerate(("Oil", "Water", "Gas")):
            if truth is not None:
                ax[p].plot(days[1:], truth[1][p, 1:].sum(1), ".-", ms=1.4, lw=0.35, color="red", label="NVRS-CUDA", zorder=3)
            ax[p].plot(days[1:], q[p, 1:].sum(1), lw=0.8, color="#3b8f6a", label="forecast, no labels")
            ax[p].set(title=title + " rate of the field", xlabel="days", ylabel="m3/day")
        ax[0].legend(frameon=False, fontsize=8)
        if truth is not None:
            k = [wells.index(w) for w in truth[0]]
            rate = [states.r2(q[p][1:, k], truth[1][p, 1:]) for p in range(3)]
        b = io.BytesIO()
        fig.savefig(b, format="png", dpi=110)
        plt.close(fig)
        pictures.append(f"<h2>Rock {i}</h2><img src='data:image/png;base64,{base64.b64encode(b.getvalue()).decode()}'>")
        cells = [*(field or ["not run"] * 4), *(rate or ["not run"] * 3)]
        table.append(f"<tr><td>{i}</td>" + "".join(f"<td>{c:.3f}</td>" if isinstance(c, float) else f"<td>{c}</td>" for c in cells) + "</tr>")
        if rate:
            print(f"  Rock {i}: R2 of the well rates, oil {rate[0]:.3f}, water {rate[1]:.3f}, gas {rate[2]:.3f}", flush=True)
    head = "".join(f"<th>{h}</th>" for h in ("Rock", "Pressure", "Water sat.", "Gas sat.", "Oil sat.", "Oil rate", "Water rate", "Gas rate"))
    page = os.path.join(OUT, "forecast.html")
    with open(page, "w") as f:
        f.write("<!doctype html><meta charset='utf-8'><title>Forecast trained on the equations alone</title><style>body{font:15px sans-serif;max-width:1150px;margin:2em auto}"
                "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:4px 10px;text-align:right}img{width:100%}</style>"
                "<h1>Forecast trained on the equations alone</h1><p>R&sup2; against NVRS-CUDA: states at ten report steps, rates of all producers at every report step.</p>"
                f"<table><tr>{head}</tr>{''.join(table)}</table>{''.join(pictures)}")
    print("\n  RESULT PAGE :", page, flush=True)


if __name__ == "__main__":
    main()
