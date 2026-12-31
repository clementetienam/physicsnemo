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
"""The fast solver as a simulator of its own: decks in, well rates and states out.  No networks and no training.

    python physics_only/simulate.py                          # the deck of conf/DECK_CONFIG.yaml
    python physics_only/simulate.py A/FIELD.DATA B/FIELD.DATA --run-deck RUN.DATA --out results

Decks given together must share the grid size and the schedule; they are run as one batch, which costs much less than one
by one.  It is sequential implicit and approximate: NVRS-CUDA remains the reference.  In the output folder:
rates.csv (every producer at every report step), states_<number>.npz (active cells) and simulation.html.
"""
import argparse
import base64
import csv
import io
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import yaml

import run as steps
from rates import well_rates

HERE = Path(__file__).resolve().parent


def page(out, decks, days, total, seconds):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
    for p, title in enumerate(("Oil", "Water", "Gas")):
        for q in total:
            ax[p].plot(days[1:], q[p, 1:], lw=0.8, color="#3b8f6a")
        ax[p].set(title=title + " rate of the field", xlabel="days", ylabel="m3/day")
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=130)
    plt.close(fig)
    rows = "".join(f"<tr><td>{i}</td><td style='text-align:left'>{d}</td>" + "".join(f"<td>{np.trapezoid(v, days):,.0f}</td>" for v in q) + "</tr>"
                   for i, (d, q) in enumerate(zip(decks, total)))
    (out / "simulation.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Fast solver</title><style>body{font:15px sans-serif;max-width:1150px;margin:2em auto}"
        "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:4px 10px;text-align:right}img{width:100%}</style>"
        f"<h1>Fast solver</h1><p>{len(decks)} deck(s), {len(days) - 1} report steps, {seconds:.1f} s of simulation.</p>"
        f"<img src='data:image/png;base64,{base64.b64encode(b.getvalue()).decode()}'>"
        f"<table><tr><th>number</th><th>deck</th><th>oil (m3)</th><th>water (m3)</th><th>gas (m3)</th></tr>{rows}</table>", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("decks", nargs="*", type=Path, help="field decks; none: the deck of the settings")
    ap.add_argument("--run-deck", type=Path, help="NVRS-CUDA run deck with what the field deck leaves out")
    ap.add_argument("--tolerance", type=float, help="share of the fluid in place a step may leave unbalanced before it is repeated shorter; 0: whole report steps")
    ap.add_argument("--out", type=Path, help="output folder")
    ap.add_argument("--config", default=str(HERE.parent / "conf/DECK_CONFIG.yaml"), help="settings file")
    a = ap.parse_args()
    custom = yaml.safe_load(open(a.config, encoding="utf-8"))["custom"]
    cfg, own = custom["physics_only"], (HERE.parent / custom["DECK"]).resolve()
    decks = [Path(os.path.abspath(d)) for d in a.decks] or [own]        # a link stays a link: INCLUDE files are looked up beside it
    for d in decks:
        if not d.is_file():
            sys.exit(f"no deck {d}")
    run_deck = (a.run_deck or HERE.parent / cfg["run_deck"]).resolve()
    out = (a.out or HERE.parent / cfg["folder"] / "simulation").resolve()
    # the choices made for the deck of the settings hold for that deck and for others of its name
    field = dict(cfg.get("field") or {}) if all(d.name == own.name for d in decks) else {}
    if a.tolerance is not None:
        field["step_tolerance"] = a.tolerance
    out.mkdir(parents=True, exist_ok=True)
    exe, ids = steps.exporter(out), [f"m{i:03d}" for i in range(len(decks))]
    for n, d in zip(ids, decks):
        (out / "rocks" / n).mkdir(parents=True, exist_ok=True)
        steps.export(exe, out / "rocks" / n, d, run_deck)
    steps.compile_kernels()
    t = time.time()
    env = {**steps.LOSS, "EQ_WORK": out, "EQ_DECK_DIR": decks[0].parent, "EQ_TRUTH": out, "EQ_FIELD": json.dumps(field), "PYTHONUNBUFFERED": 1,
           "VS": 1000000, "FIX": 5, "FIT": 2, "INNER": 1, "NONET": 1, "OUT": out, "GROUPS_": ",".join(ids)}
    if steps.call("forecast_equations.py", env, out):
        sys.exit("the simulation failed, see the lines above")
    data = pickle.load(open(out / f"rates_{ids[0]}.pkl", "rb"))
    days, total = np.asarray(data["days"]), []
    with open(out / "rates.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["deck", "day", "well", "oil_m3_per_day", "water_m3_per_day", "gas_m3_per_day"])
        for m, n in enumerate(ids):
            wells, q = well_rates(str(out / "rocks" / n), data, m)
            total.append(q.sum(2))
            for k in range(1, len(days)):
                w.writerows([m, f"{days[k]:g}", name, *(f"{v:.6g}" for v in q[:, k, j])] for j, name in enumerate(wells) if q[:, k, j].any())
            os.replace(out / f"walk_{n}.npz", out / f"states_{m}.npz")
    page(out, decks, days, total, data.get("seconds", time.time() - t))
    print("   RESULT PAGE :", out / "simulation.html", flush=True)


if __name__ == "__main__":
    main()
