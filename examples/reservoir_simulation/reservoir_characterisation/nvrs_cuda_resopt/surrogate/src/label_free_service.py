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
"""Rates of ANY set of new wells from the label-free forecast, with the wells inside the equations.

Well placement (resopt.optim.forward.LabelFreeForward) starts this once and sends any number of plans per
line, forecast together in batches of physics_only.forecast_batch:
    in   {"plans": [[{"name": "P1", "kind": "PROD", "i": 12, "j": 40, "k1": 1, "k2": 18, "rate": 0.0}, ...], ...]}
    out  {"t_days": [...], "rates": [[[[WOPR, WWPR, WGPR] per report step] per producer] per plan]}   sm3/day
The plan is written into the schedule of the matched deck exactly as for the NVRS-CUDA check (Plan.schedule: producers
on an oil-rate target with a lower pressure limit, the history wells kept), NVRS-CUDA's reader turns it into cells,
connections and wells, and physics_only/forecast_service.py runs the 247 report steps.  Unlike the services built on
the matched model's stored states, the new wells change the pressure and saturations, and injectors count."""
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
STDOUT = os.dup(1)           # answers only
os.dup2(2, 1)
BHP_MIN = float(os.environ.get("NORNE_PLACEMENT_BHP", "150"))
BHP_INJ = float(os.environ.get("NORNE_PLACEMENT_BHP_INJ", "450"))


def answer(d):
    os.write(STDOUT, (json.dumps(d) + "\n").encode())


def oil_target():
    """the oil rate a new producer is asked for: the one of perwell_service.py, or the median of the history wells"""
    f = HERE.parent / "MODELS/PERWELL/perwell_choice.json"
    if f.exists():
        c = np.asarray(json.loads(f.read_text())["new_well_ctrl"], float)
        if (c[:, 0] > 0).any():
            return float(c[c[:, 0] > 0, 0].mean())
    import torch
    from compare.sequential.misc_plotting_utils import read_compdats2
    from utils.well_analytic import AnalyticWells
    sim = HERE.parent / "simulator_data"
    _, producers, _ = read_compdats2(str(sim / "NORPT_NOKH.SCH"), str(sim / "summaryShort.inc"))
    c = AnalyticWells([e[-1] for e in producers], torch.device("cuda")).ctrl[..., 0].cpu().numpy()
    return float(np.median(c[c > 0]))


def main():
    from physics_only.client import Service, settings
    from physics_only.run import export
    from resopt.optim.wells import Plan, Well

    wrapper = Path(sys.argv[1])
    deck = Path(re.search(r"^FIELDDECK\s+(\S+)", wrapper.read_text(errors="replace"), re.M)[1])
    text = deck.read_text(errors="replace").replace("\r", "")
    at = re.search(r"^\s*SCHEDULE\b", text, re.M)
    custom = yaml.safe_load(open(HERE / "conf/DECK_CONFIG.yaml", encoding="utf-8"))["custom"]
    s, orat = Service(settings(custom)), oil_target()
    beside = [f.resolve() for f in deck.parent.iterdir() if f.is_file() and f != deck and f.stat().st_size < 1 << 28]

    def folder(k, wells):
        """the matched deck with this plan's wells, exported, in folder k"""
        d = Path(s.tmp) / f"plan{k:03d}"
        if not d.is_dir():
            d.mkdir()
            for f in beside:
                os.symlink(f, d / f.name)
        if wells:
            plan = Plan([Well(**w) for w in wells]).schedule(BHP_MIN, BHP_INJ, orat)
            (d / deck.name).write_text(f"{text[:at.start()]}SCHEDULE\n{plan}\n{text[at.end():]}")
        else:
            (d / deck.name).write_text(text)
        export(s.exe, d, deck.name, s.g["run_deck"])
        return str(d)

    def rates(plans):
        with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
            return s.forecast(list(ex.map(folder, range(len(plans)), plans)))

    base = rates([[]])
    days = base["days"].tolist()
    print(f"label_free_service: {s.g['forward']}, matched deck {deck}, {len(days)} report steps, {s.seconds} s per plan, "
          f"new producers ORAT {orat:.0f} sm3/day, BHP >= {BHP_MIN:g} bar", file=sys.stderr, flush=True)
    answer({"ready": True, "model": f"label-free ({s.g['forward']})", "t_days": days, "orat": orat, "wrat": 0.0, "grat": 0.0})
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            plans = json.loads(line)["plans"]
            r = rates(plans)
            names = [str(w) for w in r["wells"]]
            q = [[r["rates"][k][:, :, names.index(w["name"])].T.tolist() for w in wells if w["kind"] == "PROD"]
                 for k, wells in enumerate(plans)]
            answer({"t_days": days, "rates": q})
        except Exception as ex:  # one bad plan must not end the service
            answer({"error": f"{type(ex).__name__}: {ex}"})
    s.close()


if __name__ == "__main__":
    main()
