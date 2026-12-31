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
"""The reservoir as the simulator's reader wrote it (tools/export_model.cpp): size, days, fluids, rock curves, start.

Nothing here belongs to one field.  Units are metric.  `EQ_FIELD` (JSON, from custom.physics_only.field in the settings)
can fix what is otherwise derived from the deck: steps, pressure_range, pressure_scale, depth_scale, gas_scale,
weak_layer, step_tolerance, shortest_step."""
import json
import os
import sys
from pathlib import Path

import numpy as np

MODES = ("SHUT", "ORAT", "WRAT", "GRAT", "LRAT", "RESV", "BHP", "THP", "RATE", "GRUP")


def refuse(m):
    """what the simulator may run but these equations do not have: say so, rather than forecast something else"""
    bad = []
    if m["satnum_regions"] > 1:
        bad.append(f"{m['satnum_regions']} saturation regions (SATNUM); one is supported")
    if m["pvtnum_regions"] > 1:
        bad.append(f"{m['pvtnum_regions']} PVT regions (PVTNUM); one is supported")
    if not m["pvto"] or not m["pvtg"]:
        bad.append("no live-oil and gas tables (PVTO with PVTG or PVDG)")
    if not m["swof"] or not m["sgof"]:
        bad.append("no SWOF and SGOF tables")
    if m["swatinit_cells"]:
        bad.append("SWATINIT")
    if m["drsdt"] >= 0 and m["vappars"][0] <= 0:
        bad.append("DRSDT")
    if m["hysteresis"] and m["ehystr_model"] != 0:
        bad.append(f"EHYSTR model {m['ehystr_model']}; 0 (Carlson) is supported")
    if m["sgof"] and np.abs(np.reshape(m["sgof"], (-1, 4))[:, 3]).max() > 0:
        bad.append("gas-oil capillary pressure")
    if bad:
        sys.exit("the label-free equations do not have this deck's: " + "; ".join(bad))


class Model:
    def __init__(self, prefix):
        self.prefix = str(prefix)
        if not Path(self.prefix + "_model.json").is_file():
            sys.exit(f"{self.prefix}_model.json is missing: run physics_only/run.py rocks again")
        m = self.m = json.load(open(self.prefix + "_model.json"))
        refuse(m)
        self.shape = tuple(m["dims"])
        lines = open(self.prefix + "_wells.txt").read().split("DAYS")
        self.wells = lines[0].split()
        self.days = np.r_[0.0, np.array(lines[1].split(), float) - m["start_day"]]
        self.steps = len(self.days) - 1
        f = json.loads(os.environ.get("EQ_FIELD") or "{}")
        f = {k: v for k, v in f.items() if v is not None}
        x = np.fromfile(self.prefix + "_props.f64").reshape(-1, len(m["props"]))
        z = np.fromfile(self.prefix + "_cells.f64").reshape(-1, 10)[:, 1]
        p = x[:, 0]
        table = np.reshape(m["pvtg"], (-1, 4))[:, 0]
        self.show = [0] + [int(v) for v in f.get("steps") or default_steps(self.steps)]
        if self.show[-1] != self.steps or sorted(set(self.show)) != self.show:
            sys.exit(f"field.steps must rise and end with the last report step, {self.steps}")
        self.p_range = tuple(f.get("pressure_range") or (max(1.02, table.min()), max(table.max(), 1.5 * p.max())))
        self.p_scale = tuple(f.get("pressure_scale") or (float(np.median(p)), max(10.0, 0.2 * float(np.median(p)))))
        self.z_scale = tuple(f.get("depth_scale") or (float(np.median(z)), max(10.0, float(np.ptp(z)) / 4)))
        self.rs_scale = float(f.get("gas_scale") or max(1.0, float(np.nanmax(x[:, 4]))))
        # share of the fluid in place a step may leave unbalanced before it is repeated shorter; 0: whole report steps
        self.step_tol, self.step_min = float(f.get("step_tolerance", 1e-4)), float(f.get("shortest_step", 0.1))
        self.weak_layer = int(f.get("weak_layer") or self.shape[2])


def default_steps(n):
    """ten report steps spread over the history, the last one included"""
    return sorted({int(v) for v in np.round(np.linspace(1, n, min(10, n)))})


def end_points(w, g, tol=1e-12):
    """the tables' own end points, as the simulator finds them (include/fluid.hpp); columns S kr kro"""
    first = lambda s, k: float(s[max(int(np.argmax(k > tol)) - 1, 0)]) if (k > tol).any() else float(s[-1])  # noqa: E731
    rest = lambda s, k: float(1 - s[int(np.argmax(k <= tol))]) if (k <= tol).any() else 0.0  # noqa: E731
    e = dict(sw_lo=float(w[0, 0]), sw_up=float(w[-1, 0]), sw_cr=first(w[:, 0], w[:, 1]), so_wcr=rest(w[:, 0], w[:, 2]),
             sg_lo=float(g[0, 0]), sg_up=float(g[-1, 0]), sg_cr=first(g[:, 0], g[:, 1]), so_gcr=rest(g[:, 0], g[:, 2]))
    if not e["sw_up"] > e["sw_cr"]:
        e["sw_cr"] = e["sw_lo"]
    if not e["sg_up"] > e["sg_cr"]:
        e["sg_cr"] = e["sg_lo"]
    return e
