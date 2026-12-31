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
"""Relative permeability of every cell from the deck's tables: end-point scaling with two or three points, Carlson
hysteresis of oil and gas, the simulator's three-phase oil rule (include/fluid.hpp)."""
import numpy as np
import torch
from model import end_points

NAMES = ("SWL", "SWCR", "SWU", "SGL", "SGCR", "SGU", "SOWCR", "SOGCR", "KRW", "KRO", "KRG")


def interp(x, xp, fp):
    x = torch.clamp(x, xp[0], xp[-1]).contiguous()
    j = torch.clamp(torch.searchsorted(xp, x) - 1, 0, len(xp) - 2)
    return fp[j] + (x - xp[j]) / (xp[j + 1] - xp[j]) * (fp[j + 1] - fp[j])


def line(S, x1, x2, t1, t2):
    d = x2 - x1
    return torch.where(d > 1e-12, t1 + (S - x1) * (t2 - t1) / torch.clamp(d, min=1e-12), t1 + 0 * S)


class Curves:
    def __init__(self, m, props, dev, dt=torch.float64):
        f = lambda a: torch.as_tensor(np.array(a, float, order="C").copy(), dtype=dt, device=dev)  # noqa: E731
        w, g = np.reshape(m["swof"], (-1, 4)), np.reshape(m["sgof"], (-1, 4))
        E = end_points(w, g)
        self.T = {k: f(v) for k, v in (("sw", w[:, 0]), ("krw", w[:, 1]), ("krow", w[:, 2]), ("sg", g[:, 0]), ("krg", g[:, 1]), ("krog", g[:, 2]))}
        self.t = {k: f(v) for k, v in E.items()}
        self.three, self.hyst = bool(m["three_point"] and m["endscale"]), bool(m["hysteresis"] and m["ehystr_model"] == 0)
        own = dict(SWL=E["sw_lo"], SWCR=E["sw_cr"], SWU=E["sw_up"], SGL=E["sg_lo"], SGCR=E["sg_cr"], SGU=E["sg_up"], SOWCR=E["so_wcr"],
                   SOGCR=E["so_gcr"], KRW=w[-1, 1], KRO=w[0, 2], KRG=g[-1, 1])
        col = {n: i for i, n in enumerate(m["props"])}

        def points(pre):
            o = {}
            for n in NAMES:
                v = props[:, col[pre + n]] if m["endscale"] else np.full(len(props), np.nan)
                o[n.lower()] = np.where(np.isnan(v), own[n], v)
            return o

        d, i = points(""), points("I")
        # heights as factors on the tables' own maxima
        for o in (d, i):
            for k in ("krw", "kro", "krg"):
                o[k] = o[k] / own[k.upper()]
        self.match_g, self.match_o = bool((d["krg"] != i["krg"]).any()), bool((d["kro"] != i["kro"]).any())
        same = lambda v: f(v[0]) if (v == v[0]).all() else f(v)  # noqa: E731   (one number where all cells agree)
        self.d, self.i = {k: same(v) for k, v in d.items()}, {k: same(v) for k, v in i.items()}
        self.swl, self.span = f(d["swl"]), f(d["swu"] - d["swl"])

    def _map(self, S, x1, x2, x3, t1, t2, t3):
        if not self.three:
            return line(S, x1, x3, t1, t3)
        ok = (x2 > x1 + 1e-12) & (x3 > x2 + 1e-12) & (t2 >= t1) & (t3 >= t2)
        a = t1 + (S - x1) * (t2 - t1) / torch.clamp(x2 - x1, min=1e-12)
        b = t2 + (S - x2) * (t3 - t2) / torch.clamp(x3 - x2, min=1e-12)
        return torch.where(ok, torch.where(S <= x2, a, b), line(S, x1, x3, t1, t3))

    def _back(self, y, x1, x2, x3, t1, t2, t3):
        inv = lambda a, b, u, v: torch.where(v - u > 1e-12, a + (y - u) * (b - a) / torch.clamp(v - u, min=1e-12), a + 0 * y)  # noqa: E731
        if not self.three:
            return inv(x1, x3, t1, t3)
        ok = (x2 > x1 + 1e-12) & (x3 > x2 + 1e-12) & (t2 >= t1) & (t3 >= t2)
        first = (y < t2) | ((t2 > t1) & (y <= t2))
        return torch.where(ok, torch.where(first, inv(x1, x2, t1, t2), inv(x2, x3, t2, t3)), inv(x1, x3, t1, t3))

    def _gas(self, e):
        t = self.t
        return e["sgcr"], 1 - e["sogcr"] - e["swl"], e["sgu"], t["sg_cr"], 1 - t["so_gcr"] - t["sw_lo"], t["sg_up"]

    def _oil(self, e):
        t = self.t
        return e["swl"] + e["sgl"], e["swcr"] + e["sgl"], 1 - e["sowcr"], t["sw_lo"] + t["sg_lo"], t["sw_cr"] + t["sg_lo"], 1 - t["so_wcr"]

    def relperm(self, Sw, Sg, sg_hy, sw_ow_hy):
        """krw, kro, krg; sg_hy the largest gas a cell has held, sw_ow_hy the smallest water plus gas"""
        T, t, d, i = self.T, self.t, self.d, self.i
        swl = self.swl
        sw = torch.maximum(Sw, swl)
        ow = sw + Sg
        ge = oe = d
        gc, oc = Sg, ow
        if self.hyst:
            hg, ho = Sg < sg_hy, ow > sw_ow_hy
            tab = self._map(sg_hy, *self._gas(d))
            if self.match_g:      # curves of different height meet at the same krg, not at the same table saturation
                tab = interp(interp(tab, T["sg"], T["krg"]) * d["krg"] / i["krg"], T["krg"], T["sg"])
            gc = torch.where((sg_hy > d["sgcr"]) & hg, Sg + (self._back(tab, *self._gas(i)) - sg_hy), Sg)
            tab = self._map(sw_ow_hy, *self._oil(d))
            if self.match_o:
                tab = interp(interp(tab, T["sw"], T["krow"]) * d["kro"] / i["kro"], T["krow"].flip(0), T["sw"].flip(0))
            oc = torch.where((sw_ow_hy < 2) & ho, ow + (self._back(tab, *self._oil(i)) - sw_ow_hy), ow)
            ge = {k: torch.where(hg, i[k], d[k]) for k in d}
            oe = {k: torch.where(ho, i[k], d[k]) for k in d}
        krw = interp(self._map(Sw, d["swcr"], 1 - d["sowcr"] - d["sgl"], d["swu"], t["sw_cr"], 1 - t["so_wcr"] - t["sg_lo"], t["sw_up"]),
                     T["sw"], T["krw"]) * d["krw"]
        krg = interp(self._map(gc, *self._gas(ge)), T["sg"], T["krg"]) * ge["krg"]
        krow = interp(self._map(oc, *self._oil(oe)), T["sw"], T["krow"]) * oe["kro"]
        krog = interp(self._map(Sg + sw - swl, d["sgl"], d["sgcr"], 1 - swl - d["sogcr"], t["sg_lo"], t["sg_cr"], 1 - t["sw_lo"] - t["so_gcr"]),
                      T["sg"], T["krog"]) * ge["kro"]
        w = sw - swl
        s = w + Sg
        both = 0.5 * (krow + krog)
        mixed = (Sg * krog + w * krow) / torch.clamp(s, min=1e-30)
        a = (1e-5 - s) / 0.5e-5
        return krw, torch.where(s <= 0.5e-5, both, torch.where(s < 1e-5, a * both + (1 - a) * mixed, mixed)), krg
