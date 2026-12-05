# SPDX-FileCopyrightText: Copyright (c) 2024 - 2026 NVIDIA CORPORATION & AFFILIATES.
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

"""History-matching data: per-well production data from a run's ECLIPSE summary.

The data vector is what an engineer matches:

    producers   WOPR  oil production rate
                WWPR  water production rate
                WGPR  gas production rate
                WWCT  water cut            (WWPR / (WOPR + WWPR))
                WGOR  gas-oil ratio        (WGPR / WOPR)
    injectors   WBHP  bottom-hole pressure

each sampled at fixed report times (so runs with different time steps line up), stacked
quantity by quantity, well by well:  [q1 w1 t1..tn, q1 w2 t1..tn, ..., q2 w1 ...].
``noise`` gives each quantity's observation error: a fraction of the value with a floor
(rates, GOR) or an absolute error (water cut, BHP).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from resopt.generic_ar.eclio import read_summary

PRODUCER_QUANTITIES = ("WOPR", "WWPR", "WGPR", "WWCT", "WGOR")
INJECTOR_QUANTITIES = ("WBHP",)
# (relative error, absolute floor / absolute error)
DEFAULT_NOISE = {"WOPR": (0.10, 1.0), "WWPR": (0.10, 1.0), "WGPR": (0.10, 10.0),
                 "WWCT": (0.0, 0.02), "WGOR": (0.10, 5.0), "WBHP": (0.0, 5.0)}


@dataclass
class Layout:
    times: np.ndarray
    rows: list  # [(quantity, well)] in data order
    producers: list
    injectors: list

    @property
    def size(self):
        return len(self.rows) * len(self.times)

    def labels(self):
        return [f"{q}:{w}@{t:g}" for q, w in self.rows for t in self.times]


def _summary(out_dir: Path):
    out_dir = Path(out_dir)
    sm = next(out_dir.rglob("*.SMSPEC"), None)
    un = next(out_dir.rglob("*.UNSMRY"), None)
    if sm is None or un is None:
        raise FileNotFoundError(f"no SMSPEC/UNSMRY under {out_dir} (run NVRS with ECLOUT 1)")
    return read_summary(sm, un)


def _well_series(S, kw, w):
    if kw == "WGOR":
        o, g = S.vectors.get(("WOPR", w)), S.vectors.get(("WGPR", w))
        if o is None or g is None:
            return None
        return np.where(np.abs(o) > 1e-9, g / np.maximum(np.abs(o), 1e-9), 0.0)
    if kw == "WWCT" and ("WWCT", w) not in S.vectors:
        o, wa = S.vectors.get(("WOPR", w)), S.vectors.get(("WWPR", w))
        if o is None or wa is None:
            return None
        return np.where(np.abs(o) + np.abs(wa) > 1e-9, wa / np.maximum(np.abs(o) + np.abs(wa), 1e-9), 0.0)
    return S.vectors.get((kw, w))


def layout(truth_out: Path, quantities=PRODUCER_QUANTITIES + INJECTOR_QUANTITIES, n_times: int = 12) -> Layout:
    """The data layout, from the run that plays the observed field (its wells and time span)."""
    S = _summary(truth_out)
    wells = sorted({w for (k, w) in S.vectors if k.startswith("W") and w not in ("FIELD",)})
    inj = [w for w in wells if np.nanmax(np.abs(S.vectors.get(("WWIR", w), np.zeros(1)))) > 0
           or np.nanmax(np.abs(S.vectors.get(("WGIR", w), np.zeros(1)))) > 0]
    prod = [w for w in wells if w not in inj]
    t = S.t[S.t > 0]
    times = np.linspace(t.min(), t.max(), n_times) if t.size else np.array([0.0])
    rows = [(q, w) for q in quantities if q in PRODUCER_QUANTITIES for w in prod]
    rows += [(q, w) for q in quantities if q in INJECTOR_QUANTITIES for w in inj]
    return Layout(times, rows, prod, inj)


def data(out_dir: Path, lay: Layout) -> np.ndarray:
    """The data vector of one run, in the layout ``lay`` (missing series are zero)."""
    S = _summary(out_dir)
    v = []
    for q, w in lay.rows:
        s = _well_series(S, q, w)
        v.append(np.interp(lay.times, S.t, s) if s is not None and len(s) == len(S.t) and len(s)
                 else np.zeros(len(lay.times)))
    return np.concatenate(v)


def noise_variance(d: np.ndarray, lay: Layout, noise: dict | None = None, scaling: dict | None = None) -> np.ndarray:
    """Diagonal C_D for the data ``d`` (the observations) in layout ``lay``.

    ``scaling`` = {method: max, noise_level, floor}: the data of each quantity (WOPR, WWPR, ...)
    divided by that quantity's largest observed value, so every quantity lies in [0, 1], the
    prediction divided by the same maximum, and one noise rule for every quantity in those units,
    var = noise_level x d_scaled (Norne's C_D in history_matching.py, there on its power-of-ten
    row scaling), floored at floor^2.  Returned in the raw units (sd_scaled x max): dividing the
    data, the prediction and sd by the same number leaves (y - d)/sd unchanged, so this is the
    misfit of the scaled data exactly, and every method uses it with no other change.  Without
    ``scaling``: the per-quantity [relative, floor] rule of ``noise``."""
    nt = len(lay.times)
    if scaling and str(scaling.get("method", "none")).lower() == "norne":
        # Norne (src/inverse/history_matching.py compute_rowwise_scaling, get_keep_mask and
        # utils/ensemble_generation.py's C_D): every datum and its prediction times
        # s = 10^-floor(log10|d|), so the scaled datum is in [1, 10); var = noise_level x scaled
        # datum; data <= 1e-4 are dropped (here: sd so large they carry no weight).  Norne's
        # noise_level: 25 % by default (run_inverse.py), 5 % in InverseConfig.
        lvl = float(scaling.get("noise_level", 0.25))
        a = np.abs(np.asarray(d, float))
        keep = a > float(scaling.get("threshold", 1e-4))
        s = np.ones_like(a)
        s[keep] = 10.0 ** (-np.floor(np.log10(a[keep])))
        sd = np.full_like(a, 1e30)
        sd[keep] = np.sqrt(lvl * a[keep] * s[keep]) / s[keep]
        return sd ** 2
    if scaling and str(scaling.get("method", "none")).lower() == "max":
        lvl, fl = float(scaling.get("noise_level", 0.01)), float(scaling.get("floor", 0.01))
        sd = np.empty_like(d, dtype=float)
        mx = {}
        for r, (q, _) in enumerate(lay.rows):
            mx[q] = max(mx.get(q, 0.0), float(np.max(np.abs(d[r * nt:(r + 1) * nt]))))
        for r, (q, _) in enumerate(lay.rows):
            m = mx[q] if mx[q] > 0 else 1.0
            ds = np.abs(d[r * nt:(r + 1) * nt]) / m
            sd[r * nt:(r + 1) * nt] = np.maximum(np.sqrt(lvl * ds), fl) * m
        return sd ** 2
    noise = {**DEFAULT_NOISE, **(noise or {})}
    sd = np.empty_like(d, dtype=float)
    for r, (q, _) in enumerate(lay.rows):
        rel, floor = noise.get(q, (0.1, 1.0))
        x = np.abs(d[r * nt:(r + 1) * nt])
        sd[r * nt:(r + 1) * nt] = np.maximum(rel * x, floor)
    return sd ** 2


def from_rates(rates: np.ndarray, wells: list, lay: Layout, t_src: np.ndarray) -> np.ndarray:
    """The data vector from per-well rates (n_t, n_wells, 3: oil, water, gas), as a surrogate
    gives them.  Injector BHP is not among a rate surrogate's outputs, so its rows are left
    out of the vector this returns; use ``rate_rows(lay)`` for the matching layout."""
    idx = {w: k for k, w in enumerate(wells)}
    v = []
    for q, w in rate_rows(lay).rows:
        if w not in idx:
            v.append(np.zeros(len(lay.times)))
            continue
        o, wa, g = (np.clip(rates[:, idx[w], c], 0, None) for c in range(3))
        s = {"WOPR": o, "WWPR": wa, "WGPR": g,
             "WWCT": wa / np.maximum(o + wa, 1e-9), "WGOR": g / np.maximum(o, 1e-9)}[q]
        v.append(np.interp(lay.times, t_src, s))
    return np.concatenate(v) if v else np.zeros(0)


def rate_rows(lay: Layout) -> Layout:
    """The layout without the injector-BHP rows (the data a rate surrogate predicts)."""
    return Layout(lay.times, [r for r in lay.rows if r[0] in PRODUCER_QUANTITIES], lay.producers, lay.injectors)
