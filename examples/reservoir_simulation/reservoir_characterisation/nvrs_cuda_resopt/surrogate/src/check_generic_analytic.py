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
"""Checks of the generic analytical well model (utils/deck_reader.py, utils/well_analytic_generic.py)
against the Norne model (utils/well_analytic.py, unchanged).

    python check_generic_analytic.py --cpu [DECK]
        Text only, no torch, no GPU: the deck values the generic reader finds against the constants the
        Norne model holds (per-layer SWL, end points, KRW / KRG, PERMZ multipliers, densities, the
        schedule controls, the report-step count).  Safe while a training job holds the GPU.
    python check_generic_analytic.py --gpu [DECK]
        GPU: rates of GenericAnalyticWells and AnalyticWells on the NVRS-CUDA training states and their
        R2 against the NVRS-CUDA rates; the two must agree to round-off on Norne.
    python check_generic_analytic.py --gpu OTHER.DATA --states states.npz
        A new deck: R2 against NVRS-CUDA rates (npz: perm, P, SW, SG, days, Y, wells); pass >= 0.99.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SUR = HERE.parent
SIM = SUR / "simulator_data"


def norne_constants():
    """The numbers AnalyticWells holds for Norne, read from its source text (no torch import)."""
    src = (HERE / "rate_split_check.py").read_text()
    m = re.search(r"^SWL_LAYER = (.+)$", src, re.M)
    swl = np.asarray(eval(m.group(1), {}), float)  # the literal list expression of rate_split_check
    nz = len(swl)
    mz = np.ones(nz)
    txt = (SIM / "FULLNORNE.DATA").read_text(errors="ignore")
    for mm in re.finditer(r"'PERMZ'\s+([0-9.eE+-]+)\s+1\s+46\s+1\s+112\s+(\d+)\s+(\d+)", txt):
        mz[int(mm[2]) - 1:int(mm[3])] = float(mm[1])

    def layer(base, kw):
        v = np.full(nz, base)
        for mm in re.finditer(rf"{kw}\s+([0-9.eE+-]+)\s+1\s+46\s+1\s+112\s+(\d+)\s+(\d+)",
                              (SIM / "relperm.dat").read_text()):
            v[int(mm[2]) - 1:int(mm[3])] *= float(mm[1])
        return v
    ep = {"SWL": swl, "SWCR": swl + 0.08, "SWU": np.ones(nz), "SGL": np.zeros(nz), "SGCR": np.full(nz, 0.03),
          "SGU": 1.0 - swl, "SOWCR": np.full(nz, 0.13), "SOGCR": np.full(nz, 0.07)}
    iep = dict(ep, SGCR=np.full(nz, 0.22))
    return {"ep": ep, "iep": iep, "kz": mz, "krw": layer(0.5, "KRW"), "krg": layer(0.95, "KRG"),
            "density": (859.5, 1033.0, 0.854)}


def row(name, ok, detail=""):
    print(f"  {name:<34}{'PASS' if ok else 'FAIL':<6}{detail}")
    return ok


def cpu_check(deck):
    from utils.deck_reader import DeckReader
    from utils.well_perwell import schedule_controls
    print("=" * 78)
    print(f"  generic deck reader against the Norne constants   deck {deck}")
    print("=" * 78)
    rd = DeckReader(deck)
    rep = rd.report()
    print(f"  dims {rep['dims']}   units {rep['units']}   report steps {rep['n_report']}")
    print(f"  unsupported: {rep['unsupported'] or 'none'}")
    for n in rep["notes"]:
        print(f"  note: {n}")
    print("-" * 78)
    C = norne_constants()
    good = True
    table_ends = {"sw_lo": 0.0, "sw_cr": 0.0, "sw_up": 1.0, "sg_lo": 0.0, "sg_cr": 0.0, "sg_up": 1.0,
                  "so_wcr": 0.0, "so_gcr": 0.0}  # every Norne end point is set in the deck: unused
    dr, im = rd.end_points(table_ends)
    act = np.ones(rd.dims, bool)
    for k in C["ep"]:
        for nm, have, want in ((k, dr[k], C["ep"][k]), ("I" + k, im[k], C["iep"][k])):
            per_layer_const = np.allclose(have, have[:1, :1, :], atol=0)
            err = float(np.max(np.abs(have[act].reshape(-1, have.shape[2]) - want[None, :])))
            good &= row(nm, per_layer_const and err < 1e-12, f"max |diff| {err:.1e}")
    for nm, have, want in (("PERMZ / PERMX", rd.kz_ratio, C["kz"]),
                           ("KRW", rd.kr_max("KRW", 1.0), C["krw"]), ("KRG", rd.kr_max("KRG", 1.0), C["krg"])):
        err = float(np.max(np.abs(have - want[None, None, :])))
        good &= row(nm, err < 1e-9, f"max |diff| {err:.1e}")
    good &= row("DENSITY", np.allclose(rd.density, C["density"]), f"{rd.density}")
    from utils.opm_utils import read_compdats2
    _, pr, _ = read_compdats2(str(SIM / "NORPT_NOKH.SCH"), str(SIM / "summaryShort.inc"))
    names = [p[-1] for p in pr]
    a = schedule_controls(str(rd.schedule_file), names)
    b = schedule_controls(str(SIM / "NORPT_NOKH.SCH"), names)
    good &= row("schedule controls (S, W, 4)", a.shape == b.shape and np.array_equal(a, b),
                f"{a.shape} against {b.shape}, {len(names)} producers")
    good &= row("report steps", rd.n_report == a.shape[0], f"{rd.n_report} DATES/TSTEP, {a.shape[0]} controls")
    pv = rd.props_file.read_text()
    good &= row("PROPS text has PVTO/PVTG/PVTW/SWOF/SGOF",
                all(re.search(rf"^\s*{k}\b", pv, re.M) for k in ("PVTO", "PVTG", "PVTW", "SWOF", "SGOF")))
    print("-" * 78)
    print(f"  {'ALL PASS' if good else 'SOME FAIL'}")
    return good


def gpu_check(deck, states=None):
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("GPU only: no CUDA device")
    from utils.well_analytic import AnalyticWells
    from utils.well_analytic_generic import GenericAnalyticWells
    dev = torch.device("cuda")
    if states is None:  # Norne: NVRS-CUDA training states and rates
        import gzip
        import pickle
        import scipy.io as sio
        from utils.opm_utils import read_compdats2
        _, pr, _ = read_compdats2(str(SIM / "NORPT_NOKH.SCH"), str(SIM / "summaryShort.inc"))
        wells = [p[-1] for p in pr]
        conv = sio.loadmat(SUR / "data" / "conversions.mat")
        maxP, maxK, maxT = (float(np.ravel(conv[k])[0]) for k in ("maxP", "maxK", "maxT"))
        with gzip.open(SUR / "data" / "data_train.pkl.gz", "rb") as f:
            d = pickle.load(f)
        with gzip.open(SUR / "data" / "data_train_peaceman.pkl.gz", "rb") as f:
            y = pickle.load(f)
        m = slice(0, 10)
        perm = np.asarray(d["permeability"], float)[m, 0] * maxK
        P = np.asarray(d["Pressure"], float)[m] * maxP
        SW, SG = np.asarray(d["Water_saturation"], float)[m], np.asarray(d["Gas_saturation"], float)[m]
        days = np.asarray(d["Time"], float)[0, :, 0, 0, 0] * maxT
        Y = np.asarray(y["Y"], float)[m] * np.asarray(conv["max_out_fcn"], float).reshape(1, 1, -1)
        ref = AnalyticWells(wells, dev).predict(perm, P, SW, SG, days)
    else:
        z = np.load(states, allow_pickle=True)
        perm, P, SW, SG, days, Y = (z[k] for k in ("perm", "P", "SW", "SG", "days", "Y"))
        wells = [str(w) for w in z["wells"]]
        ref = None
    gen = GenericAnalyticWells(wells, dev, deck=deck).predict(perm, P, SW, SG, days)
    print("=" * 78)
    print(f"  generic analytical model   deck {deck}   members {gen.shape[0]}   steps {gen.shape[1]}")
    print("=" * 78)
    n = len(wells)
    good = True
    for q, nm in enumerate(("WOPR", "WWPR", "WGPR")):
        g, t = gen[..., q * n:(q + 1) * n].ravel(), Y[..., q * n:(q + 1) * n].ravel()
        r2 = 1 - np.sum((g - t) ** 2) / max(np.sum((t - t.mean()) ** 2), 1e-30)
        extra = ""
        if ref is not None:
            dmax = float(np.max(np.abs(g - ref[..., q * n:(q + 1) * n].ravel())))
            extra = f"   max |generic - Norne model| {dmax:.2e} sm3/day"
            good &= dmax < 1e-6 * max(1.0, float(np.abs(t).max()))
        good &= r2 >= 0.99
        print(f"  {nm}   R2 against NVRS-CUDA {r2:.4f}{extra}")
    print(f"  {'PASS' if good else 'FAIL'}")
    return good


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("deck", nargs="?", default=str(SIM / "FULLNORNE.DATA"))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--cpu", action="store_true")
    g.add_argument("--gpu", action="store_true")
    ap.add_argument("--states", default=None)
    a = ap.parse_args()
    ok = cpu_check(a.deck) if a.cpu else gpu_check(a.deck, a.states)
    sys.exit(0 if ok else 1)
