#!/usr/bin/env python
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
"""Surrogate prediction at any time of the Norne schedule, compared with NVRS-CUDA.

    python predict_any_time.py --member 9 --days 500 1200 3000
    python predict_any_time.py --member 105 --steps 37 150
    python predict_any_time.py --member 9 --days 800 --rerun        (run the member again)

Or from Python:  from predict_any_time import predict_any_time
                 res = predict_any_time(9, [500, 1200], unit="days")

For a member it runs, once, the surrogate over every report step of the deck exactly as the
all-steps comparison does (state networks between the trained steps, states and rates filled in
between, the HYBRID well model, the open/shut flag) and one NVRS-CUDA run of the same member;
both are kept under surrogate/RESULTS/COMPARE_SAVED/anytime_m<member>.  NVRS-CUDA writes its
output at the report steps, so a time in days is taken at the nearest report step.

For each time it reports, per producer, the oil, water and gas rates of the surrogate and of
NVRS-CUDA, and the R2 of pressure and of the water, oil and gas saturation fields (active cells).
Written next to the run: anytime_<member>.csv and anytime_<member>_step<k>.png.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
R = H.parents[1]
SUR = R / "surrogate"
sys.path.insert(0, str(SUR / "src"))
sys.path.insert(0, str(R))
from compare.sequential import report as _rep  # noqa: E402  shared log style

QUANT = ("WOPR", "WWPR", "WGPR")
FIELDS = (("pressure", "Pressure"), ("water", "Water saturation"), ("oil", "Oil saturation"),
          ("gas", "Gas saturation"))
OV = ["custom.fno_type=PINO", "custom.ntrain=110", "custom.interest=No", "custom.enter=No",
      "custom.file_response=no", "custom.reset_models=No", "custom.model_Distributed=2"]


def _report_days():
    from resopt.ml.dt_predictor import schedule_steps
    return np.array([s.t1 for s in schedule_steps(SUR / "simulator_data" / "FULLNORNE.DATA")], float)


def _run_member(member: int, dst: Path):
    """The 247-step surrogate and NVRS-CUDA run of one member, filed under dst."""
    env = dict(os.environ, NORNE_INFER_MEMBER=str(member), NORNE_ALL_STEPS="1", MPLBACKEND="Agg",
               CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "1"),
               NVRS_GPU="1", PYTHONUNBUFFERED="1", NORNE_VAL_FRAC=os.environ.get("NORNE_VAL_FRAC", "0.0909091"),
               RESOPT_NVRS_HOME=os.environ.get("RESOPT_NVRS_HOME", "/root/nvrs_build"),
               NORNE_WELL_HEAD_LAYOUT=os.environ.get("NORNE_WELL_HEAD_LAYOUT", "fixed"),
               MLFLOW_ALLOW_FILE_STORE="true")
    log = H / f"inference_anytime_m{member}.log"
    print(f"  running the surrogate and NVRS-CUDA on member {member} over every report step "
          f"(log: {log.name})", flush=True)
    with open(log, "w") as f:
        rc = subprocess.run([sys.executable, "inference.py", *OV], cwd=SUR / "src", env=env,
                            stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise RuntimeError(f"inference.py failed (exit {rc}), see {log}")
    src = sorted((SUR / "RESULTS" / "FORWARD_RESULTS" / "RESULTS" / "COMPARE_RESULTS" / "PINO")
                 .glob("ALL_STEPS_*/RESULTS/COMPARE_RESULTS"))
    if not src:
        raise RuntimeError("the all-steps results were not found after the run")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src[-1], dst)


def _rates(xlsx: Path):
    raw = pd.read_excel(xlsx, header=None)
    names = [str(x) for x in raw.iloc[1, 1:23]]
    a = raw.iloc[2:, 1:67].to_numpy(float)
    return names, a[~np.isnan(a).all(1)]


def _r2(y, p):
    y, p = np.asarray(y, float).ravel(), np.asarray(p, float).ravel()
    ss = ((y - y.mean()) ** 2).sum()
    return float("nan") if ss <= 0 else 100.0 * (1.0 - ((y - p) ** 2).sum() / ss)


def predict_any_time(member: int, times, unit: str = "days", rerun: bool = False, plot: bool = True):
    """Surrogate against NVRS-CUDA at the given times (days, or 1-based report steps with
    unit="step").  Returns {"steps": [...], "rates": DataFrame, "fields": DataFrame}."""
    dst = SUR / "RESULTS" / "COMPARE_SAVED" / f"anytime_m{int(member)}"
    if rerun or not (dst / "PINO" / "PEACEMANN_HYBRID" / "PhysicsNeMo.xlsx").exists():
        _run_member(int(member), dst)
    hy = dst / "PINO" / "PEACEMANN_HYBRID"
    names, sur = _rates(hy / "PhysicsNeMo.xlsx")
    _, ref = _rates(hy / "NVRS-CUDA.xlsx")
    days = _report_days()[: len(sur)]
    times = np.atleast_1d(np.asarray(times, float))
    steps = (np.clip(times.astype(int), 1, len(days)) if unit.startswith("step")
             else np.abs(days[None, :] - times[:, None]).argmin(1) + 1)
    n = len(names)
    rows, frows = [], []
    for t_in, k in zip(times, steps):
        i = int(k) - 1
        _rep.section(f"Member {member}: report step {k}, day {days[i]:.0f}"
                     + ("" if unit.startswith("step") else f" (asked: day {t_in:g})"))
        tab = []
        for j, w in enumerate(names):
            r = [w]
            for q in range(3):
                r += [float(ref[i, q * n + j]), float(sur[i, q * n + j])]
                rows.append({"member": member, "step": int(k), "day": float(days[i]), "well": w,
                             "rate": QUANT[q], "nvrs_cuda": float(ref[i, q * n + j]),
                             "surrogate": float(sur[i, q * n + j])})
            tab.append(r)
        _rep.table(["well", "oil NVRS", "oil surr.", "water NVRS", "water surr.", "gas NVRS", "gas surr."],
                   tab, nd=1)
        f = hy / f"fields_step{i}.npz"
        if f.exists():
            z = np.load(f)
            act = z["active"].astype(bool)
            fr = []
            for key, label in FIELDS:
                v = _r2(z[f"{key}_ref"][act].astype(float), z[f"{key}_cmp"][act].astype(float))
                fr.append([label, v])
                frows.append({"member": member, "step": int(k), "day": float(days[i]), "field": label, "r2_pct": v})
            print()
            _rep.table(["field", "R2 (%)"], fr)
        if plot:
            _plot(member, int(k), days[i], names, ref[i], sur[i], dst)
    rates = pd.DataFrame(rows)
    fields = pd.DataFrame(frows)
    out = dst / f"anytime_{member}.csv"
    rates.to_csv(out, index=False)
    print(f"\n  written: {out.relative_to(R)}")
    return {"steps": [int(s) for s in steps], "rates": rates, "fields": fields}


def _plot(member, k, day, names, ref, sur, dst):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(names)
    x = np.arange(n)
    fig, axs = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    for q, (ax, lab) in enumerate(zip(axs, ("Oil rate", "Water rate", "Gas rate"))):
        ax.bar(x - 0.2, ref[q * n:(q + 1) * n], 0.4, color="#c0392b", label="NVRS-CUDA (truth)")
        ax.bar(x + 0.2, sur[q * n:(q + 1) * n], 0.4, color="#1f6fa8", label="PhysicsNeMo (surrogate)")
        ax.set_ylabel(f"{lab} (sm3/day)", fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    axs[-1].set_xticks(x)
    axs[-1].set_xticklabels(names, rotation=45, ha="right")
    fig.suptitle(f"Member {member}: report step {k}, day {day:.0f}", fontweight="bold")
    fig.tight_layout()
    fig.savefig(dst / f"anytime_{member}_step{k}.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--member", type=int, required=True, help="member (0-99 training, 100-109 held out)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--days", type=float, nargs="+", help="times in days (nearest report step)")
    g.add_argument("--steps", type=int, nargs="+", help="1-based report steps")
    ap.add_argument("--rerun", action="store_true", help="run the member again")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()
    _rep.quiet()
    res = predict_any_time(a.member, a.days if a.days else a.steps, "days" if a.days else "step",
                           rerun=a.rerun, plot=not a.no_plot)
    print(json.dumps({"steps": res["steps"]}))


if __name__ == "__main__":
    main()
