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
"""The history-matching data from the true Norne model, at the report steps the surrogate trains on.

One NVRS-CUDA run of surrogate/simulator_data as it is (the Norne permx.dat, porosity.dat and
multflt.dat), by scripts/run_nvrs.sh exactly as labelling runs a member, in surrogate/TRUE_MODEL_NVRS.
WOPR, WWPR and WGPR of the 22 producers are read from its summary at rows steppi_indices - 1 (as
the training labels are read) and written into simulator_data/Flow.xlsx in the layout historydata()
reads; the previous Flow.xlsx is kept as Flow_before_<date>.xlsx.

    python runs/norne_wf/make_true_data.py          # WSL, physicsnemo venv, RESOPT_NVRS_HOME set
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

SUR = Path(__file__).resolve().parents[2] / "surrogate"
sys.path.insert(0, str(SUR / "src"))
from utils.array_utils import find_first_numeric_row  # noqa: E402
from utils.ecl_binary import EclBinaryParser  # noqa: E402
from compare.sequential import report as _rep  # noqa: E402  shared log style


def main():
    sd = SUR / "simulator_data"
    run = SUR / "TRUE_MODEL_NVRS"
    si = np.ravel(sio.loadmat(SUR / "data" / "conversions.mat")["steppi_indices"]).astype(int)
    # NORNE_TRUE_REUSE=1: the true-model NVRS run is already there (all 247 report steps); read it
    # again at the trained report steps instead of running NVRS-CUDA again
    _rep.section("True data: NVRS-CUDA run of the true Norne model")
    if os.environ.get("NORNE_TRUE_REUSE", "0") == "1" and (run / "FULLNORNE.UNSMRY").exists():
        # print(f"true Norne model: reusing the NVRS-CUDA run in {run}, report steps {si.tolist()}")
        # print(f"  reusing the NVRS-CUDA run in {run.name}")
        _rep.table(["item", "value"], [["NVRS-CUDA run", "reused (already there)"], ["run folder", run.name]])
    else:
        if run.exists():
            shutil.rmtree(run)
        shutil.copytree(sd, run)
        gpu = os.environ.get("NVRS_GPU", "1")
        t0 = time.time()
        r = subprocess.run(["bash", str(SUR / "scripts" / "run_nvrs.sh"), "FULLNORNE.DATA", gpu], cwd=run)
        # print(f"NVRS-CUDA, true Norne model: exit {r.returncode}, {time.time() - t0:.0f} s")
        # print(f"  NVRS-CUDA: exit {r.returncode}, {time.time() - t0:.0f} s")
        _rep.table(["item", "value"], [["NVRS-CUDA run", "new"], ["run folder", run.name],
                                       ["exit code", str(r.returncode)], ["time", f"{time.time() - t0:.0f} s"]])
        if r.returncode != 0:
            sys.exit(r.returncode)
    raw = pd.read_excel(sd / "Flow.xlsx", header=None)          # the layout historydata() reads
    names = [str(x) for x in raw.iloc[1, 1:23]]
    os.chdir(run)
    vec = EclBinaryParser("FULLNORNE").read_vectors()
    blocks, blocks_all = [], []
    for q in ("WOPR", "WWPR", "WGPR"):
        v = vec[q][names]
        a = v.iloc[find_first_numeric_row(v):].to_numpy(copy=True).astype(float)
        # print(f"{q}: {a.shape[0]} summary rows; taking rows {(si - 1).tolist()}")
        n_rows = a.shape[0]
        a_all = a.copy()
        a_all[a_all <= 0] = 0
        blocks_all.append(a_all)
        a = a[si - 1, :]
        a[a <= 0] = 0
        blocks.append(a)
    new = np.hstack(blocks)                                       # (10, 66): WOPR | WWPR | WGPR
    t = vec["TIME"]
    days = t.iloc[find_first_numeric_row(t):].to_numpy(copy=True).astype(float).ravel()[si - 1]
    out = raw.copy()
    out.iloc[2:, 1:67] = np.nan
    out.iloc[2:2 + len(si), 1:67] = new
    for c in range(1, 67):  # the units NVRS writes (Norne is METRIC)
        if isinstance(out.iloc[0, c], str):
            out.iloc[0, c] = out.iloc[0, c].replace("(bbl/day)", "(sm3/day)").replace("bbl/day", "sm3/day")
    keep = sd / f"Flow_before_{time.strftime('%Y%m%d_%H%M')}.xlsx"
    shutil.copy2(sd / "Flow.xlsx", keep)
    out.to_excel(sd / "Flow.xlsx", header=False, index=False)
    # print(f"report steps {si.tolist()} = days {np.round(days, 1).tolist()}")
    # print(f"non-zero: WOPR {(blocks[0] > 1e-4).sum()}, WWPR {(blocks[1] > 1e-4).sum()}, "
    #       f"WGPR {(blocks[2] > 1e-4).sum()} of 220 each; wrote {sd / 'Flow.xlsx'} (old kept as {keep.name})")
    # print(f"  {len(si)} of {n_rows} report steps taken, the trained ones")
    _rep.section("Truth for the 10-step comparison (Flow.xlsx): the trained report steps")
    # print(f"  {len(si)} of {n_rows} report steps, the ones the surrogate was trained on\n")
    _rep.table(["item", "value"], [
        ["report steps", f"{len(si)} of {n_rows} (the ones the surrogate was trained on)"],
        ["written", f"simulator_data/{(sd / 'Flow.xlsx').name}"],
        ["previous copy", keep.name],
    ])
    _rep.table(["report step", "day"], [[int(k), float(d)] for k, d in zip(si, days)], nd=0)
    n = blocks[0].size
    _rep.table(["rate", "non-zero values", "of"],
               [[q, int((b > 1e-4).sum()), int(n)] for q, b in zip(("WOPR", "WWPR", "WGPR"), blocks)])
    # print(f"\n  written: simulator_data/{(sd / 'Flow.xlsx').name} (previous copy: {keep.name})")
    # every report step (HM with NORNE_HM_ALL_STEPS=1): the same layout, one row per report step
    full = np.hstack(blocks_all)                                  # (n_steps, 66)
    alls = pd.DataFrame(np.full((2 + full.shape[0], 67), np.nan, dtype=object))
    alls.iloc[0:2, :] = out.iloc[0:2, :67].to_numpy()
    alls.iloc[2:, 0] = np.arange(1, full.shape[0] + 1)
    alls.iloc[2:, 1:67] = full
    alls.to_excel(sd / "Flow_allsteps.xlsx", header=False, index=False)
    # print(f"  written: simulator_data/Flow_allsteps.xlsx ({full.shape[0]} report steps)")
    _na = os.environ.get("NORNE_HM_ASSIM_STEPS", "").strip()
    _na = min(int(_na), full.shape[0]) if _na else full.shape[0]
    _rep.section("Truth for history matching (Flow_allsteps.xlsx): every report step")
    _rep.table(["item", "value"], [
        ["report steps", f"{full.shape[0]}"],
        ["assimilated (in D)", f"steps 1 to {_na}"],
        ["forecast only", (f"steps {_na + 1} to {full.shape[0]}" if _na < full.shape[0] else "none")],
        ["used by the HM", ("yes, NORNE_HM_ALL_STEPS=1" if os.environ.get("NORNE_HM_ALL_STEPS") == "1" else "no, the 10-step file is")],
        ["written", "simulator_data/Flow_allsteps.xlsx"],
    ])
    _rep.table(["rate", "non-zero values", "of"],
               [[q, int((full[:, k * 22:(k + 1) * 22] > 1e-4).sum()), int(full.shape[0] * 22)]
                for k, q in enumerate(("WOPR", "WWPR", "WGPR"))])
    # print(f"\n  written: simulator_data/Flow_allsteps.xlsx ({full.shape[0]} report steps)")
    print("-" * 78)


if __name__ == "__main__":
    main()
