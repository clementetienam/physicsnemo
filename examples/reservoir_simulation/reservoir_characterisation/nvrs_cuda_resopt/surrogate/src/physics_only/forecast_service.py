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
"""Label-free forecasts on request, for compare, history matching and well placement.

Started once by client.py; compiles and loads once, then answers one request per line:
    in   {"folders": [rock folder, ...], "batch": 10, "keep": [report steps, from 1], "last": 200, "out": "file.npz"}
    out  {"seconds": 12.3}   or   {"error": "..."}
The file holds `rates` (rock, oil/water/gas, report step, well; sm3/day) with `wells`, `days`, and for the steps in
`keep` the fields `p` (bar), `sw`, `sg` as (rock, step, nx, ny, nz), layers from the top of the deck."""
import json
import os
import sys
import time

OUT = os.dup(1)          # answers only; everything the modules print goes to the log (stderr)
os.dup2(2, 1)
os.environ.pop("OUT", None)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from forecast_equations import NX, NY, NZ, days, walk  # noqa: E402
from rates import well_rates  # noqa: E402


def answer(d):
    os.write(OUT, (json.dumps(d) + "\n").encode())


def serve(q):
    folders, keep, n = q["folders"], [int(v) for v in q.get("keep") or []], max(1, int(q.get("batch", 10)))
    fields = {k: np.zeros((len(folders), len(keep), NX * NY * NZ), np.float32) for k in ("p", "sw", "sg")} if keep else {}
    rates, wells = [], []
    span = {"last": int(q["last"])} if q.get("last") else {}      # stop after this report step; the rates after it stay zero
    for lo in range(0, len(folders), n):
        part = folders[lo:lo + n]
        R, P, rows, _ = walk(part, keep=keep, **span)
        for m, f in enumerate(part):
            w, g = well_rates(f, {"days": days, "rows": rows}, m)
            wells.append(w)
            rates.append(g[:, 1:].astype(np.float32))
            s = slice(int(R.off[m]), int(R.off[m + 1]))
            cells = np.asarray(R.idx[s].cpu() if torch.is_tensor(R.idx) else R.idx[s]) - m * NX * NY * NZ
            k, i, j = cells // (NX * NY), cells % (NX * NY) // NY, cells % NY
            for a, name in enumerate(fields):
                fields[name][lo + m][:, (i * NY + j) * NZ + k] = np.stack([x[a][s].cpu().numpy() for x in P])
        del R, P
        torch.cuda.empty_cache()
    names = list(dict.fromkeys(w for ws in wells for w in ws))       # a rock without one of these wells has zeros for it
    full = np.zeros((len(folders), *rates[0].shape[:2], len(names)), np.float32)
    for m, (ws, g) in enumerate(zip(wells, rates)):
        full[m][:, :, [names.index(w) for w in ws]] = g
    np.savez(q["out"], rates=full, wells=np.array(names), days=np.asarray(days)[1:],
             **{k: v.reshape(len(folders), len(keep), NX, NY, NZ) for k, v in fields.items()})


answer({"ready": True})
for line in sys.stdin:
    if not line.strip():
        continue
    t = time.time()
    try:
        serve(json.loads(line))
        answer({"seconds": round(time.time() - t, 2)})
    except Exception as ex:  # one bad request must not end the service
        answer({"error": f"{type(ex).__name__}: {ex}"})
