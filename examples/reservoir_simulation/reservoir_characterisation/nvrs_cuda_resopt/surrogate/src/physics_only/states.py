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
"""Reads finished NVRS-CUDA runs, only to score a forecast.  Never opened by the training itself."""
import glob
import os
import struct

import numpy as np

QUANTITIES = ("WOPR", "WWPR", "WGPR")
TO_M3 = (0.158987294928, 0.158987294928, 28.316846592)  # stb and Mscf to m3


def r2(a, b):
    return float(1 - ((a - b) ** 2).sum() / ((b - b.mean()) ** 2).sum())


def records(path):
    """the records of one binary output file, as (keyword, values)"""
    kinds = {"INTE": (4, ">i4"), "REAL": (4, ">f4"), "DOUB": (8, ">f8"), "CHAR": (8, None), "LOGI": (4, ">i4")}
    d = np.memmap(path, dtype=np.uint8, mode="r")
    i = 0
    while i < d.size:
        key, n, kind = d[i + 4:i + 12].tobytes().decode().strip(), struct.unpack(">i", d[i + 12:i + 16])[0], d[i + 16:i + 20].tobytes().decode()
        i += 24
        size, fmt = kinds.get(kind, (0, None))
        parts, got = [], 0
        while got < n * size:
            m = struct.unpack(">i", d[i:i + 4].tobytes())[0]
            parts.append((i + 4, m))
            got += m
            i += 8 + m
        yield key, lambda parts=parts, fmt=fmt: _values(d, parts, fmt)


def _values(d, parts, fmt):
    b = b"".join(d[a:a + m].tobytes() for a, m in parts)
    return np.frombuffer(b, fmt) if fmt else [b[j:j + 8].decode().strip() for j in range(0, len(b), 8)]


def folder(i):
    return os.path.join(os.environ["EQ_TRUTH"], f"Realisation{i}")


def run_file(i, kind):
    f = sorted(glob.glob(os.path.join(folder(i), "*." + kind)))
    return f[0] if f else None


def read(i):
    """pressure (bar), water and gas saturation of all report steps, or None without a run"""
    f = run_file(i, "UNRST")
    if f is None:
        return None
    out = {"PRESSURE": [], "SWAT": [], "SGAS": []}
    for key, values in records(f):
        if key in out:
            out[key].append(values().astype("f4"))
    p, w, g = (np.stack(v) for v in out.values())
    return p / 14.503774, w, g


def score(name, forecast, steps):
    """prints and returns the R2 of pressure, water, gas and oil saturation over the given report steps"""
    t = read(int(name[1:]))
    if t is None:
        print(f"  Rock {int(name[1:])}: not scored, no NVRS-CUDA run in {folder(int(name[1:]))}", flush=True)
        return None
    t = [v[steps] for v in t]
    f = [*forecast, 1 - forecast[1] - forecast[2]]
    t.append(1 - t[1] - t[2])
    o = [r2(a, b) for a, b in zip(f, t)]
    print(f"  Rock {int(name[1:])}: R2 pressure {o[0]:.3f}, water {o[1]:.3f}, gas {o[2]:.3f}, oil {o[3]:.3f}; mean pressure error {np.abs(f[0] - t[0]).mean():.1f} bar", flush=True)
    return o


def rates(i, days):
    """oil, water and gas rate of every producer (m3/day) at the given days, or None"""
    f = run_file(i, "UNSMRY")
    if f is None:
        return None
    f = f[:-len("UNSMRY")]
    head = {k: v() for k, v in records(f + "SMSPEC")}
    table = np.array([v() for k, v in records(f + "UNSMRY") if k == "PARAMS"])
    keys, wells = head["KEYWORDS"], head.get("WGNAMES", head.get("NAMES"))
    at = np.abs(table[:, keys.index("TIME")][:, None] - days[None]).argmin(0)
    where = {(k, w): j for j, (k, w) in enumerate(zip(keys, wells))}
    producers = sorted({w for k, w in where if k == "WOPR"})
    return producers, np.stack([np.stack([table[at, where[q, w]] * u if (q, w) in where else np.zeros(len(days)) for w in producers], 1)
                                for q, u in zip(QUANTITIES, TO_M3)])
