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

import math
import struct

import numpy as np
import pytest

from resopt.ml.dt_predictor import QuantileGBM, ReportStep, feature_matrix, write_dtseq
from resopt.ml.pressure_prior import (Extrapolate, PODRidge, prior_quality, read_ecl, read_prior,
                                      write_prior)


def _ecl_record(kw, typ, arr):
    arr = np.asarray(arr)
    dt = {"INTE": ">i4", "DOUB": ">f8", "REAL": ">f4"}[typ]
    hdr = kw.ljust(8).encode() + struct.pack(">i", arr.size) + typ.encode()
    out = struct.pack(">i", 16) + hdr + struct.pack(">i", 16)
    for s in range(0, arr.size, 1000):
        b = arr[s:s + 1000].astype(dt).tobytes()
        out += struct.pack(">i", len(b)) + b + struct.pack(">i", len(b))
    return out


def test_read_ecl_multiblock(tmp_path):
    p = np.linspace(200, 300, 2500)
    f = tmp_path / "X.UNRST"
    f.write_bytes(_ecl_record("DOUBHEAD", "DOUB", [31.0, 0, 0]) + _ecl_record("PRESSURE", "REAL", p)
                  + _ecl_record("INTEHEAD", "INTE", np.arange(5)))
    recs = dict(read_ecl(f))
    assert recs["DOUBHEAD"][0] == 31.0
    assert np.allclose(recs["PRESSURE"], p, rtol=1e-6) and recs["PRESSURE"].size == 2500
    assert list(recs["INTEHEAD"]) == [0, 1, 2, 3, 4]


def test_prior_file_roundtrip(tmp_path):
    t = np.array([10.0, 20.0, 40.0])
    p = np.random.default_rng(0).random((3, 7)) * 100
    write_prior(tmp_path / "p.bin", t, p)
    t2, p2 = read_prior(tmp_path / "p.bin")
    assert np.array_equal(t, t2) and np.array_equal(p, p2)


def test_pod_ridge_beats_persistence_on_smooth_decline():
    rng = np.random.default_rng(0)
    x = np.linspace(0, 1, 300)
    series = []
    for r in range(4):
        a = 1 + 0.2 * rng.random()
        P = np.array([300 - 40 * a * (1 - math.exp(-k / 8)) * (1 + 0.5 * np.sin(3 * x)) for k in range(30)])
        series.append({"p": P})
    m = PODRidge(rank=6, alpha=1e-6).fit(series[:3])
    P = series[3]["p"]
    gains = [prior_quality(m.predict_next(P[k]), P[k + 1], P[k])["gain"] for k in range(5, 25)]
    assert np.mean(gains) > 0.5
    ex = Extrapolate().predict_next(P[9], P[10], 1, 1)
    assert prior_quality(ex, P[11], P[10])["gain"] > 0.5


def test_dt_quantile_model_and_dtseq(tmp_path):
    rng = np.random.default_rng(1)
    steps, t = [], 0.0
    for k in range(120):
        L = 15.0
        s = ReportStep(t, t + L, n_events=int(rng.integers(0, 4)), prod_rate=1e4 * (1 + rng.random()),
                       inj_rate=8e3 * rng.random())
        steps.append(s)
        t += L
    X = feature_matrix(steps)
    # synthetic truth: control events force short steps
    y = np.log(np.where(X[:, 2] > 1, 1.0, 8.0)) + 0.05 * rng.standard_normal(len(steps))
    m = QuantileGBM(tau=0.2, n=200).fit(X, y)
    yh = m.predict(X)
    assert np.mean(yh <= y + 1e-9) > 0.7  # conservative: mostly at or below the truth
    info = write_dtseq(steps, yh, tmp_path / "dt.txt")
    seq = np.loadtxt(tmp_path / "dt.txt", comments="#")
    assert info["report_steps"] == 120 and abs(seq[:, 1].sum() - 1800.0) < 1e-6


def test_fno1d_runs_if_torch():
    torch = pytest.importorskip("torch")
    from resopt.ml.dt_predictor import FNODt
    X = np.random.default_rng(0).random((64, 13))
    y = np.log(1 + 5 * X[:, 2])
    m = FNODt(epochs=50, device="cpu").fit([(X, y, np.full(64, np.inf))])
    assert m.predict(X).shape == (64,)
