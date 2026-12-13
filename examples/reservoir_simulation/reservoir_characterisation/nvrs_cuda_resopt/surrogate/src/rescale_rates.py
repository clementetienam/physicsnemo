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

"""Well-model rate labels Y from one scale for all 66 columns to one scale per rate type (all WOPR |
all WWPR | all WGPR, utils/array_utils.well_output_scale), in the saved ../data files, no relabelling.
Run after rescale_training_data.py; refuses when max_out_fcn is already a vector.  Backs up first.

    python rescale_rates.py --backup ../../runs/norne_wf/labelled_data_110_20261209
"""

import argparse
import gzip
import os
import pickle
import shutil

import numpy as np
import scipy.io as sio

from utils.array_utils import log_conversions, well_output_scale

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backup", required=True)
    a = ap.parse_args()
    conv_p = os.path.join(DATA, "conversions.mat")
    conv = sio.loadmat(conv_p)
    s_old = np.asarray(conv["max_out_fcn"], np.float64)
    if s_old.size > 1:
        raise SystemExit("rates already scaled per type: nothing done")
    N_pr, nl = int(np.asarray(conv["N_pr"]).ravel()[0]), int(np.asarray(conv["lenwels"]).ravel()[0])
    stage = os.path.join(a.backup, "before_rate_rescale")
    os.makedirs(stage, exist_ok=True)
    for f in ("data_train_peaceman.pkl.gz", "data_test_peaceman.pkl.gz", "conversions.mat"):
        if not os.path.exists(os.path.join(stage, f)):
            shutil.copy2(os.path.join(DATA, f), os.path.join(stage, f))
    with gzip.open(os.path.join(DATA, "data_train_peaceman.pkl.gz"), "rb") as f:
        tr = pickle.load(f)
    s_new = well_output_scale(np.asarray(tr["Y"], np.float64) * s_old, N_pr, nl)
    print("rate scale", float(s_old.ravel()[0]), "->", [float(s_new[0, k * N_pr]) for k in range(nl)], "(oil, water, gas)")
    for name in ("data_train_peaceman.pkl.gz", "data_test_peaceman.pkl.gz"):
        p = os.path.join(DATA, name)
        with gzip.open(p, "rb") as f:
            d = pickle.load(f)
        raw = np.asarray(d["Y"], np.float64) * s_old
        Y = (raw / s_new).astype(np.float32)
        err = np.abs(Y.astype(np.float64) * s_new - raw).max() / max(np.abs(raw).max(), 1e-12)
        assert err < 1e-5, (name, err)
        d["Y"] = Y
        with gzip.open(p + ".tmp", "wb") as f:
            pickle.dump(d, f, protocol=4)
        os.replace(p + ".tmp", p)
        print(f"{name}: Y {Y.shape}, block maxima", [round(float(Y[..., k * N_pr:(k + 1) * N_pr].max()), 4) for k in range(nl)],
              f"round trip {err:.1e}")
    conv = {k: v for k, v in conv.items() if not k.startswith("__")}
    conv["max_out_fcn"] = s_new
    conv["min_out_fcn"] = np.zeros_like(s_new)
    conv["scaling_version"] = np.array(["2026-12-10 maxP fixed, well inputs per quantity, rates per type"])
    sio.savemat(conv_p, conv)
    log_conversions(conv_p)


if __name__ == "__main__":
    main()
