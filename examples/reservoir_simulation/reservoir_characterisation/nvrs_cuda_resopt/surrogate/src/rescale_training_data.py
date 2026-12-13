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

"""Apply the Norne scaling rules (utils/array_utils.py, 2026-12-10) to labelled data already saved
in ../data, so a retrain needs no relabelling:

  * data_train / data_test .pkl.gz: Pressure and Pini rescaled from p / maxP_old to p / maxP_new
    (NORNE_MAXP_BAR, default 600 bar), clipped at 1;
  * data_train / data_test _peaceman.pkl.gz: the well-model inputs X from one scalar scale to one
    scale per quantity (perm | pressure | So | Sg | Sw | time);
  * conversions.mat: maxP, min/max_inn_fcn updated to match.

The originals are copied to --backup first; a second run refuses (conversions.mat records
"scaling_version").  Checks: X unscaled is unchanged (to 1e-5 relative), pressure in bar is unchanged
below maxP_new.

    python rescale_training_data.py --backup ../../runs/norne_wf/labelled_data_110_20261209
"""

from __future__ import annotations

import argparse
import gzip
import os
import pickle
import shutil

import numpy as np
import scipy.io as sio

from utils.array_utils import norne_maxp_bar, well_input_scale

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
FILES = ["data_train.pkl.gz", "data_test.pkl.gz", "data_train_peaceman.pkl.gz", "data_test_peaceman.pkl.gz",
         "conversions.mat"]


def load(p):
    with gzip.open(p, "rb") as f:
        return pickle.load(f)


def save(obj, p):
    tmp = p + ".tmp"
    with gzip.open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=4)
    os.replace(tmp, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backup", required=True)
    a = ap.parse_args()
    conv_p = os.path.join(DATA, "conversions.mat")
    conv = sio.loadmat(conv_p)
    if "scaling_version" in conv:
        raise SystemExit(f"already rescaled (scaling_version {conv['scaling_version']}): nothing done")
    os.makedirs(a.backup, exist_ok=True)
    for f in FILES:
        src, dst = os.path.join(DATA, f), os.path.join(a.backup, f)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
            print(f"backed up {f}")
    maxP_old = float(np.asarray(conv["maxP"]).ravel()[0])
    maxP_new = norne_maxp_bar()
    s_old = np.asarray(conv["max_inn_fcn"], np.float64)
    N_pr = int(np.asarray(conv["N_pr"]).ravel()[0])
    print(f"maxP {maxP_old:.2f} -> {maxP_new:.1f} bar; max_inn_fcn {s_old.ravel()} -> per quantity, N_pr {N_pr}")

    # well-model inputs: one scale vector from the training rows, the same for train and test
    pt = load(os.path.join(DATA, "data_train_peaceman.pkl.gz"))
    raw_tr = np.asarray(pt["X"], np.float64) * s_old
    s_new = well_input_scale(raw_tr, N_pr)
    print("new per-quantity scale (perm, p, So, Sg, Sw, t):",
          [round(float(s_new[0, i]), 4) for i in (0, N_pr, N_pr + 1, 2 * N_pr + 1, 3 * N_pr + 1, 4 * N_pr + 1)])
    for f in ("data_train_peaceman.pkl.gz", "data_test_peaceman.pkl.gz"):
        p = os.path.join(DATA, f)
        d = pt if f.startswith("data_train") else load(p)
        raw = np.asarray(d["X"], np.float64) * s_old
        X = (raw / s_new).astype(np.float32)
        back = X.astype(np.float64) * s_new
        err = np.abs(back - raw).max() / max(np.abs(raw).max(), 1e-12)
        assert err < 1e-5, (f, err)
        blk = [float(X[..., sl].max()) for sl in (slice(0, N_pr), slice(N_pr + 1, 2 * N_pr + 1))]
        d["X"] = X
        save(d, p)
        print(f"{f}: X {X.shape} rescaled (round-trip rel err {err:.1e}); perm block max {blk[0]:.3f}, So block max {blk[1]:.3f}")

    # pressure and Pini
    for f in ("data_train.pkl.gz", "data_test.pkl.gz"):
        p = os.path.join(DATA, f)
        d = load(p)
        for k in ("Pressure", "Pini"):
            old = np.asarray(d[k], np.float32)
            bar = old.astype(np.float64) * maxP_old
            new = np.clip(bar / maxP_new, 0.0, 1.0).astype(np.float32)
            ok = bar < maxP_new
            err = np.abs(new[ok].astype(np.float64) * maxP_new - bar[ok]).max()
            assert err < 0.05, (f, k, err)  # bar, float32 round trip
            act = bar > 0
            print(f"{f} {k}: scaled range {new[act].min():.3f}..{new[act].max():.3f} "
                  f"(was {old[act].min():.3f}..{old[act].max():.3f}); {int((bar > maxP_new).sum())} values clipped at "
                  f"{maxP_new:.0f} bar; round trip {err:.3f} bar")
            d[k] = new
        save(d, p)

    conv["maxP"] = np.array([[maxP_new]])
    conv["max_inn_fcn"] = s_new
    conv["min_inn_fcn"] = np.zeros_like(s_new)
    conv["scaling_version"] = np.array(["2026-12-10 maxP fixed, well inputs per quantity"])
    sio.savemat(conv_p, {k: v for k, v in conv.items() if not k.startswith("__")})
    ref = os.path.join(DATA, "initial_state_ref.pkl.gz")
    if os.path.exists(ref):
        os.remove(ref)  # rebuilt from the rescaled data_train on first use
    from utils.array_utils import log_conversions
    log_conversions(conv_p)
    print("conversions.mat updated; done")


if __name__ == "__main__":
    main()
