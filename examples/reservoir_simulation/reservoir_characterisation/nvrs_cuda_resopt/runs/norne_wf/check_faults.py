# SPDX-FileCopyrightText: Copyright (c) 2024 - 2027 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Author: Clement Etienam
"""Range of the fault multipliers in every file a history match writes: python runs/norne_wf/check_faults.py [results folder]"""
import gzip
import pickle
import sys
from pathlib import Path

import joblib
import numpy as np

H = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "surrogate" / "RESULTS" / "HM_RESULTS"


def show(name, x):
    x = np.asarray(x, float).ravel()
    print(f"  {name:<44} {x.min():>12.4g} {x.max():>10.4g} {int((x < 0).sum()):>9}")


print(f"{H}\n  {'file':<44} {'lowest':>12} {'highest':>10} {'negative':>9}")
for f in sorted(H.glob("*/*RESERVOIR_MODEL.pkl.gz")):
    with gzip.open(f) as fh:
        d = pickle.load(fh)
    if "FAULT" in d:
        show(str(f.relative_to(H).parent), d["FAULT"])
f = H / "POSTERIOR_ENSEMBLE" / "posterior_ensemble.npz"
if f.exists():
    with np.load(f) as z:
        if "FAULT" in z.files:
            show("posterior ensemble", z["FAULT"])
f = H / "HM_MODELS.joblib"
if f.exists():
    for k, d in joblib.load(f).items():
        if isinstance(d, dict) and "FAULT" in d:
            show("HM_MODELS: " + k, d["FAULT"])
for f in sorted((H / "COMPETITION" / "NVRS").glob("*/multflt.dat")):
    v = [ln.split() for ln in f.read_text().splitlines() if not ln.strip().startswith(("--", "/"))]
    v = [float(t[1].rstrip("/")) for t in v if len(t) > 1]                     # NAME value /
    if v:
        show("simulator deck: " + f.parent.name, v)
