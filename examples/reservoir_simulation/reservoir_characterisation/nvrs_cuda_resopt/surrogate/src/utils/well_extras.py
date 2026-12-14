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
"""Extra inputs of the per-well 1-D FNO well head (2026-12-14).

The well-model rows X are (T, 4 n + 2): perm per well, field-mean pressure, So, Sg, Sw per well,
time.  A head shared by every well cannot tell one well from another with those alone: it sees
the field-mean pressure, not the pressure at the well, and nothing of the well's control.  The
per-well head therefore also reads, per well and step,

    pressure at the well's completion cells / maxP      (the states, as So / Sg / Sw)
    open flag                                           (deck SCHEDULE)
    scheduled ORAT, WRAT, GRAT / their history maximum  (deck WCONHIST, the simulator's controls)

appended as 5 n columns: X becomes (T, 9 n + 2).  Only the per-well head reads them; every other
well model (CCR, LSTM, analytical) keeps the 4 n + 2 columns.

Training, inference, the history match, placement and the well-model comparison all build them
here, so the head sees the same inputs everywhere.  NORNE_WELL_EXTRAS=0 turns them off (the old
4 n + 2 head).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

N_EXTRA = 5
SUR = Path(__file__).resolve().parents[2]
DECK = SUR / "simulator_data" / "FULLNORNE.DATA"
_CONV = {}
_CTRL = {}


def extras_on():
    """True when the per-well head reads the extra columns."""
    if os.environ.get("NORNE_WELL_EXTRAS", "1").strip() == "0":
        return False
    from utils.model_utils import well_head_layout
    return well_head_layout() == "perwell"


def _conv():
    if not _CONV:
        import scipy.io as sio
        m = sio.loadmat(str(SUR / "data" / "conversions.mat"))
        _CONV["maxP"] = float(np.ravel(m["maxP"])[0])
        _CONV["steps"] = np.ravel(m["steppi_indices"]).astype(int)
    return _CONV


def max_p():
    """Pressure scale of the well-cell pressure column (bar): conversions.mat maxP, as the states."""
    return _conv()["maxP"]


def trained_steps():
    """1-based report steps the surrogate is trained on (conversions.mat steppi_indices)."""
    return _conv()["steps"]


def steps_of_days(days, deck=None):
    """1-based deck report step of each day."""
    from utils.well_open_mask import steps_from_days
    return steps_from_days(str(deck or DECK), days)


def controls(steps, producers, deck=None):
    """(T, 4 n): open flag | ORAT | WRAT | GRAT of every producer at the 1-based report steps,
    the rates over their maximum over the whole history (all producers, all steps) of the deck
    the model was trained on, so the scale never moves with the run."""
    from utils.well_open_mask import history_rates, schedule_open
    deck = str(deck or DECK)
    key = (str(Path(deck).resolve()), tuple(producers))
    if key not in _CTRL:
        op = np.asarray(schedule_open(deck, list(producers))[0], np.float64)   # (S, n)
        hr = np.asarray(history_rates(deck, list(producers)), np.float64)     # (S, 3 n)
        n = len(producers)
        ref = np.asarray(history_rates(str(DECK), list(producers)), np.float64) if deck != str(DECK) else hr
        sc = np.array([max(ref[:, q * n:(q + 1) * n].max(), 1e-12) for q in range(3)])
        rates = np.concatenate([hr[:, q * n:(q + 1) * n] / sc[q] for q in range(3)], 1)
        _CTRL[key] = np.concatenate([op, np.clip(rates, 0, None)], 1)
    tab = _CTRL[key]
    idx = np.clip(np.asarray(steps, int).ravel() - 1, 0, tab.shape[0] - 1)
    return tab[idx]


def well_pressure(p, well_indices, dyna=None):
    """(T, n) mean pressure over each well's completion cells / maxP.  p: (T, ...) in bar, in the
    layout the caller passes to get_dyna for So / Sg / Sw; dyna: that caller's get_dyna."""
    if dyna is None:
        from compare.sequential.misc_forward_enact import get_dyna as dyna
    T = np.asarray(p).shape[0]
    return np.asarray(dyna(T, well_indices, p), np.float64) / max_p()


def extend(X, p_well, ctrl):
    """X (T, 4 n + 2) scaled rows + p_well (T, n) + ctrl (T, 4 n) -> (T, 9 n + 2)."""
    return np.hstack([np.asarray(X, np.float64), np.asarray(p_well, np.float64), np.asarray(ctrl, np.float64)])


def base(X, n_pr):
    """The 4 n + 2 columns every other well model reads (X (..., C) with C = 4 n + 2 or 9 n + 2)."""
    return X[..., :4 * n_pr + 2]


# ── training data: the NVRS well-cell pressure of every training member, cached ──────────────
def nvrs_well_pressure(well_indices, data="data_train.pkl.gz"):
    """(N, steppi, n) NVRS well-cell pressure / maxP of the members of data/<data>, cached in
    data/well_pressure_<data>.npz and rebuilt when the data file is newer."""
    src = SUR / "data" / data
    cache = SUR / "data" / f"well_pressure_{data.split('.')[0]}.npz"
    names = list(well_indices)
    if cache.exists() and cache.stat().st_mtime >= src.stat().st_mtime:
        z = np.load(cache, allow_pickle=True)
        if list(z["wells"]) == names:
            return z["pw"]
    import gzip
    import pickle
    with gzip.open(src, "rb") as f:
        d = pickle.load(f)
    P = np.asarray(d["Pressure"], np.float64) * max_p()      # (N, T, nx, ny, nz) bar
    del d
    pw = np.stack([well_pressure(P[m], well_indices) for m in range(P.shape[0])])
    np.savez(cache, pw=pw, wells=np.array(names, dtype=object))
    return pw


def wells():
    """(well_indices, producer names) in the column order of the well-model rows (the order
    data_train_peaceman X was built in: runs/norne_wf/compare_well_models.py checks it)."""
    from omegaconf import OmegaConf
    from compare.sequential.misc_forward_enact import process_data
    from compare.sequential.misc_gather import read_compdats
    from utils.opm_utils import read_compdats2
    src = SUR / "src"
    cfg = OmegaConf.load(src / "conf" / "DECK_CONFIG.yaml")
    _, producers, _ = read_compdats2(str(src / cfg.custom.COMPLETIONS_DATA), str(src / cfg.custom.SUMMARY_DATA))
    names = [e[-1] for e in producers]
    wi = process_data(read_compdats(str(src / cfg.custom.COMPLETIONS_DATA), names))
    return {n: wi[n] for n in names if n in wi}, names


def extend_saved(Xn, data="data_train.pkl.gz"):
    """The training loader's well-model inputs Xn (N, 4 n + 2, steppi), NVRS states, extended with
    the NVRS well-cell pressure of the same members and the controls at the trained steps."""
    wi, names = wells()
    n = len(names)
    if Xn.shape[1] != 4 * n + 2:
        raise ValueError(f"well-model inputs have {Xn.shape[1]} columns, expected 4 x {n} + 2")
    pw = nvrs_well_pressure(wi, data)                               # (N, steppi, n)
    if pw.shape[0] != Xn.shape[0] or pw.shape[1] != Xn.shape[2]:
        raise ValueError(f"well pressure {pw.shape} does not match the well-model inputs {Xn.shape}")
    ctrl = controls(trained_steps(), names)                         # (steppi, 4 n)
    out = np.stack([extend(Xn[m].T, pw[m], ctrl).T for m in range(Xn.shape[0])])
    return out.astype(Xn.dtype)
