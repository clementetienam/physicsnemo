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

"""Which producer can flow at each report step, read from the deck's SCHEDULE.

A producer is open during report step k when, by the start of that step, it has been
defined (WELSPECS) and its last status (WCONHIST / WCONPROD, or WELOPEN after it) is OPEN.
One open/shut flag per producer and step; a shut well gets zero oil, water and gas.
(A per-phase rule from zero history rates was tried and dropped: NVRS-CUDA produces water
from wells whose WCONHIST water rate is zero.)  Checked on the 110 training members at the
trained report steps: no NVRS-CUDA rate is non-zero where this flag says shut.

The well models predict a rate for every producer at every step; where the deck has the
well shut or not yet drilled the simulator gives zero, so the prediction is set to zero
there (compare and HM alike: utils/ccr_utils.Forward_model_ensemble).

NORNE_WELL_OPEN_MASK=0 turns this off.
"""

from __future__ import annotations

import fnmatch
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

_CACHE = {}


def _helpers():
    import sys
    root = Path(__file__).resolve().parents[3]  # nvrs_cuda_resopt
    for p in (str(root), str(root.parent)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from resopt.ml import dt_predictor as d
    return d


def _num(tok):
    tok = tok.strip("'\"")
    if "*" in tok:
        return np.nan
    try:
        return float(tok)
    except ValueError:
        return np.nan


def _expand(tokens):
    """ECLIPSE record tokens with n* defaults expanded to n empty items."""
    out = []
    for t in tokens:
        s = t.strip("'\"")
        if "*" in s and s.split("*")[1] == "" and s.split("*")[0].isdigit():
            out += [""] * int(s.split("*")[0])
        elif s == "*":
            out.append("")
        else:
            out.append(t)
    return out


def schedule_open(deck, producers):
    """(n_report_steps, n_producers) open flag and (n_steps, 3 * n_producers) per-phase flag
    (oil | water | gas blocks, the column order of the well models)."""
    key = (str(Path(deck).resolve()), tuple(producers))
    if key in _CACHE:
        return _CACHE[key]
    d = _helpers()
    lines = d._expand_includes(Path(deck))
    start = None
    for i, ln in enumerate(lines):
        if ln.split("--", 1)[0].strip().upper() == "START":
            recs, _ = d._records(lines, i)
            dd, mm, yy = recs[0].replace("'", "").split()[:3]
            start = datetime(int(yy), d.MONTHS[mm.upper()[:3]], int(dd))
            break
    i0 = next(i for i, ln in enumerate(lines) if ln.split("--", 1)[0].strip().upper() == "SCHEDULE")
    P = list(producers)
    defined = np.zeros(len(P), bool)
    status = np.zeros(len(P), bool)          # OPEN
    hist = np.zeros(len(P), bool)            # under WCONHIST
    hrate = np.ones((len(P), 3))             # last history ORAT, WRAT, GRAT (1 = unknown/non-zero)
    rows, rows_ph = [], []

    def match(name):
        return [j for j, w in enumerate(P) if fnmatch.fnmatch(w.upper(), name.upper())]

    t, i = 0.0, i0 + 1
    while i < len(lines):
        kw = lines[i].split("--", 1)[0].strip().upper()
        if kw in ("WELSPECS", "WCONHIST", "WCONPROD", "WELOPEN"):
            recs, i = d._records(lines, i)
            for r in recs:
                tok = _expand(r.split())
                if not tok:
                    continue
                name = tok[0].strip("'\"")
                js = match(name)
                st = (tok[1].strip("'\"").upper() if len(tok) > 1 else "") or "OPEN"
                for j in js:
                    if kw == "WELSPECS":
                        defined[j] = True
                    elif kw == "WELOPEN":
                        status[j] = st == "OPEN"
                    else:
                        status[j] = st == "OPEN"
                        hist[j] = kw == "WCONHIST"
                        if kw == "WCONHIST":
                            q = [_num(x) if x != "" else 0.0 for x in (tok[3:6] + ["", "", ""])[:3]]
                            hrate[j] = [0.0 if (np.isnan(v) or v == 0) else 1.0 for v in q]
                        else:
                            hrate[j] = 1.0
            continue
        if kw in ("TSTEP", "DATES"):
            recs, i = d._records(lines, i)
            lens = []
            if kw == "TSTEP":
                for r in recs:
                    for tok in r.split():
                        if "*" in tok:
                            n, v = tok.split("*")
                            lens += [float(v)] * int(n)
                        else:
                            lens.append(float(tok))
            else:
                for r in recs:
                    dd, mm, yy = r.replace("'", "").split()[:3]
                    when = datetime(int(yy), d.MONTHS[mm.upper()[:3]], int(dd))
                    lens.append((when - (start + timedelta(days=t + sum(lens)))).days)
            for L in lens:
                if L <= 0:
                    continue
                op = defined & status
                rows.append(op.copy())
                ph = op[:, None] & ~(hist[:, None] & (hrate == 0))
                rows_ph.append(np.concatenate([ph[:, 0], ph[:, 1], ph[:, 2]]))
                t += L
            continue
        if kw == "END":
            break
        i += 1
    out = (np.array(rows, bool), np.array(rows_ph, bool))
    _CACHE[key] = out
    return out


def phase_mask(deck, producers, step_indices):
    """(n_steps, 3 * n_producers) 0/1 mask at the given 1-based report steps, or None when off
    or when the deck cannot be read."""
    if os.environ.get("NORNE_WELL_OPEN_MASK", "1") != "1":
        return None
    try:
        op, _ph = schedule_open(deck, producers)
        idx = np.asarray(step_indices, int).ravel() - 1
        if len(op) == 0 or idx.max() >= len(op):
            return None
        # return _ph[idx].astype(np.float32)  (per-phase history rule: wrong for water)
        o = op[idx]
        return np.concatenate([o, o, o], axis=1).astype(np.float32)  # oil | water | gas blocks
    except Exception:
        return None


def steps_from_days(deck, days):
    """1-based report step whose end day (deck SCHEDULE) is nearest each time in days."""
    d = _helpers()
    t1 = np.array([st.t1 for st in d.schedule_steps(Path(deck))], float)
    days = np.asarray(days, float).ravel()
    return np.abs(t1[None, :] - days[:, None]).argmin(1) + 1


def apply_open_mask(ouut_p, Time, maxT, producer_names, cfg, logger=None):
    """Zero oil, water and gas of each producer at the steps the deck has it shut or not yet
    drilled.  ouut_p: (members, steps, >= 3 * N_pr); Time: (members, steps, ...) = t / maxT."""
    if os.environ.get("NORNE_WELL_OPEN_MASK", "1") != "1":
        return ouut_p, None
    try:
        from hydra.utils import to_absolute_path
        deck = to_absolute_path(os.path.join(cfg.custom.file_location, os.path.basename(cfg.custom.DECK)))
        T = np.asarray(Time)
        days = T[0].reshape(T.shape[1], -1)[:, 0] * float(np.ravel(maxT)[0])
        steps = steps_from_days(deck, days)
        M = phase_mask(deck, list(producer_names), steps)
        if M is None or M.shape[0] != ouut_p.shape[1]:
            return ouut_p, None
        n = M.shape[1]
        ouut_p = np.array(ouut_p, copy=True)
        ouut_p[:, :, :n] *= M[None]
        return ouut_p, M
    except Exception as ex:
        if logger is not None:
            logger.info(f"well open/shut mask not applied: {ex}")
        return ouut_p, None
