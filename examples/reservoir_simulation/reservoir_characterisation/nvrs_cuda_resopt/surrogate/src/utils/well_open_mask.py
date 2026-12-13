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
    hval = np.zeros((len(P), 3))             # the history ORAT, WRAT, GRAT values themselves
    rows, rows_ph, rows_hv = [], [], []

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
                            hval[j] = [0.0 if np.isnan(v) else v for v in q]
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
                hv = hval * op[:, None]
                rows_hv.append(np.concatenate([hv[:, 0], hv[:, 1], hv[:, 2]]))
                t += L
            continue
        if kw == "END":
            break
        i += 1
    out = (np.array(rows, bool), np.array(rows_ph, bool))
    _CACHE[key] = out
    _HIST[key] = np.array(rows_hv, float)
    return out


_HIST = {}


def history_rates(deck, producers):
    """(n_report_steps, 3 * n_producers) WCONHIST ORAT | WRAT | GRAT in force at each step (0 shut)."""
    schedule_open(deck, producers)
    return _HIST[(str(Path(deck).resolve()), tuple(producers))]


_SAID_FILL = set()


def fill_rates_between_anchors(ouut_p, Time, maxT, producer_names, cfg, anchors, logger=None):
    """All-steps run: the rates at the anchor (trained) steps are the well model's; the steps in between
    are filled per rate, NORNE_RATE_FILL (default "history,liquid,history" for oil, water, gas):
      linear   the rate interpolated in time between the anchors,
      liquid   as history, against the history liquid target ORAT + WRAT (the producers run under
               RESV control, so the schedule sets the liquid and water's share of it moves slowly;
               the WRAT target alone is often 0 after breakthrough),
      history  the ratio of the rate to the deck's history target interpolated in time between the
               anchors, times the target at the step (follows the schedule's step-to-step changes)."""
    # modes = [m.strip() for m in os.environ.get("NORNE_RATE_FILL", "history,linear,history").split(",")]
    modes = [m.strip() for m in os.environ.get("NORNE_RATE_FILL", "history,liquid,history").split(",")]
    from hydra.utils import to_absolute_path
    deck = to_absolute_path(os.path.join(cfg.custom.file_location, os.path.basename(cfg.custom.DECK)))
    T = np.asarray(Time)
    days = T[0].reshape(T.shape[1], -1)[:, 0] * float(np.ravel(maxT)[0])
    n_pr = len(producer_names)
    H = history_rates(deck, producer_names)[steps_from_days(deck, days) - 1]   # (steps, 3 n_pr)
    a = np.asarray(sorted(anchors), int)
    out = np.array(ouut_p, float, copy=True)
    v1 = os.environ.get("NORNE_RATE_FILL_V", "2") == "1"   # 1: the first fill, numpy loops (kept as a fallback)
    if not v1:
        # v2, on the GPU in one pass: per well and phase a (steps x anchors) weight matrix from the deck
        # alone (built once, cached), then every member at once.  Oil and gas: production periods,
        # trusted anchors, ratio cap, borrowed ratios (_fill_weights); water: the first fill's liquid rule.
        cap = float(os.environ.get("NORNE_RATE_RATIO_CAP", "3"))       # NVRS rate / target p99: 3 (gas) to 14
        frac = float(os.environ.get("NORNE_RATE_ANCHOR_FRAC", "0.05"))
        return _fill_gpu(out, H, days, a, modes, n_pr, cap, frac, deck)
    for q in range(3):
        for j in range(n_pr):
            c = q * n_pr + j
            for m in range(out.shape[0]):
                ya = out[m, a, c]
                if modes[q] in ("history", "liquid"):
                    hc = H[:, j] + H[:, n_pr + j] if modes[q] == "liquid" else H[:, c]
                    ha = hc[a]
                    ok = ha > 1e-6
                    r = (np.interp(days, days[a][ok], ya[ok] / ha[ok]) if ok.any() else np.zeros_like(days))
                    v = r * hc
                else:
                    v = np.interp(days, days[a], ya)
                v[a] = ya
                out[m, :, c] = np.clip(v, 0.0, None)
    # once per run on rank 0 (HM calls this for every chunk of members)
    global LAST_FILL_MODES
    LAST_FILL_MODES = tuple(modes)  # shown in the "Surrogate forward" table (ccr_utils)
    # if logger is not None and "fill" not in _SAID_FILL and os.environ.get("RANK", "0") == "0":
    #     _SAID_FILL.add("fill")
    #     logger.info(f"  rates between the trained steps: oil {modes[0]}, water {modes[1]}, gas {modes[2]}")
    return out


def _fill_weights(hc, days, a, periods=True, frac=0.05):
    """Linear weights W (steps, anchors) and offset c (steps,) so that the rate / target ratio at every
    step is W @ r + c, r the ratio at the anchors a (0-based); the rate is then ratio * target.
    periods=False: the first fill (every anchor with a target, across the whole schedule, flat beyond).
    periods=True: per production period (steps with target > 0), the anchors inside it whose target is at
    least frac of the period's peak; a period with none borrows the well's other anchors, or follows the
    target (c = 1) when the well has none."""
    a = np.asarray(a, int)
    T, K = len(days), len(a)
    W, c = np.zeros((T, K)), np.zeros(T)
    okk = np.flatnonzero(hc[a] > 1e-6)                           # anchor columns with a target

    def interp(rows, cols):
        x = days[rows]
        for k in cols:
            e = np.zeros(len(cols))
            e[list(cols).index(k)] = 1.0
            W[rows, k] = np.interp(x, days[a[cols]], e)          # np.interp's weights, flat beyond

    if not periods:
        if okk.size:
            interp(np.arange(T), okk)
        return W, c
    pos = hc > 1e-6
    e = np.flatnonzero(np.diff(np.r_[0, pos.astype(int), 0]))
    for s0, s1 in zip(e[::2], e[1::2]):
        seg = np.arange(s0, s1)
        kk = [k for k in okk if s0 <= a[k] < s1 and hc[a[k]] >= frac * hc[seg].max()]
        if kk:
            interp(seg, np.asarray(kk))
        elif okk.size:
            interp(seg, okk)
        else:
            c[seg] = 1.0
    return W, c


_W_CACHE = {}


def _fill_gpu(Y, H, days, a, modes, n_pr, cap, frac, deck):
    """Y (members, steps, 3 n_pr) with the well model's rates at the anchors -> every step, on the GPU."""
    import torch
    dev = torch.device("cuda", torch.cuda.current_device())
    key = (deck, tuple(a), tuple(modes), len(days), cap, frac)
    if key not in _W_CACHE:
        Ws, cs, hs, caps = [], [], [], []
        for q in range(3):
            for j in range(n_pr):
                col = q * n_pr + j
                hc = H[:, j] + H[:, n_pr + j] if modes[q] == "liquid" else H[:, col]
                if modes[q] in ("history", "liquid"):
                    W, c = _fill_weights(hc, days, a, periods=(modes[q] == "history"), frac=frac)
                else:                                              # linear: the rate itself, no target
                    W, c = _fill_weights(np.ones_like(hc), days, a, periods=False)
                    hc = np.ones_like(hc)
                Ws.append(W); cs.append(c); hs.append(hc)
                caps.append(cap if modes[q] == "history" else np.inf)
        _W_CACHE[key] = tuple(torch.as_tensor(np.stack(x), dtype=torch.float64, device=dev)
                              for x in (Ws, cs, hs, caps))
    W, c, h, cp = _W_CACHE[key]                                    # (C,T,K) (C,T) (C,T) (C,)
    Yt = torch.as_tensor(np.asarray(Y, float), dtype=torch.float64, device=dev)   # (M, T, C)
    ia = torch.as_tensor(np.asarray(a, int), device=dev)
    ha = h[:, ia]                                                  # (C, K) target at the anchors
    R = torch.where(ha > 1e-6, Yt[:, ia, :].permute(0, 2, 1) / ha.clamp_min(1e-6), torch.zeros_like(ha))
    R = torch.minimum(R.clamp_min(0.0), cp[None, :, None].expand_as(R))          # (M, C, K)
    V = (torch.einsum("ctk,mck->mct", W, R) + c[None]) * h[None]   # (M, C, T)
    V = V.permute(0, 2, 1).contiguous()
    V[:, ia, :] = Yt[:, ia, :]                                     # the anchors keep the well model's rates
    global LAST_FILL_MODES
    LAST_FILL_MODES = tuple(modes)
    return V.clamp_min(0.0).cpu().numpy()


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


_DAYS = {}


def deck_days(deck):
    """End day of every report step of the deck's SCHEDULE (parsed once per deck)."""
    key = str(Path(deck).resolve())
    if key not in _DAYS:
        d = _helpers()
        _DAYS[key] = np.array([st.t1 for st in d.schedule_steps(Path(deck))], float)
    return _DAYS[key]


def steps_from_days(deck, days):
    """1-based report step whose end day (deck SCHEDULE) is nearest each time in days."""
    # d = _helpers()
    # t1 = np.array([st.t1 for st in d.schedule_steps(Path(deck))], float)
    t1 = deck_days(deck)  # cached: parsing the schedule took ~1 s per call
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
