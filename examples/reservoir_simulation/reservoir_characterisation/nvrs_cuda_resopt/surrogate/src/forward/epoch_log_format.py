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

"""Orderly epoch summaries for PhysicsNeMo's LaunchLogger.

LaunchLogger prints every metric of an epoch on one line ("Epoch 1 Metrics: a = 1, b = 2, ...").
This filter rewrites that line into one row per group, fields in a fixed order:

    |-----------------------------------------------------------------|
      Epoch 1/1000 metrics (train)
    |-----------------------------------------------------------------|
      data loss       pressure  4.123e+00   water  4.949e+00   oil  3.955e+00   gas  4.001e+00
      physics loss    pressure  1.000e-01   water  1.000e-01   gas  1.000e-01
      lambda x loss   pressure 5.622e-01 x 1.782e+00 | water 4.649e-01 x 2.151e+00 | ...
                      res p 1.653e-09 x 6.393e+04 | res w 1.684e-05 x 1.607e+03 | ...
      learning rate   pressure  5.000e-05   saturation  1.581e-04   well  1.581e-04
      total           5.078e+01   (increased by 5.078e+01)
    |-----------------------------------------------------------------|
"""

from __future__ import annotations

import logging
import re

_LINE = re.compile(r"^Epoch (\d+) Metrics:?(.*)$", re.S)
_ORDER = ("pressure", "water", "oil", "gas", "peacemann")
_LAMBDA = (("pressure", "pressure"), ("water_sat", "water"), ("oil_sat", "oil"), ("gas_sat", "gas"),
           ("pressured", "res p"), ("saturationd", "res w"), ("gasd", "res g"))


def _parse(body):
    out = {}
    for part in body.split(","):
        if "=" in part:
            k, v = part.rsplit("=", 1)
            try:
                out[k.strip()] = float(v)
            except ValueError:
                pass
    return out


_COLS = ("pressure", "water", "oil", "gas", "well")
_W = 78
# Epoch n/N              (column 2; train opens the epoch, validation follows under it)
#   train | validation   (column 4)
#     values             (column 6), in columns split by solid lines
_EP, _SEC, _IN = " " * 2, " " * 4, " " * 6
_LBL, _CW = 16, 10  # label width, column width
_KL = 26  # label width of the rows under the table (total, counters, time): one value column


def _f(v):
    return "-" if v is None else f"{v:.3e}"


def _trow(label, vals, cols=_COLS):
    """One table row: label then a value per column (None prints '-')."""
    if all(v is None for v in vals):
        return []
    return [f"{_IN}{label:<{_LBL}s}" + "".join(f"│{_f(v):>{_CW}s}" for v in vals)]


def _head(cols=_COLS, label=""):
    return [f"{_IN}{label:<{_LBL}s}" + "".join(f"│{c[:_CW]:>{_CW}s}" for c in cols),
            _rule("┼", cols)]


def _rule(cross="┼", cols=_COLS):
    return _IN + "─" * _LBL + "".join(cross + "─" * _CW for _ in cols)


# The well model's output blocks (cfg.loss.well_loss.outputs, e.g. WOPR | WWPR | WGPR) are
# columns of the table: data loss, learned weight and weighted term each.  Its two input sources
# (NVRS states, predicted states) have one line under the table.
_SRC = (("src_nvrs", "NVRS inputs"), ("src_predicted", "predicted inputs"))


def _well_names(m, pre):
    """Block names in config order (the data-loss keys keep it; lambda / termloss are sorted)."""
    names = []
    for a, b in ((pre + "well_", "_loss"), ("lambda_well_", ""), ("termloss_well_", "")):
        for k in m:
            if k.startswith(a) and (not b or k.endswith(b)):
                n = k[len(a):len(k) - len(b)] if b else k[len(a):]
                if n and n not in names and n not in dict(_SRC):
                    names.append(n)
    return names


def _pretty(k):
    k = k.strip()
    for a in ("training_", "Validation_"):
        if k.startswith(a):
            k = k[len(a):]
    return k.replace("_", " ")


def format_epoch(name, epoch, m):
    ep = f"{epoch}/{_TOTAL[0]}" if _TOTAL[0] else f"{epoch}"
    pre = "Validation_data_" if name == "validation" else "training_data_"
    wells = _well_names(m, pre)
    cols = _COLS[:4] + (tuple(wells) if wells else ("well",))
    width = len(_IN) + _LBL + (_CW + 1) * len(cols)
    rows = ["", "=" * max(_W, width), f"{_EP}Epoch {ep}"] if name != "validation" else []
    rows += [f"{_SEC}{name}"] + _head(cols)
    used = set()

    def take(key):
        if key in m:
            used.add(key)
            return m[key]
        return None

    nw = len(cols) - 4
    if wells:
        take(f"{pre}peacemann_loss")  # the sum of the blocks, shown per block instead
        wl = [take(f"{pre}well_{n}_loss") for n in wells]
        ww = [take(f"lambda_well_{n}") for n in wells]
        wt = [take(f"termloss_well_{n}") for n in wells]
    else:
        wl, ww, wt = [take(f"{pre}peacemann_loss")], [None], [None]
    rows += _trow("data loss", [take(f"{pre}{q}_loss") for q in _ORDER[:4]] + wl, cols)
    ph = {q: take(f"training_physics_{q}_loss") for q in ("pressure", "water", "gas")}
    rows += _trow("physics loss", [ph["pressure"], ph["water"], None, ph["gas"]] + [None] * nw, cols)
    # learned weight and epoch-mean unweighted loss of each term (forward/learned_weights.py)
    lam = {lbl: (take(f"lambda_{k}"), take(f"termloss_{k}")) for k, lbl in _LAMBDA}
    rows += _trow("data weight", [lam["pressure"][0], lam["water"][0], lam["oil"][0], lam["gas"][0]] + ww, cols)
    rows += _trow("data term", [lam["pressure"][1], lam["water"][1], lam["oil"][1], lam["gas"][1]] + wt, cols)
    rows += _trow("residual weight", [lam["res p"][0], lam["res w"][0], None, lam["res g"][0]] + [None] * nw, cols)
    rows += _trow("residual term", [lam["res p"][1], lam["res w"][1], None, lam["res g"][1]] + [None] * nw, cols)
    lr_p, lr_s, lr_w = take("Learning Rate - pressure"), take("Learning Rate - saturation"), take("Learning Rate - peacemann")
    rows += _trow("learning rate", [lr_p, lr_s, lr_s, lr_s] + [lr_w] * nw, cols)
    total = take("training_loss") if name != "validation" else take("Validation_loss")
    change = None
    for k in list(m):
        kl = k.lower()
        if "increased" in kl or "decreased" in kl or "no change" in kl:
            used.add(k)
            word = "up" if "increased" in kl else ("down" if "decreased" in kl else "unchanged")
            change = f"{word} {m[k]:.3e}" if word != "unchanged" else word
    rows.append(_rule("┴", cols))
    src = [(lbl, take(f"lambda_well_{k}"), take(f"termloss_well_{k}")) for k, lbl in _SRC]
    for lbl, w, t in src:
        if w is not None:
            rows.append(f"{_IN}{'weight, ' + lbl:<{_KL}s}{w:>{_CW}.3e}"
                        + (f"   (term {t:.3e})" if t is not None else ""))
    if total is not None:
        rows.append(f"{_IN}{'total':<{_KL}s}{total:>{_CW}.3e}" + (f"   ({change} on the previous epoch)" if change else ""))
    rest = [(k, v) for k, v in m.items() if k not in used]
    for k, v in rest:
        val = f"{int(v)}" if float(v).is_integer() and abs(v) < 1e9 else f"{v:.3e}"
        rows.append(f"{_IN}{_pretty(k):<{_KL}s}{val:>{_CW}s}")
    if not any(r.startswith(_IN) and not r.strip().startswith("-") for r in rows[-1:]) and len(rows) <= 5:
        rows.append(f"{_IN}(metrics are logged every NORNE_LOG_EVERY epochs)")
    return "\n".join(rows)


_TOTAL = [None]


_TIME = re.compile(r"^Epoch Execution Time:\s*([0-9.eE+-]+)s")


class _EpochFilter(logging.Filter):
    def __init__(self, name):
        super().__init__()
        self.ns = name

    def filter(self, record):
        msg = record.getMessage()
        mt = _LINE.match(msg)
        if mt:
            record.msg = format_epoch(self.ns, mt.group(1), _parse(mt.group(2)))
            record.args = ()
        else:
            tm = _TIME.match(msg)
            if tm:
                record.msg = f"{_IN}{'time (s)':<{_KL}s}{float(tm.group(1)):>{_CW}.1f}"
                record.args = ()
        return True


class _BareFormatter(logging.Formatter):
    """Prints the epoch loggers' records without the "[time][name][LEVEL] - " stamp (their blocks
    carry their own layout); every other record keeps the handler's own format."""

    def __init__(self, inner, names):
        super().__init__()
        self.inner, self.names = inner, set(names)

    def format(self, record):
        if record.name in self.names:
            return record.getMessage()
        return self.inner.format(record) if self.inner is not None else super().format(record)


def install(names=("train", "validation"), total=None):
    """Attach the filter to the LaunchLogger python loggers (once); total = number of epochs."""
    _TOTAL[0] = total
    for n in names:
        lg = logging.getLogger(n)
        if not any(isinstance(f, _EpochFilter) for f in lg.filters):
            lg.addFilter(_EpochFilter(n))
        for h in lg.handlers + logging.getLogger().handlers:
            if not isinstance(h.formatter, _BareFormatter):
                h.setFormatter(_BareFormatter(h.formatter, names))
