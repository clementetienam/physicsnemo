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

_RULE = "|" + "-" * 65 + "|"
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


def _row(label, items):
    items = [(n, v) for n, v in items if v is not None]
    if not items:
        return []
    head = f"{label}:" if label else ""
    return [f"  {head:<16} " + " | ".join(f"{n} {v:.3e}" for n, v in items)]


def _lamrow(label, items):
    items = [(n, w, L) for n, w, L in items if w is not None]
    if not items:
        return []
    head = f"{label}:" if label else ""
    return [f"  {head:<16} " + " | ".join(
        f"{n} {w:.3e} x {L:.3e}" if L is not None else f"{n} {w:.3e}" for n, w, L in items)]


def format_epoch(name, epoch, m):
    ep = f"{epoch}/{_TOTAL[0]}" if _TOTAL[0] else f"{epoch}"
    rows = [_RULE, f"  Epoch {ep} metrics ({name})", _RULE]
    used = set()

    def take(key):
        if key in m:
            used.add(key)
            return m[key]
        return None

    pre = "Validation_data_" if name == "validation" else "training_data_"
    rows += _row("data loss", [(q if q != "peacemann" else "well", take(f"{pre}{q}_loss")) for q in _ORDER])
    rows += _row("physics loss", [(q, take(f"training_physics_{q}_loss")) for q in ("pressure", "water", "gas")])
    # learned weight x epoch-mean unweighted loss of each term (forward/learned_weights.py)
    lam = [(lbl, take(f"lambda_{k}"), take(f"termloss_{k}")) for k, lbl in _LAMBDA]
    rows += _lamrow("lambda x loss", lam[:4])
    rows += _lamrow("", lam[4:])
    rows += _row("learning rate", [("pressure", take("Learning Rate - pressure")),
                                   ("saturation", take("Learning Rate - saturation")),
                                   ("well", take("Learning Rate - peacemann"))])
    total = take("training_loss") if name != "validation" else take("Validation_loss")
    change = []
    for k in list(m):
        kl = k.lower()
        if "increased" in kl or "decreased" in kl or "no change" in kl:
            used.add(k)
            change.append(f"{k.strip().lower()} {m[k]:.3e}")
    if total is not None:
        rows.append(f"  {'total:':<16} {total:.3e}" + (f"   ({'; '.join(change)})" if change else ""))
    rest = [(k, v) for k, v in m.items() if k not in used]
    rows += _row("other", rest)
    if len(rows) == 3:
        rows.append("  (metrics are logged every NORNE_LOG_EVERY epochs)")
    rows.append(_RULE)
    return "\n".join(rows)


_TOTAL = [None]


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
        return True


def install(names=("train", "validation"), total=None):
    """Attach the filter to the LaunchLogger python loggers (once); total = number of epochs."""
    _TOTAL[0] = total
    for n in names:
        lg = logging.getLogger(n)
        if not any(isinstance(f, _EpochFilter) for f in lg.filters):
            lg.addFilter(_EpochFilter(n))
