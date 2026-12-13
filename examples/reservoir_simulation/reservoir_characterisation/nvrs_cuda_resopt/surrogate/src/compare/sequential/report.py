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

"""The comparison log's layout: each section between two solid lines, the numbers in aligned tables.

  section("Well model 2 of 4: FNO-1D")
  table(["Quantity", "Overall R2 (%)"], [["WOPR", 97.4], ...])

Per well-model head, the timings and the overall R2 of each rate are kept (TIMES, R2) so
inference.py can close with one summary table of every head.
"""

from __future__ import annotations

import logging
import sys

LINE = "-" * 78
HEAD = {"name": None}
REPORTED = "HYBRID"   # the well model carried to comparison, HM and placement: the only one reported
R2 = {}      # head -> {"WOPR": %, "WWPR": %, "WGPR": %}
TIMES = {}   # head -> (surrogate s, NVRS-CUDA s, speedup)


def quiet():
    """Silence the library chatter of a comparison run: XGBoost's model-format notes, matplotlib's
    font fallbacks, the summary-file unit notes and joblib's progress."""
    for name in ("matplotlib.font_manager", "matplotlib", "PIL", "utils.ecl_binary", "joblib"):
        logging.getLogger(name).setLevel(logging.ERROR)
    import warnings
    warnings.filterwarnings("ignore", message=".*resource_tracker.*")   # joblib/loky at exit
    warnings.filterwarnings("ignore", message=".*Unknown file format.*")  # XGBoost .bin guess
    try:
        import xgboost as xgb
        xgb.set_config(verbosity=0)
    except Exception:
        pass


def _out(s=""):
    import os
    if os.environ.get("RANK", "0") != "0":  # torchrun: one copy of every table, from rank 0
        return
    print(s, flush=True)
    sys.stdout.flush()


def _muted():
    return HEAD["name"] not in (None, REPORTED)


def section(title, head=None):
    """A section: solid line, title, solid line.  head names the well model the rows below belong to;
    the heads other than the hybrid still run (the state plots come from the first) but print nothing."""
    if head is not None:
        HEAD["name"] = head
    if _muted():
        return
    _close_loaded()
    _out()
    _out(LINE)
    _out(f"  {title}")
    _out(LINE)


def _fmt(v, nd=2):
    if isinstance(v, float):
        return f"{v:,.{nd}f}"
    return str(v)


# def table(headers, rows, nd=2):
#     """Aligned table: text columns to the left, numbers to the right, a dashed rule under the header."""
#     if _muted():
#         return
#     cells = [[_fmt(v, nd) for v in r] for r in rows]
#     num = [all(isinstance(r[c], (int, float)) for r in rows) if rows else False for c in range(len(headers))]
#     w = [max([len(str(h))] + [len(r[c]) for r in cells]) for c, h in enumerate(headers)]
#     j = lambda s, c: s.rjust(w[c]) if num[c] else s.ljust(w[c])
#     _out("  " + "   ".join(j(str(h), c) for c, h in enumerate(headers)))
#     _out("  " + "   ".join("-" * w[c] for c in range(len(headers))))
#     for r in cells:
#         _out("  " + "   ".join(j(s, c) for c, s in enumerate(r)))


def _box(w):
    return "  " + "-" * (sum(w) + 3 * len(w) + 1)


def table(headers, rows, nd=2):
    """Boxed table: dashed rules above, under the header and at the bottom, solid | between columns;
    text columns to the left, numbers to the right."""
    if _muted():
        return
    _close_loaded()
    cells = [[_fmt(v, nd) for v in r] for r in rows]
    num = [all(isinstance(r[c], (int, float)) for r in rows) if rows else False for c in range(len(headers))]
    w = [max([len(str(h))] + [len(r[c]) for r in cells]) for c, h in enumerate(headers)]
    j = lambda s, c: s.rjust(w[c]) if num[c] else s.ljust(w[c])  # noqa: E731
    row = lambda vals: "  | " + " | ".join(j(str(v), c) for c, v in enumerate(vals)) + " |"  # noqa: E731
    _out(_box(w))
    _out(row(headers))
    _out(_box(w))
    for r in cells:
        _out(row(r))
    _out(_box(w))


_LOADED = []


_LW = (10, 58)
_OPEN = []


def _close_loaded():
    """Bottom rule of the checkpoint table, once its rows are done."""
    if _OPEN:
        _OPEN.clear()
        _out(_box(_LW))


_SRC = __import__("os").path.abspath(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", ".."))


def loaded(path):
    """One row per trained network loaded, in a boxed table (header with the first one)."""
    import os
    name = os.path.basename(os.path.dirname(str(path))).replace("checkpoints_", "").replace("_", " ").capitalize() or "-"
    # if not _LOADED:
    #     _out("  Network      Checkpoint")
    #     _out("  ----------   " + "-" * 60)
    # _LOADED.append(path)
    # _out(f"  {name:<10}   {path}")
    if not _OPEN:
        # _out(f"  working directory: {os.getcwd()}")  (that is MODELS/PINO by then: the loader chdirs)
        _out(f"  working directory: {_SRC}")  # where the run starts (surrogate/src); paths below are relative to it
        _out(_box(_LW))
        _out(f"  | {'Network':<{_LW[0]}} | {'Checkpoint':<{_LW[1]}} |")
        _out(_box(_LW))
        _OPEN.append(1)
    _LOADED.append(path)
    # full = os.path.abspath(str(path))  (too long: the working directory is shown above instead)
    rel = os.path.relpath(os.path.abspath(str(path)), _SRC)
    _out(f"  | {name:<{_LW[0]}} | {rel:<{_LW[1]}} |")


def timing(surrogate_s, nvrs_s, speedup):
    TIMES[HEAD["name"]] = (float(surrogate_s), float(nvrs_s), speedup)
    table(["Surrogate (s)", "NVRS-CUDA (s)", "Speedup"], [[float(surrogate_s), float(nvrs_s), f"{speedup}x"]])


def r2(fname, value):
    """One rate's overall R2 (pooled over wells and steps); the table is printed once all three are in."""
    q = str(fname).split(".")[0].upper()
    d = R2.setdefault(HEAD["name"], {})
    d[q] = float(value)
    if len(d) == 3 and not _muted():
        _out()
        table(["Rate", "Overall R2 (%)"], [[k, d[k]] for k in ("WOPR", "WWPR", "WGPR") if k in d])


def summary(rmse=None):
    """The hybrid well model against NVRS-CUDA: overall R2 and RMSE of each rate, and its run time."""
    HEAD["name"] = None
    d = R2.get(REPORTED, {})
    section(f"Summary: {REPORTED} well model against NVRS-CUDA")
    rows = [[q, d.get(q, float("nan"))] + ([float(rmse[q])] if rmse and q in rmse else []) for q in ("WOPR", "WWPR", "WGPR")]
    table(["Rate", "Overall R2 (%)"] + (["RMSE"] if rmse else []), rows)
    t = TIMES.get(REPORTED)
    if t and t[0] is not None:
        _out(f"  Surrogate run time with the {REPORTED} well model: {t[0]:.2f} s")
    _out(LINE)


import atexit as _atexit  # noqa: E402
_atexit.register(_close_loaded)
