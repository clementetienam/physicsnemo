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
"""Readable logs for long runs (history matching): one place for every logger in the process.

install() changes, for INFO and below only (warnings and errors keep their full prefix):
  * no "time - module - INFO -" prefix: the message alone, indented two spaces;
  * rank 0 only under torchrun (the other ranks repeated every line);
  * the old "|----|" banners become a title between dashed rules;
  * bookkeeping lines (lenwels, N_pr, the author line) are dropped;
  * the same sentence twice within 5 s (two code paths announcing one step) is shown once;
  * a few spelling slips in old messages are corrected.
"""
from __future__ import annotations

import logging
import os
import re

_RULE = "-" * 78
_BANNER = re.compile(r"^\|\s*-{10,}\s*\|$")
# an old banner "|   TITLE :   |" (one cell); a table row "| a | b |" has an inner " | " and is not one
_TITLE = re.compile(r"^\|\s+([^|]+?)\s*\|$")
_ITER = re.compile(r"^Iteration (\d+) of (\d+)$")
_state = {"iter": False}
_NOISE = re.compile(r"^(lenwels = |N_pr = |Novel Implementation by )")
_FIX = {"decorrrlation": "decorrelation", "reccomended": "recommended",
        "localisaion": "localisation", "Covarance": "Covariance"}
_KEEP = {"PINO", "FNO", "U-FNO", "α-REKI", "REKI", "TRANSOLVER", "PI-TRANSOLVER", "ES-MDA", "EnKF"}
_seen: dict = {}
_last: dict = {}
_held: dict = {}  # per handler: the "Iteration k of n" record, held so a table marked before_iter goes above it
_done = []


def _title(t):
    t = t.strip().rstrip(":").strip()
    words = t.split()
    out = [w if w in _KEEP else w.lower() for w in words]
    if out and out[0] not in _KEEP:
        out[0] = out[0].capitalize()
    return " ".join(out)


def install():
    if _done:
        return
    _done.append(1)
    rank0 = os.environ.get("RANK", "0") == "0"
    orig_handle = logging.Handler.handle
    orig_format = logging.Formatter.format

    _pend: dict = {}  # per handler: a section rule waiting for the next line

    def _is_rule(rec):
        r = rec.getMessage().rstrip("\n")
        return r[:1] in "-=" and len(r.strip()) >= 70 and set(r.strip()) <= set("-=")

    def emit(self, rec):
        """Section rules wait for the next line: before an "Iteration k of n" line they are dropped
        (that line brings its own solid rules)."""
        if rec.levelno <= logging.INFO and _is_rule(rec):
            _pend.setdefault(id(self), rec)
            return True
        p = _pend.pop(id(self), None)
        if p is not None and not _ITER.match(rec.getMessage().strip()):
            orig_handle(self, p)
        return orig_handle(self, rec)

    def handle(self, record):
        if record.levelno <= logging.INFO:
            if not rank0:
                return False
            m = record.getMessage().strip()
            if _BANNER.match(m) or _NOISE.match(m):
                return False
            if not m:  # an empty line only ends a stack of titles; nothing is printed
                _last[id(self)] = "text"
                return True
            # "Iteration k of n" is held back until the next line: a table logged with before_iter
            # (the surrogate forward set-up) is printed above it as its own section
            if _ITER.match(m):
                _held[id(self)] = record
                _last[id(self)] = "iter"
                return True
            if id(self) in _held:
                if getattr(record, "before_iter", False):
                    _last[id(self)] = _last.get(("pre", id(self)), "text")
                elif bool(m) and set(m) <= set("-=") and record.getMessage()[:1] in "-=" and len(m) >= 70:
                    return False      # the rule under the held iteration line
                else:
                    held = _held.pop(id(self))
                    _last[id(self)] = "iter"
                    emit(self, held)
            if getattr(record, "before_iter", False):
                _state["iter"] = False
            raw = record.getMessage().rstrip("\n")
            rule = bool(m) and set(m) <= set("-=")
            # a section rule starts in column 0; a table's own box rules are indented and are text
            full_rule = rule and len(m) >= 70 and raw[:1] in "-="
            if len(m) > 30 and not set(m) <= set("\u2550\u2500") and not rule:
                # the same sentence from another call within 5 s; the same record reaching a second
                # handler (file + console) is not a repeat
                t, rid = _seen.get(m, (None, None))
                if t is not None and rid != id(record) and record.created - t < 5.0:
                    return False
                _seen[m] = (record.created, id(record))
            # no two dashed rules in a row (a section that printed nothing between them); the rule
            # under "Iteration k of n" is dropped: the iteration's lines are indented below it
            last = _last.get(id(self))
            if full_rule and last in ("rule", "iter", "title"):
                return False  # old banner titles stack under one rule, no rule between them
            if getattr(record, "before_iter", False):
                _last[("pre", id(self))] = "rule" if full_rule else "text"
            if _ITER.match(m):
                _last[id(self)] = "iter"
            elif _TITLE.match(m):
                _last[id(self)] = "title"
            else:
                _last[id(self)] = "rule" if full_rule else "text"
        return emit(self, record)

    def fmt(self, record):
        if record.levelno <= logging.INFO:
            m = record.getMessage().rstrip("\n")
            for a, b in _FIX.items():
                m = m.replace(a, b)
            t = _TITLE.match(m.strip())
            if t:  # an old banner: a plain title line, no rules around it
                _state["iter"] = False
                return f"  {_title(t.group(1))}"
            m = m.replace("=" * 78, _RULE)
            if m.strip() and set(m.strip()) == {"\u2550"}:
                # a method's double-line heading: closes an open iteration (solid line first), never indented
                was = _state["iter"]
                _state["iter"] = False
                _state["strong"] = not _state.get("dbl_open", False)  # the title follows the first line only
                _state["dbl_open"] = not _state.get("dbl_open", False)
                return ("\u2500" * 78 + "\n\n" if was else "") + "\u2550" * 78
            if _state.get("strong") and m.strip():
                _state["strong"] = False  # the heading's title line: not indented either
                return "  " + m.strip().replace("Α-REKI", "α-REKI")
            it = _ITER.match(m.strip())
            if it:  # "Iteration 1/4", then that iteration's lines indented until the next full rule
                _state["iter"] = True
                k, n = int(it.group(1)), int(it.group(2))
                solid = "\u2500" * 78
                return f"{solid}\n  Iteration {k}/{n}  -  {100 * k // max(n, 1)} % complete\n{solid}"
            if m[:1] in "-=" and set(m.strip()) <= set("-=") and len(m.strip()) >= 70:
                was = _state["iter"]
                _state["iter"] = False  # a full rule closes the iteration: solid, like its top
                # an iteration closes with a solid line; the next section then opens with its own rule
                return ("\u2500" * 78 + "\n\n" + _RULE) if was else _RULE
            if not m or m[0] in " -|":
                out = m
            else:
                out = "  " + m
            if _state["iter"] and out.strip():
                out = "\n".join("    " + ln for ln in out.split("\n"))
            return out
        return orig_format(self, record)

    logging.Handler.handle = handle
    logging.Formatter.format = fmt


def kv_table(logger, title, items, heading=True, before_iter=False, strong=False):
    """A boxed two-column table (setting | value) through the logger, rank 0 only.  Keys and values
    lose the old "x = " / "=:" decorations ("Covariance localisation = Yes" -> "Yes")."""
    if os.environ.get("RANK", "0") != "0":
        return
    rows = []
    for k, v in items:
        k = re.sub(r"\s*[=:]+\s*$", "", str(k)).strip()
        v = str(v).strip()
        if " = " in v:
            v = v.rsplit(" = ", 1)[1].strip()
        rows.append((k, v))
    # long values wrap onto continuation rows (empty setting cell), so the box stays narrow
    import textwrap
    wrapped = []
    for k, v in rows:
        parts = textwrap.wrap(v, 52) or [""]
        wrapped.append((k, parts[0]))
        wrapped += [("", q) for q in parts[1:]]
    rows = wrapped
    w0 = max([len("Setting")] + [len(k) for k, _ in rows])
    w1 = max([len("Value")] + [len(v) for _, v in rows])
    rule = "  " + "-" * (w0 + w1 + 7)
    if logger is None:
        say = print
    elif before_iter:  # printed above a pending "Iteration k of n" line, as its own section
        def say(t):
            logger.info(t, extra={"before_iter": True})
    else:
        say = logger.info
    if heading:  # a section of its own: the title in capitals between full rules
        say("")  # ends a stack of banner titles above, so the rule below is kept
        if strong:  # a method's own heading: double lines, so it stands out from the sections
            say("")
            say("\u2550" * 78)
            say(f"  {title.upper()}")
            say("\u2550" * 78)
        else:
            say("-" * 78)
            say(f"  {title.upper()}")
            say("-" * 78)
    else:        # inside a section (an iteration): the title above the box, no full rules
        say(f"  {title}")
    say(rule)
    say(f"  | {'Setting':<{w0}} | {'Value':<{w1}} |")
    say(rule)
    for k, v in rows:
        say(f"  | {k:<{w0}} | {v:<{w1}} |")
    say(rule)
    if before_iter:
        say("-" * 78)
