# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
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

    def handle(self, record):
        if record.levelno <= logging.INFO:
            if not rank0:
                return False
            m = record.getMessage().strip()
            if _BANNER.match(m) or _NOISE.match(m):
                return False
            raw = record.getMessage().rstrip("\n")
            rule = bool(m) and set(m) <= set("-=")
            # a section rule starts in column 0; a table's own box rules are indented and are text
            full_rule = rule and len(m) >= 70 and raw[:1] in "-="
            if len(m) > 30 and not rule:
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
            if _ITER.match(m):
                _last[id(self)] = "iter"
            elif _TITLE.match(m):
                _last[id(self)] = "title"
            else:
                _last[id(self)] = "rule" if full_rule else "text"
        return orig_handle(self, record)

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
            it = _ITER.match(m.strip())
            if it:  # "Iteration 1/4", then that iteration's lines indented until the next full rule
                _state["iter"] = True
                k, n = int(it.group(1)), int(it.group(2))
                return f"  Iteration {k}/{n}  -  {100 * k // max(n, 1)} % complete"
            if m[:1] in "-=" and set(m.strip()) <= set("-=") and len(m.strip()) >= 70:
                _state["iter"] = False  # a full rule closes the iteration
                return _RULE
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


def kv_table(logger, title, items, heading=True):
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
    w0 = max([len("Setting")] + [len(k) for k, _ in rows])
    w1 = max([len("Value")] + [len(v) for _, v in rows])
    rule = "  " + "-" * (w0 + w1 + 7)
    say = logger.info if logger is not None else print
    if heading:  # a section of its own: the title in capitals between full rules
        say("")  # ends a stack of banner titles above, so the rule below is kept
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
