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
_TITLE = re.compile(r"^\|\s+(.+?)\s*\|$")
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
            rule = bool(m) and set(m) <= set("-=")
            if len(m) > 30 and not rule:
                # the same sentence from another call within 5 s; the same record reaching a second
                # handler (file + console) is not a repeat
                t, rid = _seen.get(m, (None, None))
                if t is not None and rid != id(record) and record.created - t < 5.0:
                    return False
                _seen[m] = (record.created, id(record))
            # no two dashed rules in a row (a section that printed nothing between them)
            last = _last.get(id(self))
            if rule and last == "rule":
                return False
            _last[id(self)] = "rule" if rule or _TITLE.match(m) else "text"
        return orig_handle(self, record)

    def fmt(self, record):
        if record.levelno <= logging.INFO:
            m = record.getMessage().rstrip("\n")
            for a, b in _FIX.items():
                m = m.replace(a, b)
            t = _TITLE.match(m.strip())
            if t:
                return f"{_RULE}\n  {_title(t.group(1))}\n{_RULE}"
            m = m.replace("=" * 78, _RULE)
            if not m or m[0] in " -|":
                return m
            return "  " + m
        return orig_format(self, record)

    logging.Handler.handle = handle
    logging.Formatter.format = fmt


def kv_table(logger, title, items):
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
    say("-" * 78)          # the title as a section heading
    say(f"  {title.upper()}")
    say("-" * 78)
    say(rule)
    say(f"  | {'Setting':<{w0}} | {'Value':<{w1}} |")
    say(rule)
    for k, v in rows:
        say(f"  | {k:<{w0}} | {v:<{w1}} |")
    say(rule)
