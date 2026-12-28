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

"""Static checks on an NVRS/ECLIPSE deck, using the generated keyword database.

Returns diagnostics in a Monaco-friendly shape:
    {"line": 1-based, "col": 1-based, "endCol": int, "severity": "error"|"warning"|"info", "message": str}
"""

from __future__ import annotations

import re

from .llm_help import keyword_db

# Keywords that open a record list terminated by a lone "/" (NVRS list_keys plus
# the ECLIPSE record keywords commonly used in hand-written decks).
LIST_KEYWORDS = {
    "SWOF", "SWOW", "SGOF", "SWOG", "WELLS", "WELSPECS", "ZMF", "TCRIT", "PCRIT", "ACF", "VMOL",
    "COMPDAT", "WCONPROD", "WCONINJE", "WCONHIST", "WCONINJH", "DATES", "FAULTS", "MULTFLT",
    "EQUALS", "MULTIPLY", "COPY", "PVTO", "PVDG", "GCONINJE", "WECON",
}
ARRAY_KEYWORDS = {"COORD", "ZCORN", "ACTNUM", "PERMX", "PERMY", "PERMZ", "PORO", "NTG",
                  "MULTX", "MULTY", "MULTZ", "SATNUM", "PVTNUM", "EQLNUM", "FIPNUM", "TSTEP"}
_KW = re.compile(r"^[A-Z][A-Z0-9_]{1,15}$")


def _strip(line: str) -> str:
    return line.split("--", 1)[0].split("#", 1)[0].rstrip()


def lint(text: str) -> list[dict]:
    db = keyword_db()
    diags: list[dict] = []
    open_list: tuple[str, int] | None = None
    in_array: tuple[str, int] | None = None

    def add(ln, col, length, sev, msg):
        diags.append({"line": ln, "col": col, "endCol": col + max(length, 1), "severity": sev, "message": msg})

    for ln, raw in enumerate(text.splitlines(), start=1):
        line = _strip(raw)
        s = line.strip()
        if not s:
            continue
        col = len(line) - len(line.lstrip()) + 1
        tok = s.split()

        if in_array:
            if s.endswith("/"):
                in_array = None
            continue
        if open_list:
            if s == "/":
                open_list = None
            continue

        head = tok[0].upper()
        if not _KW.match(head):
            continue  # numbers or quoted records belong to the previous keyword
        if head not in db:
            add(ln, col, len(tok[0]), "warning",
                f"{tok[0]}: NVRS-CUDA does not know this keyword. In a run deck the run stops on it unless "
                "STRICT is 0; in a field deck it is not applied and the log lists it.")
            continue
        e = db[head]
        if len(tok) == 1:
            if head in LIST_KEYWORDS:
                open_list = (head, ln)
            elif head in ARRAY_KEYWORDS:
                in_array = (head, ln)
            continue
        # Scalar assignment "KEY value" or "KEY = value"
        val = tok[2] if len(tok) >= 3 and tok[1] == "=" else tok[1]
        val = val.strip("'\"")
        allowed = e.get("values") or []
        if allowed and val not in allowed and val.upper() not in allowed:
            vcol = raw.find(val) + 1
            add(ln, vcol, len(val), "error",
                f"{head} accepts {', '.join(sorted(set(v.upper() for v in allowed)))}; got '{val}'.")
        elif not allowed and e.get("type") in ("int", "Real") and e["kind"] == "nvrs":
            try:
                float(val)
            except ValueError:
                vcol = raw.find(val) + 1
                add(ln, vcol, len(val), "error", f"{head} expects a number; got '{val}'.")

    if open_list:
        add(open_list[1], 1, len(open_list[0]), "error",
            f"{open_list[0]}: record list is not closed by a line containing only '/'.")
    if in_array:
        add(in_array[1], 1, len(in_array[0]), "error",
            f"{in_array[0]}: array data is not terminated by '/'.")
    return diags
