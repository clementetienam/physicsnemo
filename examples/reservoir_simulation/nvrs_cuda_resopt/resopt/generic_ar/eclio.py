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

"""Readers for the ECLIPSE-format output NVRS-CUDA writes (EGRID, INIT, UNRST, SMSPEC/UNSMRY)
and for the COMPDAT records of the deck.  No dependency on the Norne-specific code.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_DT = {"INTE": ">i4", "REAL": ">f4", "DOUB": ">f8", "LOGI": ">i4", "CHAR": "S8"}


def read_records(path: Path):
    """Yield (keyword, array) from an unformatted big-endian ECLIPSE file."""
    data = Path(path).read_bytes()
    i = 0
    while i + 24 <= len(data):
        kw = data[i + 4:i + 12].decode(errors="replace").strip()
        (cnt,) = struct.unpack(">i", data[i + 12:i + 16])
        typ = data[i + 16:i + 20].decode(errors="replace")
        i += 24
        if typ == "MESS" or cnt == 0:
            yield kw, np.array([])
            continue
        if typ.startswith("C0"):
            dtype, item = f"S{int(typ[1:])}", int(typ[1:])
        else:
            dtype = _DT.get(typ, ">i4")
            item = np.dtype(dtype).itemsize
        chunks, got = [], 0
        while got < cnt:
            (blk,) = struct.unpack(">i", data[i:i + 4])
            chunks.append(data[i + 4:i + 4 + blk])
            i += 8 + blk
            got += blk // item
        arr = np.frombuffer(b"".join(chunks), dtype=dtype)[:cnt]
        if typ in ("REAL", "DOUB"):
            arr = arr.astype(np.float64)
        elif typ in ("INTE", "LOGI"):
            arr = arr.astype(np.int64)
        else:
            arr = np.char.strip(arr.astype(str))
        yield kw, arr


@dataclass
class Grid:
    nx: int
    ny: int
    nz: int
    actnum: np.ndarray  # (ncell,) bool, ECLIPSE order (i fastest)

    @property
    def ncell(self):
        return self.nx * self.ny * self.nz

    @property
    def nactive(self):
        return int(self.actnum.sum())

    def to_grid(self, v, fill=0.0):
        """Active-cell or full-grid vector -> (nz, nx, ny) array."""
        v = np.asarray(v)
        if v.size == self.nactive and self.nactive != self.ncell:
            full = np.full(self.ncell, fill, dtype=np.float32)
            full[self.actnum] = v
            v = full
        return v.reshape(self.nz, self.ny, self.nx).transpose(0, 2, 1).astype(np.float32)

    def to_active(self, g):
        return np.asarray(g).transpose(0, 2, 1).reshape(-1)[self.actnum]


def read_egrid(path: Path) -> Grid:
    head, act = None, None
    for kw, a in read_records(path):
        if kw == "GRIDHEAD":
            head = a
        elif kw == "ACTNUM":
            act = a
    nx, ny, nz = (int(x) for x in head[1:4])
    actnum = (act > 0) if act is not None else np.ones(nx * ny * nz, bool)
    return Grid(nx, ny, nz, actnum)


def read_init(path: Path, keys=("PORO", "PERMX", "PERMY", "PERMZ", "DEPTH", "PORV", "NTG")) -> dict:
    return {kw: a for kw, a in read_records(path) if kw in keys}


@dataclass
class Restart:
    t: np.ndarray  # (nrep,) days
    fields: dict = field(default_factory=dict)  # name -> (nrep, nactive)


def read_unrst(path: Path, keys=("PRESSURE", "SWAT", "SGAS")) -> Restart:
    t, f = [], {k: [] for k in keys}
    for kw, a in read_records(path):
        if kw == "DOUBHEAD":
            t.append(float(a[0]))
        elif kw in f:
            f[kw].append(a.astype(np.float32))
    n = min([len(t)] + [len(v) for v in f.values() if v])
    return Restart(np.array(t[:n]), {k: np.array(v[:n]) for k, v in f.items() if v})


@dataclass
class Summary:
    t: np.ndarray
    vectors: dict  # (keyword, well) -> (nt,)


def read_summary(smspec: Path, unsmry: Path) -> Summary:
    kws, names, units = None, None, None
    for kw, a in read_records(smspec):
        if kw == "KEYWORDS":
            kws = list(a)
        elif kw in ("WGNAMES", "NAMES"):
            names = list(a)
    rows = [a for kw, a in read_records(unsmry) if kw == "PARAMS"]
    P = np.array(rows) if rows else np.zeros((0, len(kws)))
    vec = {}
    ti = kws.index("TIME") if "TIME" in kws else None
    for c, (k, w) in enumerate(zip(kws, names)):
        vec[(k, w if w not in (":+:+:+:+", "") else "FIELD")] = P[:, c]
    return Summary(P[:, ti] if ti is not None else np.arange(len(P), dtype=float), vec)


@dataclass
class Completion:
    well: str
    i: int
    j: int
    k1: int
    k2: int


def _expand(path: Path, seen=None):
    seen = seen or set()
    path = path.resolve()
    if path in seen or not path.exists():
        return []
    seen.add(path)
    out, lines, i = [], path.read_text(errors="replace").splitlines(), 0
    while i < len(lines):
        s = lines[i].split("--", 1)[0].strip()
        if s.upper() == "INCLUDE":
            j = i + 1
            while j < len(lines) and not lines[j].split("--", 1)[0].strip():
                j += 1
            inc = lines[j].split("--", 1)[0].strip().rstrip("/").strip().strip("'\"")
            out += _expand(path.parent / inc, seen)
            i = j + 1
            continue
        out.append(lines[i])
        i += 1
    return out


def _nvrs_wells(lines) -> list[Completion]:
    """NVRS-CUDA's own WELLS records (I J TYPE RATE RW SKIN PWF PERF NAME): a vertical
    well over every layer (PERF all) or the bottom layer only (PERF last)."""
    nz, out, k = 1, [], 0
    for ln in lines:
        s = ln.split("--", 1)[0].split()
        if len(s) >= 2 and s[0].upper() == "NZ":
            nz = int(float(s[1]))
    while k < len(lines):
        if lines[k].split("--", 1)[0].strip().upper() == "WELLS":
            k += 1
            while k < len(lines):
                s = lines[k].split("--", 1)[0].split()
                k += 1
                if not s:
                    continue
                if s[0] == "/":
                    break
                try:
                    i, j, typ = int(s[0]), int(s[1]), int(s[2])
                except (ValueError, IndexError):
                    break
                perf = s[7].lower() if len(s) > 7 else "all"
                name = s[8] if len(s) > 8 else ("I" if typ > 0 else "P") + str(len(out))
                k1 = nz if perf == "last" else 1
                out.append(Completion(name, i, j, k1, nz))
        else:
            k += 1
    return out


def read_compdat(deck: Path) -> list[Completion]:
    """COMPDAT records (1-based I J K1 K2) from the deck and its INCLUDEs.
    I/J defaulted (1*, or 0) are taken from the WELSPECS head location.  A native
    NVRS deck (WELLS records, no COMPDAT) gives its vertical wells instead."""
    lines = _expand(Path(deck))
    if not any(ln.split("--", 1)[0].strip().upper() == "COMPDAT" for ln in lines):
        return _nvrs_wells(lines)
    heads, comps = {}, []
    k = 0
    while k < len(lines):
        kw = lines[k].split("--", 1)[0].strip().upper()
        if kw in ("WELSPECS", "COMPDAT"):
            k += 1
            while k < len(lines):
                s = lines[k].split("--", 1)[0].strip()
                k += 1
                if not s:
                    continue
                if s == "/":
                    break
                tok = re.findall(r"'[^']*'|\S+", s.rstrip("/"))
                name = tok[0].strip("'")
                if kw == "WELSPECS":
                    try:
                        heads[name] = (int(tok[2]), int(tok[3]))
                    except (ValueError, IndexError):
                        pass
                else:
                    def num(x, d):
                        try:
                            return int(x)
                        except ValueError:
                            return d
                    hi, hj = heads.get(name, (0, 0))
                    i = num(tok[1], 0) or hi
                    j = num(tok[2], 0) or hj
                    k1 = num(tok[3], 1)
                    k2 = num(tok[4], k1)
                    if "*" in name:
                        continue  # well-name templates are not expanded here
                    comps.append(Completion(name, i, j, k1, k2))
            continue
        k += 1
    return comps


def find_outputs(run_dir: Path) -> dict:
    """Locate EGRID/INIT/UNRST/SMSPEC/UNSMRY (any case name) under an NVRS OUTDIR."""
    out = {}
    for ext in ("EGRID", "INIT", "UNRST", "SMSPEC", "UNSMRY"):
        f = next(Path(run_dir).rglob(f"*.{ext}"), None)
        if f is not None:
            out[ext] = f
    return out


# ------------------------------------------------------------------ well controls (targets)
BAR_TO_PSI = 14.5038
SM3_TO_STB = 6.28981
PROD_BHP_DEFAULT = 14.6959  # psia: ECLIPSE's default producer BHP limit (1 atm)
INJ_BHP_DEFAULT = 1.0e5     # psia: ECLIPSE's default injector BHP limit


@dataclass
class WellCtl:
    """One well's control for a schedule interval, in FIELD units (stb/day, psia) -- the
    units NVRS-CUDA writes its summary in.  ``target`` is the rate the deck asks for
    (liquid for an LRAT producer, oil for ORAT, surface water/gas for an injector; 0 on
    BHP control); ``bhp`` is the BHP limit (or the BHP target on BHP control)."""
    kind: str    # "PROD" | "INJ"
    mode: str    # LRAT, ORAT, WRAT, GRAT, RESV, BHP (producers); RATE, RESV, BHP (injectors)
    target: float
    bhp: float
    open: bool = True


def _defaults(tok):
    """Expand ECLIPSE n* defaults into explicit None entries."""
    out = []
    for t in tok:
        m = re.fullmatch(r"(\d*)\*", t)
        if m:
            out += [None] * (int(m.group(1)) if m.group(1) else 1)
        else:
            out.append(t.strip("'\""))
    return out


def _fnum(x, d):
    try:
        return float(x) if x is not None else d
    except ValueError:
        return d


def read_schedule(deck: Path):
    """The deck's well controls per TSTEP interval: [(t0, t1, {well: WellCtl})] in days.

    Controls carry over between TSTEP blocks until a WCONPROD/WCONINJE record changes them,
    as in the simulator.  METRIC decks are converted to FIELD units (psia, stb/day).
    DATES-only schedules are not handled (TSTEP is what resopt's decks use)."""
    lines = _expand(Path(deck))
    metric = any(ln.split("--", 1)[0].strip().upper() == "METRIC" for ln in lines)
    fp, fq = (BAR_TO_PSI, SM3_TO_STB) if metric else (1.0, 1.0)
    cur: dict[str, WellCtl] = {}
    out, t = [], 0.0
    k = 0
    while k < len(lines):
        kw = lines[k].split("--", 1)[0].strip().upper()
        if kw in ("WCONPROD", "WCONINJE", "TSTEP", "WCONHIST", "WCONINJH"):
            k += 1
            vals = []
            while k < len(lines):
                s = lines[k].split("--", 1)[0].strip()
                k += 1
                if not s:
                    continue
                if s == "/":
                    break
                tok = _defaults(re.findall(r"'[^']*'|\S+", s.rstrip("/").strip()))
                if kw == "TSTEP":
                    for x in s.rstrip("/").split():
                        n, _, v = x.partition("*")
                        vals += [float(v)] * int(n) if v else [float(n)]
                    if s.endswith("/"):
                        break
                    continue
                if not tok:
                    continue
                name = tok[0]
                g = lambda i: tok[i] if i < len(tok) else None  # noqa: E731
                if kw in ("WCONPROD", "WCONHIST"):
                    mode = (g(2) or "ORAT").upper()
                    col = {"ORAT": 3, "WRAT": 4, "GRAT": 5, "LRAT": 6, "RESV": 7}.get(mode)
                    tgt = _fnum(g(col), 0.0) * (fq if mode != "GRAT" else (0.0353147 if metric else 1.0)) if col else 0.0
                    if kw == "WCONHIST":  # observed rates: liquid target = oil + water
                        tgt = (_fnum(g(3), 0.0) + _fnum(g(4), 0.0)) * fq
                        mode = "LRAT"
                    cur[name] = WellCtl("PROD", mode, tgt, _fnum(g(8), PROD_BHP_DEFAULT / fp) * fp,
                                        (g(1) or "OPEN").upper() == "OPEN")
                else:
                    mode = (g(3) or "RATE").upper()
                    tgt = _fnum(g(4), 0.0) * fq if mode in ("RATE", "RESV") else 0.0
                    cur[name] = WellCtl("INJ", mode, tgt, _fnum(g(6), INJ_BHP_DEFAULT / fp) * fp,
                                        (g(2) or "OPEN").upper() == "OPEN")
            for dt in vals:
                out.append((t, t + dt, {w: WellCtl(**c.__dict__) for w, c in cur.items()}))
                t += dt
            continue
        k += 1
    return out
