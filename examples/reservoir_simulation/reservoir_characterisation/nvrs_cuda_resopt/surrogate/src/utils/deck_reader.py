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
"""Generic reader of an ECLIPSE-style black-oil deck for the analytical well model (2026-12-14).

The analytical well model (utils/well_analytic.py) was written for Norne: it opens Norne's own files
by name and holds Norne's numbers (per-layer SWL, the 1 46 1 112 box, densities, KRW / KRG).  This
module reads the same quantities from ANY deck, by following the deck itself:

    INCLUDE            followed recursively, paths relative to the including file
    DIMENS / SPECGRID  grid size
    METRIC / FIELD     unit system (the analytical model supports METRIC)
    DENSITY            surface densities, region 1
    SWOF / SGOF        first table (region 1), via the PROPS text
    PVTO / PVTG / PVTW saturated tables (region 1), via the PROPS text
    array keywords     EQUALS, MULTIPLY, ADD, COPY, BOX / ENDBOX and explicit data (n*v repeats),
                       for the end points (SWL ... SOGCR and their I* imbibition copies), KRW, KRG,
                       SATNUM, PVTNUM, IMBNUM, and the vertical permeability multiplier PERMZ / PERMX
    SCHEDULE           the SCHEDULE section with its INCLUDEs, as one text file
    geometry           <deck>.EGRID, a single *.EGRID beside the deck, NVRS_EGRID, or the deck's own
                       COORD / ZCORN (corner point) or DX / DY / DZ / TOPS (Cartesian)

Every array is per cell, (nx, ny, nz), so a deck whose end points vary inside a layer is read as it is.
Unset end points take the table ends (the ECLIPSE default).  Features the analytical model does not
cover yet raise or warn here (self.unsupported), so a deck is never run on silently wrong physics.

numpy only (no torch), so it can be checked on the CPU without a GPU.

    d = DeckReader("path/to/CASE.DATA")
    d.dims, d.units, d.density, d.arrays["SWL"], d.kz_ratio, d.props_file, d.schedule_file, d.geometry()
"""
from __future__ import annotations

import os
import re
import tempfile
import warnings
from pathlib import Path

import numpy as np

SECTIONS = ("RUNSPEC", "GRID", "EDIT", "PROPS", "REGIONS", "SOLUTION", "SUMMARY", "SCHEDULE")
END_POINTS = ("SWL", "SWCR", "SWU", "SGL", "SGCR", "SGU", "SOWCR", "SOGCR")
TRACKED = set(END_POINTS) | {"I" + k for k in END_POINTS} | {"KRW", "KRG", "KRO", "SATNUM", "PVTNUM",
                                                              "IMBNUM", "PERMX", "PERMY", "PERMZ", "ACTNUM"}
NOT_COVERED = {  # keyword -> why the analytical model would be wrong with it
    "PVDO": "dead oil (PVDO) not implemented; the model reads saturated PVTO",
    "PVDG": "dry gas (PVDG) not implemented; the model reads PVTG",
    "PVCDO": "PVCDO not implemented",
    "SWFN": "SWFN/SGFN/SOF3 family not implemented; the model reads SWOF/SGOF",
    "SGFN": "SWFN/SGFN/SOF3 family not implemented; the model reads SWOF/SGOF",
    "SOF3": "SWFN/SGFN/SOF3 family not implemented; the model reads SWOF/SGOF",
    "SOF2": "SOF2 not implemented",
    "WELSEGS": "multi-segment wells not implemented",
    "WPIMULT": "WPIMULT not applied",
}


def _strip(line):
    return line.split("--")[0].rstrip()


def _tokens(text):
    """Split a line into tokens, keeping quoted strings; '3/' -> '3', '/'.  Anything after the first
    '/' is a free comment in ECLIPSE (e.g. 'SWL 0.05 1 46 1 112 5 10 / Ile 2.2') and is dropped."""
    out = []
    for m in re.finditer(r"'[^']*'|\"[^\"]*\"|/|[^\s/'\"]+", text):
        out.append(m.group(0))
        if out[-1] == "/":
            break
    return out


def _expand_repeats(tok):
    """ECLIPSE n*v -> v repeated n times; n* -> n defaults (None)."""
    out = []
    for t in tok:
        m = re.match(r"^(\d+)\*(.*)$", t)
        if m:
            out += [m[2] if m[2] else None] * int(m[1])
        else:
            out.append(t)
    return out


class DeckReader:
    def __init__(self, deck, workdir=None):
        self.deck = Path(deck).resolve()
        if not self.deck.exists():
            raise FileNotFoundError(self.deck)
        self.root = self.deck.parent
        self.workdir = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="deck_reader_"))
        self.unsupported, self.notes = [], []
        self.lines = []          # (section, line) of the whole deck with INCLUDEs expanded
        self._expand(self.deck, "RUNSPEC")
        self.keywords = {ln.split()[0].upper() for _, ln in self.lines
                         if ln.strip() and re.match(r"^[A-Za-z]", ln.strip())}
        self.dims = self._dims()
        self.units = self._units()
        self.density = self._density()
        self._check_features()
        self.arrays, self.kz_ratio = self._arrays()
        self.props_file = self._write_section("PROPS", "props_expanded.inc")
        self.schedule_file = self._write_section("SCHEDULE", "schedule_expanded.sch")
        self.n_report = self._n_report()

    # ── text ──────────────────────────────────────────────────────────────────────────────
    def _expand(self, path, section):
        """Append every line of path to self.lines, INCLUDEs expanded in place."""
        L = Path(path).read_text(errors="ignore").splitlines()
        i = 0
        while i < len(L):
            s = _strip(L[i]).strip()
            kw = s.split()[0].upper() if s else ""
            if kw in SECTIONS:
                section = kw
            if kw == "INCLUDE":
                # file name: quoted (may hold '/'), or a bare token; then the record's closing '/',
                # on the same line or a later one
                j, name, closed = i + 1, None, False
                rest = s[len("INCLUDE"):].strip()
                pending = [rest] if rest else []
                while not closed:
                    if pending:
                        t = pending.pop()
                    elif j < len(L):
                        t = _strip(L[j]).strip()
                        j += 1
                    else:
                        break
                    if not t:
                        continue
                    if name is None:
                        m = re.match(r"^'([^']+)'|^\"([^\"]+)\"|^([^\s/]+)", t)
                        if not m:
                            continue
                        name = next(g for g in m.groups() if g)
                        t = t[m.end():]
                    if "/" in t:
                        closed = True
                if name is None:
                    raise ValueError(f"INCLUDE without a file name in {path}")
                inc = (Path(path).parent / name)
                if not inc.exists():
                    inc = self.root / name
                if not inc.exists():
                    raise FileNotFoundError(f"INCLUDE '{name}' (from {path}) not found")
                section = self._expand(inc, section)
                i = j
                continue
            self.lines.append((section, L[i]))
            i += 1
        return section

    def _section_text(self, section):
        return [ln for s, ln in self.lines if s == section]

    def _write_section(self, section, name):
        p = self.workdir / name
        p.write_text("\n".join(self._section_text(section)) + "\n")
        return p

    def _records(self, kw, section=None):
        """Records of every occurrence of keyword kw: list over occurrences of list of token lists."""
        L = [ln for s, ln in self.lines if section is None or s == section]
        occ, i = [], 0
        while i < len(L):
            s = _strip(L[i]).strip()
            if s and s.split()[0].upper() == kw:
                recs, cur, i = [], [], i + 1
                while i < len(L):
                    t = _strip(L[i]).strip()
                    i += 1
                    if not t:
                        continue
                    if re.match(r"^[A-Za-z]{2,}", t) and not cur and t.split()[0].upper() in self._all_kw():
                        i -= 1
                        break
                    tok = _tokens(t)
                    if tok == ["/"] and not cur:
                        break
                    for x in tok:
                        if x == "/":
                            recs.append(cur)
                            cur = []
                        else:
                            cur.append(x.strip("'\""))
                occ.append(recs)
                continue
            i += 1
        return occ

    def _all_kw(self):
        if not hasattr(self, "_kwset"):
            self._kwset = {"EQUALS", "MULTIPLY", "ADD", "COPY", "BOX", "ENDBOX", "INCLUDE", "DENSITY",
                           "SWOF", "SGOF", "PVTO", "PVTG", "PVTW", "ROCK", "DIMENS", "SPECGRID"} | set(SECTIONS)
        return self._kwset

    # ── scalars ───────────────────────────────────────────────────────────────────────────
    def _dims(self):
        for kw in ("DIMENS", "SPECGRID"):
            occ = self._records(kw)
            if occ and occ[0]:
                return tuple(int(v) for v in occ[0][0][:3])
        raise ValueError("no DIMENS or SPECGRID in the deck")

    def _units(self):
        for u in ("METRIC", "FIELD", "LAB", "PVT-M"):
            if u in self.keywords:
                return u
        return "METRIC"

    def _density(self):
        occ = self._records("DENSITY")
        if not occ or not occ[0]:
            self.notes.append("no DENSITY: ECLIPSE defaults 600 / 999.014 / 1 kg/m3")
            return (600.0, 999.014, 1.0)
        r = _expand_repeats(occ[0][0])
        dflt = (600.0, 999.014, 1.0)
        return tuple(float(r[q]) if q < len(r) and r[q] is not None else dflt[q] for q in range(3))

    def _check_features(self):
        if self.units != "METRIC":
            self.unsupported.append(f"{self.units} units: the analytical model is METRIC only")
        for kw, why in NOT_COVERED.items():
            if kw in self.keywords:
                self.unsupported.append(why)
        for kw in ("DISGAS", "VAPOIL", "OIL", "WATER", "GAS"):
            if kw not in self.keywords:
                self.notes.append(f"{kw} absent: the model assumes three phases with DISGAS and VAPOIL")

    def _n_report(self):
        n = 0
        for recs in self._records("DATES", "SCHEDULE"):
            n += sum(1 for r in recs if r)
        for recs in self._records("TSTEP", "SCHEDULE"):
            for r in recs:
                n += len([x for x in _expand_repeats(r)])
        return n

    # ── arrays ────────────────────────────────────────────────────────────────────────────
    def _arrays(self):
        nx, ny, nz = self.dims
        full = (1, nx, 1, ny, 1, nz)
        A = {}
        kz = None              # PERMZ / PERMX, tracked symbolically through COPY / MULTIPLY
        ky_own = False         # PERMY set by its own data or EQUALS (not a copy of PERMX)
        permx = None           # explicit PERMX data, only needed if PERMZ is set by value
        box = list(full)
        L = [(s, _strip(ln)) for s, ln in self.lines]

        def sl(b):
            i1, i2, j1, j2, k1, k2 = (int(v) for v in b)
            return slice(i1 - 1, i2), slice(j1 - 1, j2), slice(k1 - 1, k2)

        def get(name):
            if name not in A:
                A[name] = np.full((nx, ny, nz), np.nan)
            return A[name]

        def box_of(tok, n0, prev):
            b = list(prev)
            for q in range(6):
                if n0 + q < len(tok) and tok[n0 + q] is not None:
                    b[q] = int(tok[n0 + q])
            return b

        i = 0
        while i < len(L):
            sec, s = L[i]
            s = s.strip()
            i += 1
            if not s:
                continue
            kw = s.split()[0].upper().strip("'\"")
            if kw == "BOX":
                recs = self._read_until_slash(L, i)
                i = recs[1]
                box = [int(v) for v in _expand_repeats(recs[0][0])[:6]]
                continue
            if kw == "ENDBOX":
                box = list(full)
                continue
            if kw in ("EQUALS", "MULTIPLY", "ADD", "COPY") and sec != "SCHEDULE":
                recs, i = self._read_records(L, i)
                prev = list(box)
                for r in recs:
                    r = _expand_repeats([x.strip("'\"") for x in r])
                    if not r:
                        continue
                    name = r[0].upper()
                    if kw == "COPY":
                        dst = r[1].upper()
                        b = box_of(r, 2, prev)
                        prev = b
                        if name == "PERMX" and dst == "PERMZ":
                            kz = np.ones((nx, ny, nz)) if kz is None else kz
                            kz[sl(b)] = 1.0
                        if name in TRACKED or dst in TRACKED:
                            get(dst)[sl(b)] = get(name)[sl(b)]
                        continue
                    val = float(r[1])
                    b = box_of(r, 2, prev)
                    prev = b
                    if name == "PERMZ":
                        if kw == "MULTIPLY":
                            kz = np.ones((nx, ny, nz)) if kz is None else kz
                            kz[sl(b)] *= val
                        elif kw == "EQUALS":
                            kz = np.ones((nx, ny, nz)) if kz is None else kz
                            if permx is None:
                                self.notes.append("PERMZ set by value without PERMX data: kz ratio left 1")
                            else:
                                kz[sl(b)] = val / np.maximum(permx[sl(b)], 1e-12)
                    if name == "PERMY" and kw == "EQUALS":
                        ky_own = True
                    if name not in TRACKED:
                        continue
                    a = get(name)
                    if kw == "EQUALS":
                        a[sl(b)] = val
                    elif kw == "MULTIPLY":
                        a[sl(b)] *= val
                    else:
                        a[sl(b)] += val
                continue
            if kw in TRACKED and sec in ("GRID", "PROPS", "REGIONS", "EDIT") and len(s.split()) == 1:
                vals, i = self._read_values(L, i)
                bi = sl(box)
                shp = tuple(x.stop - x.start for x in bi)
                if len(vals) == int(np.prod(shp)):
                    v = np.asarray(vals, float).reshape(shp[::-1]).transpose(2, 1, 0)  # file order: I fastest
                    if kw == "PERMY":
                        ky_own = True
                    if kw == "PERMX":
                        permx = np.full((nx, ny, nz), np.nan) if permx is None else permx
                        permx[bi] = v
                    get(kw)[bi] = v
                    if kw == "PERMZ":
                        if permx is not None:
                            kz = np.ones((nx, ny, nz)) if kz is None else kz
                            kz[bi] = v / np.maximum(permx[bi], 1e-12)
                        else:
                            self.notes.append("PERMZ data without PERMX data: kz ratio left 1")
                else:
                    self.notes.append(f"{kw}: {len(vals)} values for a box of {int(np.prod(shp))}, skipped")
                continue
        if kz is None:
            kz = np.ones((nx, ny, nz))
            self.notes.append("no PERMZ: kz = kx")
        if ky_own:
            self.notes.append("PERMY given by value: the analytical model uses ky = kx")
        for k in ("SATNUM", "PVTNUM"):
            if k in A:
                u = np.unique(A[k][~np.isnan(A[k])])
                if len(u) > 1:
                    self.unsupported.append(f"{k} has {len(u)} regions: the model uses region 1 tables")
        return A, kz

    @staticmethod
    def _read_records(L, i):
        recs, cur = [], []
        while i < len(L):
            t = L[i][1].strip()
            i += 1
            if not t:
                continue
            tok = _tokens(t)
            if tok == ["/"] and not cur:
                break
            for x in tok:
                if x == "/":
                    recs.append(cur)
                    cur = []
                else:
                    cur.append(x)
        return recs, i

    @staticmethod
    def _read_until_slash(L, i):
        recs, i = DeckReader._read_records_one(L, i)
        return recs, i

    @staticmethod
    def _read_records_one(L, i):
        cur = []
        while i < len(L):
            t = L[i][1].strip()
            i += 1
            if not t:
                continue
            for x in _tokens(t):
                if x == "/":
                    return [cur], i
                cur.append(x)
        return [cur], i

    @staticmethod
    def _read_values(L, i):
        vals = []
        while i < len(L):
            t = L[i][1].strip()
            i += 1
            if not t:
                continue
            done = "/" in t
            for x in _expand_repeats([v for v in _tokens(t) if v != "/"]):
                vals.append(float(x) if x is not None else np.nan)
            if done:
                break
        return vals, i

    # ── end points with ECLIPSE defaults ──────────────────────────────────────────────────
    def end_points(self, table_ends):
        """Per-cell drainage and imbibition end points (nx, ny, nz); unset cells take the table ends
        (table_ends: rate_split_check.table_ends of the region-1 SWOF / SGOF); I* default to drainage."""
        dflt = {"SWL": table_ends["sw_lo"], "SWCR": table_ends["sw_cr"], "SWU": table_ends["sw_up"],
                "SGL": table_ends["sg_lo"], "SGCR": table_ends["sg_cr"], "SGU": table_ends["sg_up"],
                "SOWCR": table_ends["so_wcr"], "SOGCR": table_ends["so_gcr"]}
        shp = self.dims
        d, im = {}, {}
        for k in END_POINTS:
            a = self.arrays.get(k, np.full(shp, np.nan))
            d[k] = np.where(np.isnan(a), dflt[k], a)
        for k in END_POINTS:
            a = self.arrays.get("I" + k, np.full(shp, np.nan))
            im[k] = np.where(np.isnan(a), d[k], a)
        return d, im

    def kr_max(self, kw, table_max):
        a = self.arrays.get(kw, np.full(self.dims, np.nan))
        return np.where(np.isnan(a), table_max, a)

    # ── geometry ──────────────────────────────────────────────────────────────────────────
    def egrid_path(self, explicit=None):
        cands = [explicit, os.environ.get("NVRS_EGRID"), self.root / (self.deck.stem + ".EGRID")]
        cands += sorted(self.root.glob("*.EGRID")) if len(list(self.root.glob("*.EGRID"))) == 1 else []
        for c in cands:
            if c and Path(c).exists():
                return Path(c)
        return None

    def geometry(self, egrid=None):
        """(dx, dy, dz, actnum, zc) per cell, NVRS-CUDA's corner-point extents (peaceman_check.cell_sizes)."""
        p = self.egrid_path(egrid)
        if p is not None:
            from peaceman_check import cell_sizes
            self.notes.append(f"geometry from {p.name}")
            return cell_sizes(p)
        nx, ny, nz = self.dims
        coord, zcorn = self._raw_array("COORD"), self._raw_array("ZCORN")
        act = self._raw_array("ACTNUM")
        act = np.ones((nx, ny, nz), int) if act is None else \
            np.asarray(act).reshape(nz, ny, nx).transpose(2, 1, 0).astype(int)
        if coord is not None and zcorn is not None:
            self.notes.append("geometry from the deck COORD / ZCORN")
            return corner_point_sizes(np.asarray(coord), np.asarray(zcorn), act, nx, ny, nz)
        dx, dy, dz, tops = (self._raw_array(k) for k in ("DX", "DY", "DZ", "TOPS"))
        if dx is not None and dy is not None and dz is not None:
            self.notes.append("geometry from the deck DX / DY / DZ / TOPS")
            f = lambda a: np.asarray(a, float).reshape(nz, ny, nx).transpose(2, 1, 0)  # noqa: E731
            DX, DY, DZ = f(dx), f(dy), f(dz)
            if tops is not None and len(tops) >= nx * ny:
                t0 = np.asarray(tops[:nx * ny], float).reshape(ny, nx).T
                top = t0[..., None] + np.concatenate([np.zeros((nx, ny, 1)), np.cumsum(DZ, 2)[..., :-1]], 2)
            else:
                top = np.cumsum(DZ, 2) - DZ
            return DX, DY, DZ, act, top + 0.5 * DZ
        raise ValueError("no grid geometry: give an EGRID (NVRS_EGRID) or COORD / ZCORN or DX / DY / DZ")

    def _raw_array(self, kw):
        L = [(s, _strip(ln)) for s, ln in self.lines]
        for n, (s, t) in enumerate(L):
            if t.strip().upper() == kw:
                vals, _ = self._read_values(L, n + 1)
                return vals
        return None

    def report(self):
        return {"deck": str(self.deck), "dims": self.dims, "units": self.units, "density": self.density,
                "n_report": self.n_report, "unsupported": self.unsupported, "notes": self.notes}


def corner_point_sizes(coord, zcorn, act, nx, ny, nz):
    """peaceman_check.cell_sizes on COORD / ZCORN arrays read from a deck instead of an EGRID."""
    coord = np.asarray(coord, float).reshape(ny + 1, nx + 1, 6)
    zc = np.asarray(zcorn, float).reshape(2 * nz, 2 * ny, 2 * nx)
    I, J, K = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    V = np.zeros((8, nx, ny, nz, 3))
    for c in range(8):
        a, b, cc = c & 1, (c >> 1) & 1, (c >> 2) & 1
        z = zc[2 * K + cc, 2 * J + b, 2 * I + a]
        pil = coord[J + b, I + a]
        x1, y1, z1, x2, y2, z2 = (pil[..., q] for q in range(6))
        dz_ = np.where(np.abs(z2 - z1) > 1e-9, z2 - z1, 1.0)
        f = np.where(np.abs(z2 - z1) > 1e-9, (z - z1) / dz_, 0.0)
        V[c] = np.stack([x1 + f * (x2 - x1), y1 + f * (y2 - y1), z], -1)
    ln = lambda d: np.sqrt((d ** 2).sum(-1))  # noqa: E731
    ex = sum(ln(V[c | 1] - V[c]) for c in range(8) if not c & 1) / 4
    ey = sum(ln(V[c | 2] - V[c]) for c in range(8) if not c & 2) / 4
    zt = sum(V[c][..., 2] for c in range(8) if not c & 4) / 4
    zb = sum(V[c][..., 2] for c in range(8) if c & 4) / 4
    return ex, ey, np.abs(zb - zt), act, 0.5 * (zt + zb)
