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
"""A CMG IMEX input file (.dat) -> the two decks NVRS-CUDA reads: a field deck in Eclipse format and a run deck.

    python cmg_to_deck.py model.dat out_folder [NAME]

It reads the .dat INPUT of IMEX.  Result files (.sr3, .irf, .mrf) hold no complete input and are not read.
Supported: black oil; Cartesian grids (CART, VARI) and corner-point grids (COORD, ZCORN); arrays given with CON, IVAR, JVAR,
KVAR, ALL, IJK or EQUALSI; one PVT table, one rock type; gravity equilibrium; wells with PERF on GEOMETRY or KH; rate and
bottom-hole pressure constraints; dates.  A keyword that would change the answer and is not converted stops the program with its
name and line.  Keywords for numerics and output are left out, and listed.  Units: SI or FIELD in, METRIC out.
"""
import datetime
import math
import re
import sys
from pathlib import Path

import numpy as np

# no influence on the reservoir described: numerical control, output, titles
LEFT_OUT = """RESULTS TITLE1 TITLE2 TITLE3 CASEID WRST OUTPRN OUTSRF RESTART_SR2 WPRN WSRF DIM MAXERROR PRNTORIENT CHECKONLY NUMERICAL DTMAX
DTMIN DTWELL NORTH ITERMAX NEWTONCYC NCUTS MAXCHANGE CONVERGE AIM SDEGREE SORDER PRECC RUN STOP AIMWELL AIMSET MONITOR PIVOT
SOLVER PNTHRDS NORM MAXSTEPS CORNER-TOL INVENTORY-CHECK GROUP HEAD-METHOD PRESSCONV RANGECHECK FILENAMES INTERRUPT""".split()
SECTIONS = {"NUMERICAL"}  # everything up to RUN is numerics
QUALIFIERS = {"CON", "IVAR", "JVAR", "KVAR", "ALL", "IJK", "EQUALSI"}
OPS = {"STO": "ORAT", "STW": "WRAT", "STG": "GRAT", "STL": "LRAT", "BHP": "BHP"}


class Problem(SystemExit):
    def __init__(self, line, text):
        super().__init__(f"line {line}: {text}" if line else text)


class Tokens:
    """free-format tokens with their line numbers; ** starts a comment, a leading * marks a keyword"""

    def __init__(self, path):
        self.t, self.i = [], 0
        self.read(Path(path), 0)

    def read(self, path, depth):
        if depth > 8:
            raise Problem(0, f"INCLUDE files nested too deeply at {path}")
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for n, raw in enumerate(lines, 1):
            found = [m.group(0) for m in re.finditer(r"'[^']*'|\"[^\"]*\"|\*\*.*|[^\s'\"]+", raw)]
            words = []
            for w in found:
                if w.startswith("**"):
                    break
                words.append(w)
            if words and words[0].lstrip("*").upper() == "INCLUDE":
                self.read(path.parent / words[1].strip("'\""), depth + 1)
                continue
            for k, w in enumerate(words):
                quoted = w[0] in "'\""
                key = not quoted and re.match(r"\*?[A-Za-z]", w) is not None
                self.t.append((w.strip("'\"") if quoted else w.lstrip("*").upper() if key else w, "key" if key else "text" if quoted else "num", n, k == 0))

    def peek(self, kind=None, ahead=0):
        if self.i + ahead >= len(self.t):
            return None
        x = self.t[self.i + ahead]
        return x[0] if kind is None or x[1] == kind else None

    def next(self):
        self.i += 1
        return self.t[self.i - 1]

    @property
    def line(self):
        return self.t[min(self.i, len(self.t) - 1)][2] if self.t else 0

    def word(self, *allowed):
        """the next keyword if it is one of these"""
        w = self.peek("key")
        if w in allowed:
            self.i += 1
            return w
        return None

    def number(self):
        w, kind, n, _ = self.next()
        try:
            return float(w.replace("D", "E").replace("d", "e"))
        except ValueError:
            raise Problem(n, f"a number was expected, found {w}") from None

    def numbers(self, count=None):
        """numbers with repeats (10*0.3), up to the next keyword"""
        out = []
        while self.peek("num") is not None and (count is None or len(out) < count):
            w, _, n, _ = self.next()
            try:
                if "*" in w:
                    a, b = w.split("*")
                    out += [float(b)] * int(a)
                else:
                    out.append(float(w))
            except ValueError:
                raise Problem(n, f"a number was expected, found {w}") from None
        if count is not None and len(out) != count:
            raise Problem(self.line, f"{count} numbers expected, {len(out)} found")
        return np.array(out)

    def row(self):
        """the numbers that remain on this line"""
        out, n = [], self.line
        while self.peek("num") is not None and self.line == n:
            out.append(self.number())
        return out


def span(tokens, n):
    """an index or a range 1:5, from 1"""
    w, _, line, _ = tokens.next()
    try:
        a, *b = (int(v) for v in w.split(":"))
    except ValueError:
        raise Problem(line, f"a cell index or range was expected, found {w}") from None
    b = b[0] if b else a
    if not 1 <= a <= b <= n:
        raise Problem(line, f"index {w} is outside 1..{n}")
    return a - 1, b


class Imex:
    def __init__(self, path):
        self.f = Tokens(path)
        self.si, self.shape, self.down, self.kind = True, None, False, None
        self.a, self.left, self.notes = {}, set(), []
        self.v = dict(co=0.0, cvo=0.0, cvw=0.0, cw=0.0, cpor=0.0)
        self.density, self.swt, self.sgt, self.pvt = {}, None, None, None
        self.start, self.now, self.events, self.wells, self.number_of = None, 0.0, [], {}, {}
        self.geometry, self.ptype = None, 1
        self.read()

    # --- arrays -------------------------------------------------------------------------------------------------------------
    def array(self, name, layers=None):
        f = self.f
        ni, nj, nk = self.need_grid(name)
        nk = layers or nk
        q = f.word(*QUALIFIERS)
        if q is None:
            raise Problem(f.line, f"{name}: one of {', '.join(sorted(QUALIFIERS))} was expected, found {f.peek()}")
        old = self.a.get(name)
        if q == "CON":
            return np.full((nk, nj, ni), f.number())
        if q == "IVAR":
            return np.broadcast_to(f.numbers(ni)[None, None, :], (nk, nj, ni)).copy()
        if q == "JVAR":
            return np.broadcast_to(f.numbers(nj)[None, :, None], (nk, nj, ni)).copy()
        if q == "KVAR":
            return np.broadcast_to(f.numbers(nk)[:, None, None], (nk, nj, ni)).copy()
        if q == "ALL":
            return f.numbers(ni * nj * nk).reshape(nk, nj, ni)
        if q == "IJK":
            out = np.full((nk, nj, ni), np.nan) if old is None else old.copy()
            while f.peek("num") is not None:
                (i, i2), (j, j2), (k, k2) = span(f, ni), span(f, nj), span(f, nk)
                out[k:k2, j:j2, i:i2] = f.number()
            return out
        source = {"PERMJ": "PERMI", "PERMK": "PERMI", "DJ": "DI", "DK": "DI"}.get(name)       # EQUALSI [* c | / c | + c | - c]
        if source is None or source not in self.a:
            raise Problem(f.line, f"{name} EQUALSI has no I array before it")
        out, w = self.a[source].copy(), f.peek()
        if w and re.fullmatch(r"[*/+-]", w):
            f.next()
            c = f.number()
            out = {"*": out * c, "/": out / c, "+": out + c, "-": out - c}[w]
        elif w and re.fullmatch(r"[*/][\d.eE+-]+", w):
            f.next()
            out = out * float(w[1:]) if w[0] == "*" else out / float(w[1:])
        return out

    def need_grid(self, name):
        if self.shape is None:
            raise Problem(self.f.line, f"{name} before GRID")
        return self.shape

    # --- the file -----------------------------------------------------------------------------------------------------------
    def read(self):
        f = self.f
        skip = False
        while f.i < len(f.t):
            w, kind, n, first = f.next()
            if kind != "key":
                if skip or not first:
                    continue
                raise Problem(n, f"'{w}' does not belong to a keyword this program reads")
            if skip and w not in ("RUN", "MODEL", "ROCKFLUID", "INITIAL"):
                continue
            skip = False
            if w in SECTIONS:
                skip = True
            elif w in LEFT_OUT:
                self.left.add(w)
                while f.i < len(f.t) and f.line == n:
                    f.next()
                while f.i < len(f.t) and f.peek("key") is None and w in ("WPRN", "WSRF", "OUTPRN", "OUTSRF", "GROUP"):
                    f.next()
            elif hasattr(self, "k_" + w.lower()):
                getattr(self, "k_" + w.lower())(n)
            elif w in ("POR", "PERMI", "PERMJ", "PERMK", "NULL", "DI", "DJ", "DK", "NETGROSS", "PINCHOUTARRAY", "TRANSI", "TRANSJ", "TRANSK"):
                self.a[w] = self.array(w)
            elif w in ("CO", "CVO", "CVW", "CW", "BWI", "REFPW", "VWI", "CPOR", "PRPOR", "PVCUTOFF", "REFPRES", "REFDEPTH", "DWOC", "DGOC"):
                x = f.numbers()
                if len(x) != 1:
                    raise Problem(n, f"{w}: one value is supported, {len(x)} given")
                self.v[w.lower()] = float(x[0])
            else:
                raise Problem(n, f"{w} is not converted; the result could differ without it")

    def k_inunit(self, n):
        w = self.f.word("SI", "FIELD")
        if w is None:
            raise Problem(n, f"INUNIT {self.f.peek()}: SI and FIELD are supported")
        self.si = w == "SI"

    def k_outunit(self, n):
        self.f.next()

    def k_grid(self, n):
        self.kind = self.f.word("CART", "VARI", "CORNER")
        if self.kind is None:
            raise Problem(n, f"GRID {self.f.peek()}: CART, VARI and CORNER are supported")
        self.shape = tuple(int(v) for v in self.f.numbers(3))

    def k_kdir(self, n):
        w = self.f.word("UP", "DOWN")
        if w is None:
            raise Problem(n, "KDIR needs UP or DOWN")
        self.down = w == "DOWN"

    def k_dtop(self, n):
        ni, nj, _ = self.need_grid("DTOP")
        self.a["DTOP"] = self.array("DTOP", 1)[0] if self.f.peek("key") in QUALIFIERS else self.f.numbers(ni * nj).reshape(nj, ni)

    def k_coord(self, n):
        ni, nj, _ = self.need_grid("COORD")
        self.a["COORD"] = self.f.numbers(6 * (ni + 1) * (nj + 1))

    def k_zcorn(self, n):
        ni, nj, nk = self.need_grid("ZCORN")
        self.a["ZCORN"] = self.f.numbers(8 * ni * nj * nk)

    def k_model(self, n):
        if self.f.word("BLACKOIL") is None:
            raise Problem(n, f"MODEL {self.f.peek()}: BLACKOIL is supported")

    def k_tres(self, n):
        self.f.number()

    def k_ptype(self, n):
        x = self.array("PTYPE")
        if np.ptp(x):
            raise Problem(n, "more than one PVT region")

    def k_rtype(self, n):
        x = self.array("RTYPE")
        if np.ptp(x):
            raise Problem(n, "more than one rock type")

    def k_pvt(self, n):
        gas = self.f.word("BG", "EG", "ZG")
        if gas not in ("BG", "EG"):
            raise Problem(n, "PVT: say BG or EG for the gas column; ZG and a missing word are not converted")
        if self.f.peek("num") is not None and self.f.line == n and int(self.f.number()) != 1 or self.pvt is not None:
            raise Problem(n, "more than one PVT region")
        rows = self.table(6)
        if gas == "EG":
            rows[:, 3] = 1 / rows[:, 3]
        self.pvt = rows

    def table(self, *widths):
        rows = []
        while self.f.peek("num") is not None:
            n = self.f.line
            r = self.f.row()
            if len(r) not in widths:
                raise Problem(n, f"a table row with {' or '.join(map(str, widths))} numbers was expected, found {len(r)}")
            rows.append(r)
        if len(rows) < 2 or len({len(r) for r in rows}) > 1:
            raise Problem(self.f.line, "a table needs two or more rows of the same length")
        return np.array(rows)

    def k_density(self, n):
        w = self.f.word("OIL", "GAS", "WATER")
        if w is None:
            raise Problem(n, "DENSITY needs OIL, GAS or WATER")
        self.density[w] = self.f.number()

    def k_rockfluid(self, n):
        pass

    def k_rpt(self, n):
        if self.f.peek("num") is not None and int(self.f.number()) != 1 or self.swt is not None:
            raise Problem(n, "more than one rock type")
        if self.f.peek("key") not in ("SWT", "SGT", "SLT", "KROIL"):
            raise Problem(self.f.line, f"RPT {self.f.peek()} is not converted")

    def k_kroil(self, n):
        rule = []
        while self.f.peek("key") is not None and self.f.line == n:
            rule.append(self.f.next()[0])
        self.notes.append(f"KROIL {' '.join(rule)}: NVRS-CUDA uses its own three-phase oil rule (saturation-weighted)")

    def k_swt(self, n):
        t = self.table(3, 4)
        self.swt = np.c_[t, np.zeros(len(t))] if t.shape[1] == 3 else t

    def k_sgt(self, n):
        t = self.table(3, 4)
        self.sgt = np.c_[t, np.zeros(len(t))] if t.shape[1] == 3 else t

    def k_slt(self, n):
        self.k_sgt(n)
        self.sgt[:, 0] = np.round(1 - self.sgt[:, 0], 12)
        self.sgt = self.sgt[np.argsort(self.sgt[:, 0])]

    def k_initial(self, n):
        pass

    def k_vertical(self, n):
        w = []
        while self.f.peek("key") is not None and self.f.line == n:
            w.append(self.f.next()[0])
        if "WATER_OIL_GAS" not in w and "WATER_OIL" not in w:
            raise Problem(n, f"VERTICAL {' '.join(w)}: gravity equilibrium with WATER_OIL or WATER_OIL_GAS is supported")
        self.v["cap"] = "WATER_OIL_GAS" in w

    def k_initregion(self, n):
        if int(self.f.number()) != 1:
            raise Problem(n, "more than one initial region")

    def k_pb(self, n):
        x = self.array("PB")
        if np.ptp(x):
            raise Problem(n, "PB that varies in space")
        self.v["pb"] = float(x.flat[0])

    # --- wells --------------------------------------------------------------------------------------------------------------
    def k_date(self, n):
        y, m, d = self.f.row()
        t = datetime.datetime(int(y), int(m), int(d)) + datetime.timedelta(days=d - int(d))
        if self.start is None:
            self.start = t
        self.advance((t - self.start).total_seconds() / 86400, n)

    def k_time(self, n):
        self.advance(self.f.number(), n)

    def advance(self, t, n):
        if t < self.now:
            raise Problem(n, "dates must rise")
        if t > self.now:
            self.events.append(("STEP", t - self.now))
            self.now = t

    def names(self, n):
        """wells by name or number, up to the end of the line"""
        out = []
        while self.f.i < len(self.f.t) and self.f.line == n and self.f.peek("key") is None:
            w, kind, _, _ = self.f.next()
            name = w if kind == "text" else self.number_of.get(w)
            if name not in self.wells:
                raise Problem(n, f"well {w} was not defined")
            out.append(name)
        if not out:
            raise Problem(n, "a well name was expected")
        return out

    def k_well(self, n):
        number = self.f.next()[0] if self.f.peek("num") is not None else str(len(self.wells) + 1)
        name = self.f.next()[0]
        if self.f.line == n and self.f.i < len(self.f.t):
            raise Problem(n, f"WELL ... {self.f.peek()} is not converted; give the cells with PERF")
        self.number_of[number] = name
        self.wells[name] = dict(kind=None, fluid=None, limit={}, first=None, open=True, perf=[])

    def k_producer(self, n):
        self.current = self.names(n)
        for w in self.current:
            self.wells[w].update(kind="PRODUCER", limit={}, first=None, open=True)

    def k_injector(self, n):
        if self.f.word("MOBWEIGHT", "UNWEIGHT", "IMPLICIT", "EXPLICIT") == "MOBWEIGHT":
            self.notes.append("INJECTOR MOBWEIGHT: NVRS-CUDA weights injection by total mobility")
        self.current = self.names(n)
        for w in self.current:
            self.wells[w].update(kind="INJECTOR", limit={}, first=None, open=True)

    def k_incomp(self, n):
        w = self.f.word("WATER", "GAS")
        if w is None:
            raise Problem(n, f"INCOMP {self.f.peek()}: WATER and GAS are supported")
        for x in self.current:
            self.wells[x]["fluid"] = w

    def k_operate(self, n):
        side = self.f.word("MAX", "MIN")
        op = self.f.word(*OPS)
        if op is None:
            raise Problem(n, f"OPERATE {self.f.peek()}: {', '.join(OPS)} are supported")
        value = self.f.number()
        while self.f.i < len(self.f.t) and self.f.line == n:
            w = self.f.next()[0]
            if w not in ("CONT", "REPEAT", "CONTREPEAT"):
                raise Problem(n, f"OPERATE ... {w} is not converted")
        for x in self.current:
            q = self.wells[x]
            wrong = "MAX" if q["kind"] == "PRODUCER" else "MIN"
            if op == "BHP" and side == wrong or op != "BHP" and side == "MIN":
                raise Problem(n, f"OPERATE {side} {op} on a {q['kind'].lower()} is not converted")
            q["limit"][op] = value
            q["first"] = q["first"] or op
            self.changed(x)

    def changed(self, x):
        if self.events and self.events[-1] == ("WELL", x, None):
            self.events.pop()
        q = self.wells[x]
        same = [e for e in self.since_step() if e[0] == "SET" and e[1] == x]
        for e in same:
            self.events.remove(e)
        self.events.append(("SET", x, q["kind"], q["fluid"], dict(q["limit"]), q["first"], q["open"]))

    def since_step(self):
        out = []
        for e in reversed(self.events):
            if e[0] == "STEP":
                break
            out.append(e)
        return out

    def k_alter(self, n):
        names = self.names(self.f.line)
        for x, v in zip(names, self.f.numbers(len(names))):
            q = self.wells[x]
            if q["first"] is None:
                raise Problem(n, f"ALTER of {x} before OPERATE")
            q["limit"][q["first"]] = float(v)
            self.changed(x)

    def k_shutin(self, n):
        for x in self.names(n):
            self.wells[x]["open"] = False
            self.changed(x)

    def k_open(self, n):
        for x in self.names(n):
            self.wells[x]["open"] = True
            self.changed(x)

    def k_geometry(self, n):
        axis = self.f.word("I", "J", "K")
        if axis is None:
            raise Problem(n, "GEOMETRY needs I, J or K")
        self.geometry = (axis, *self.f.numbers(4))

    def k_perf(self, n):
        how = self.f.word("GEO", "KH")
        if how is None:
            raise Problem(n, f"PERF {self.f.peek()}: GEO and KH are supported")
        if self.geometry is None:
            raise Problem(n, "PERF before GEOMETRY")
        names, rows, reference, (ni, nj, nk) = self.names(n), [], None, self.need_grid("PERF")
        while self.f.peek("num") is not None:
            line = self.f.line
            (i, i2), (j, j2), (k, k2) = span(self.f, ni), span(self.f, nj), span(self.f, nk)
            v = self.f.number() if self.f.peek("num") is not None and self.f.line == line else None
            if v is None and how == "KH":
                raise Problem(line, "PERF KH needs a value")
            state = "OPEN"
            while self.f.i < len(self.f.t) and self.f.line == line:
                w = self.f.next()[0]
                state = "SHUT" if w == "CLOSED" else state
                if w == "REFLAYER":
                    reference = (i, j, k)
                if w not in ("OPEN", "CLOSED", "FLOW-TO", "FLOW-FROM", "SURFACE", "REFLAYER") and not re.fullmatch(r"'?\d+'?", w):
                    raise Problem(line, f"PERF ... {w} is not converted")
            rows += [(a, b, c, 1.0 if v is None else v, state) for a in range(i, i2) for b in range(j, j2) for c in range(k, k2)]
        for x in names:
            self.wells[x]["perf"] = rows
            self.wells[x].setdefault("reference", reference or rows[0][:3])        # IMEX: the first cell listed unless REFLAYER says otherwise
            self.events.append(("PERF", x, how, self.geometry, rows))

    # --- checks and output --------------------------------------------------------------------------------------------------
    def check(self):
        a, v = self.a, self.v
        geometry = ("COORD", "ZCORN") if self.kind == "CORNER" else ("DI", "DJ", "DK", "DTOP")
        missing = [k for k in (*geometry, "POR", "PERMI", "PERMJ", "PERMK") if k not in a]
        missing += [k.upper() for k in ("bwi", "refpw", "vwi", "prpor", "refpres", "refdepth", "dwoc") if k not in v]
        missing += [f"DENSITY {k}" for k in ("OIL", "GAS", "WATER") if k not in self.density]
        missing += [n for n, t in (("PVT", self.pvt), ("SWT", self.swt), ("SGT or SLT", self.sgt), ("DATE", self.start)) if t is None]
        if v.get("cap") and "dgoc" not in v:
            missing.append("DGOC")
        if not v.get("cap") and "pb" not in v:
            missing.append("PB")
        if missing:
            raise Problem(0, "missing: " + ", ".join(missing))
        if any(np.isnan(x).any() for x in a.values()):
            raise Problem(0, "IJK left cells without a value: " + ", ".join(k for k, x in a.items() if np.isnan(x).any()))
        if not self.down and (self.kind == "CORNER" or "TRANSK" in a):
            raise Problem(0, "KDIR UP with a corner-point grid or TRANSK is not converted; write the grid with KDIR DOWN")
        for x, q in self.wells.items():
            if q["kind"] is None or not q["perf"]:
                raise Problem(0, f"well {x} has no " + ("PRODUCER or INJECTOR" if q["kind"] is None else "PERF"))
            if q["kind"] == "INJECTOR" and q["fluid"] is None:
                raise Problem(0, f"injector {x} has no INCOMP")

    def units(self):
        """factors to METRIC (m, bar, sm3, kg/m3)"""
        if self.si:                    # m, kPa, sm3/day, rm3/sm3
            return dict(L=1.0, P=0.01, RS=1.0, BG=1.0, RHO=1.0, LIQ=1.0, GAS=1.0)
        return dict(L=0.3048, P=0.0689475729, RS=0.178107607, BG=0.158987295 / 0.0283168466, RHO=16.0184634, LIQ=0.158987295, GAS=0.0283168466)

    def write(self, folder, name):
        self.check()
        u, v, a = self.units(), self.v, self.a
        ni, nj, nk = self.shape
        z = (lambda x: x) if self.down else (lambda x: x[::-1])       # layer 1 on top
        layer = (lambda k: k + 1) if self.down else (lambda k: nk - k)
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)

        def block(key, x):
            t = ["%.9g" % q for q in np.ravel(x)]
            return key + "\n" + "\n".join(" " + " ".join(t[i:i + 8]) for i in range(0, len(t), 8)) + " /\n"

        rows = lambda key, x: key + "\n" + "\n".join(" " + " ".join("%.9g" % q for q in r) for r in x) + " /\n"  # noqa: E731
        g = ""
        if self.kind == "CORNER":
            g += f"SPECGRID\n {ni} {nj} {nk} 1 F /\n" + block("COORD", a["COORD"] * u["L"]) + block("ZCORN", a["ZCORN"] * u["L"])
        else:
            g += block("DX", z(a["DI"]) * u["L"]) + block("DY", z(a["DJ"]) * u["L"]) + block("DZ", z(a["DK"]) * u["L"]) + block("TOPS", a["DTOP"] * u["L"])
        g += block("PORO", z(a["POR"])) + "".join(block(e, z(a[c])) for e, c in (("PERMX", "PERMI"), ("PERMY", "PERMJ"), ("PERMZ", "PERMK")))
        g += block("NTG", z(a["NETGROSS"])) if "NETGROSS" in a else ""
        active = (z(a["NULL"]) != 0 if "NULL" in a else np.ones((nk, nj, ni), bool)) & (z(a["PINCHOUTARRAY"]) != 0 if "PINCHOUTARRAY" in a else True)
        g += block("ACTNUM", (active & (z(a["POR"]) > 0)).astype(int))
        g += "".join(block(e, z(a[c])) for e, c in (("MULTX", "TRANSI"), ("MULTY", "TRANSJ"), ("MULTZ", "TRANSK")) if c in a)
        g += f"MINPV\n {v['pvcutoff'] * u['L']**3:.9g} /\n" if "pvcutoff" in v else ""

        # fluids
        t = self.pvt * [u["P"], u["RS"], 1.0, u["BG"], 1.0, 1.0]
        co, cvo = v["co"] / u["P"], v["cvo"] / u["P"]
        top = max(t[-1, 0] * 2, t[-1, 0] + 100)
        pvto = "PVTO\n"
        for p, rs, bo, _, mo, _ in t:
            pvto += f" {rs:.9g} {p:.9g} {bo:.9g} {mo:.9g}\n      {top:.9g} {bo * math.exp(-co * (top - p)):.9g} {mo + cvo * (top - p):.9g} /\n"
        rho = {k: x * u["RHO"] for k, x in self.density.items()}
        cw, cpor = v["cw"] / u["P"], v["cpor"] / u["P"]
        props = pvto + "/\n" + rows("PVDG", t[:, [0, 3, 5]])
        props += f"PVTW\n {v['refpw'] * u['P']:.9g} {v['bwi']:.9g} {cw:.9g} {v['vwi']:.9g} {v['cvw'] / u['P'] / v['vwi']:.9g} /\n"
        props += f"DENSITY\n {rho['OIL']:.9g} {rho['WATER']:.9g} {rho['GAS']:.9g} /\nROCK\n {v['prpor'] * u['P']:.9g} {cpor:.9g} /\n"
        pc = [1, 1, 1, u["P"]]
        props += rows("SWOF", self.swt * pc) + rows("SGOF", self.sgt * pc)
        datum, pref, woc = v["refdepth"] * u["L"], v["refpres"] * u["P"], v["dwoc"] * u["L"]
        goc = v["dgoc"] * u["L"] if v.get("cap") else 0.0
        pb = v["pb"] * u["P"] if "pb" in v else pref
        rs0 = float(np.interp(min(pb, pref) if not v.get("cap") else pb, t[:, 0], t[:, 1]))
        deep = 1e4
        solution = f"EQUIL\n {datum:.9g} {pref:.9g} {woc:.9g} 0 {goc:.9g} 0 1 0 0 /\nRSVD\n 0 {rs0:.9g}\n {deep:.9g} {rs0:.9g} /\n"

        month = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()[self.start.month - 1]
        head = f"RUNSPEC\nTITLE\n {name}\nDIMENS\n {ni} {nj} {nk} /\nOIL\nWATER\nGAS\nDISGAS\nMETRIC\nSTART\n {self.start.day} '{month}' {self.start.year} /\n"
        head += f"WELLDIMS\n {len(self.wells)} {max(len(q['perf']) for q in self.wells.values())} 1 {len(self.wells)} /\n"
        (folder / f"{name}_FIELD.DATA").write_text(f"{head}GRID\n{g}PROPS\n{props}SOLUTION\n{solution}SUMMARY\nSCHEDULE\n{self.schedule(u, layer)}END\n")

        bo, bg = np.interp(pref, t[:, 0], t[:, 2]), 1 / np.interp(pref, t[:, 0], 1 / t[:, 3])
        grad = [9.80665e-5 * r for r in ((rho["OIL"] + rs0 * rho["GAS"]) / bo, rho["WATER"] / v["bwi"], rho["GAS"] / bg)]
        (folder / f"{name}.DATA").write_text(f"""-- NVRS-CUDA run deck written by cmg_to_deck.py; the reservoir is in {name}_FIELD.DATA
TITLE      {name}
FIELDDECK  {name}_FIELD.DATA
USESCHEDULE 1
REPORTDATES 1
PVTTABLES  1
FIELDSATFUNC 1
GRADOIL    {grad[0]:.6g}
GRADWATER  {grad[1]:.6g}
GRADGAS    {grad[2]:.6g}
RHOW       {rho['WATER'] / 1000:.6g}
RHOO       {rho['OIL'] / 1000:.6g}
RHOG       {rho['GAS'] / 1000:.6g}
SWCONNATE  {self.swt[0, 0]:.6g}
SWI        {self.swt[0, 0]:.6g}
SWR        {self.swt[0, 0]:.6g}
GRAVITY    1
NCOMP      3
MODEL      BLACKOIL
OUTDIR     OUTPUT
CASENAME   {name}
""" + rows("SWOF", self.swt[:, [0, 2, 1]]) + rows("SGOF", self.sgt[:, [0, 2, 1]]) + f"""CONNLIST  1
WELLXFLOW 2
WELLSCHUR 9
PVSWITCH  1
KRYLOV    FGMRES
LINTOL    1e-4
LINMAXIT  200
RESTART   80
LINSOLVER AMGX
NEWTONMAX 30
NEWTONTOL 1e-3
LINESEARCH 6
NEWTONSTALLMAX 4
OPMCONV   1
MBTOL     1e-4
CNVRELAXED 10.0
APPLEYARD 1
DPMAX     1000
DSMAX     0.15
DTGROW    2
DTMAX     30
TEND      {self.now:.9g}
ECLOUT       1
MAKECSV      1
MAKESUMMARY  1
""")

    def factor(self, how, geo, i, j, k, v, u):
        """well index as IMEX defines it: 2 pi k h ff wfrac / (ln(re/rw) + skin), re = geofac sqrt(A / (pi wfrac))"""
        axis, rw, geofac, wfrac, skin = geo
        c = lambda n: float(self.a[n][k, j, i])  # noqa: E731
        d = dict(I=c("DI"), J=c("DJ"), K=c("DK"))
        q = dict(I=c("PERMI"), J=c("PERMJ"), K=c("PERMK"))
        s, r = [x for x in "IJK" if x != axis]
        ntg = float(self.a["NETGROSS"][k, j, i]) if "NETGROSS" in self.a else 1.0
        kh = math.sqrt(q[s] * q[r]) * d[axis] * (ntg if axis == "K" else 1.0) if how == "GEO" else v
        re_ = geofac * math.sqrt(d[s] * d[r] / (math.pi * wfrac))
        low = math.log(re_ / rw) + skin
        if low <= 0:
            raise Problem(0, f"the well radius {rw} is too large for cell {i + 1} {j + 1} {k + 1}")
        return 0.00852702 * 2 * math.pi * kh * u["L"] * wfrac / low * (v if how == "GEO" else 1.0)

    def schedule(self, u, layer):
        s = "WELSPECS\n"
        for x, q in self.wells.items():
            i, j = q["perf"][0][:2]
            phase = "OIL" if q["kind"] == "PRODUCER" else q["fluid"]
            depth = "1*"
            if self.kind != "CORNER":        # bottom-hole pressure is meant at the centre of the reference cell
                a, b, c = q["reference"]
                above = self.a["DK"][:c, b, a] if self.down else self.a["DK"][c + 1:, b, a]
                depth = "%.9g" % ((self.a["DTOP"][b, a] + above.sum() + self.a["DK"][c, b, a] / 2) * u["L"])
            s += f" '{x}' 'G1' {i + 1} {j + 1} {depth} '{phase}' /\n"
        s += "/\n"
        rate = lambda op, x: x * (u["P"] if op == "BHP" else u["GAS"] if op == "STG" else u["LIQ"])  # noqa: E731
        last = None
        for e in self.events:
            if e[0] == "STEP":
                s += f"TSTEP\n {e[1]:.9g} /\n"
                last = "STEP"
            elif e[0] == "PERF":
                _, x, how, geo, rows = e
                s += "COMPDAT\n"
                for i, j, k, v, state in sorted(rows, key=lambda r: layer(r[2])):
                    cell = f" '{x}' {i + 1} {j + 1} {layer(k)} {layer(k)} '{state}' 1*"
                    axis = {"I": "X", "J": "Y", "K": "Z"}[geo[0]]
                    if self.kind == "CORNER":
                        if how == "GEO" and v != 1.0 or how == "KH" or geo[3] != 1.0:
                            raise Problem(0, f"well {x}: PERF with a factor or KH on a corner-point grid is not converted")
                        s += f"{cell} 1* {2 * geo[1] * u['L']:.9g} 1* {geo[4]:.9g} 1* '{axis}' /\n"
                    else:
                        s += f"{cell} {self.factor(how, geo, i, j, k, v, u):.9g} {2 * geo[1] * u['L']:.9g} 1* {geo[4]:.9g} 1* '{axis}' /\n"
                s += "/\n"
                last = "PERF"
            else:
                _, x, kind, fluid, limit, first, is_open = e
                item = lambda op: "%.9g" % rate(op, limit[op]) if op in limit else "1*"  # noqa: E731
                state = "OPEN" if is_open else "SHUT"
                if kind == "PRODUCER":
                    s += f"WCONPROD\n '{x}' '{state}' '{OPS[first]}' {item('STO')} {item('STW')} {item('STG')} {item('STL')} 1* {item('BHP')} /\n/\n"
                else:
                    op = "STG" if fluid == "GAS" else "STW"
                    if set(limit) - {op, "BHP"}:
                        raise Problem(0, f"injector {x}: constraint {set(limit) - {op, 'BHP'}} does not fit its fluid")
                    s += f"WCONINJE\n '{x}' '{fluid}' '{state}' '{'BHP' if first == 'BHP' else 'RATE'}' {item(op)} 1* {item('BHP')} /\n/\n"
                last = "SET"
        if self.kind == "CORNER":
            self.notes.append("bottom-hole pressures are taken at the top connection of each well")
        if last != "STEP":
            self.notes.append("changes after the last date have no effect")
        return s


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    if src.suffix.lower() in (".sr3", ".irf", ".mrf"):
        sys.exit(f"{src.name} holds results; give the .dat input file")
    name = sys.argv[3] if len(sys.argv) == 4 else re.sub(r"\W", "_", src.stem).upper()
    m = Imex(src)
    m.write(sys.argv[2], name)
    ni, nj, nk = m.shape
    print(f"{name}: {ni} x {nj} x {nk} cells, {len(m.wells)} wells, {sum(e[0] == 'STEP' for e in m.events)} report steps, {m.now:g} days")
    print(f"  {Path(sys.argv[2]) / (name + '_FIELD.DATA')}   the reservoir\n  {Path(sys.argv[2]) / (name + '.DATA')}   the run deck")
    if m.left:
        print("  left out (numerics and output): " + ", ".join(sorted(m.left)))
    for t in dict.fromkeys(m.notes):
        print("  note: " + t)


if __name__ == "__main__":
    main()
