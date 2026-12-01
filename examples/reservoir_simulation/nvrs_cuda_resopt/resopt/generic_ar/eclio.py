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


def read_compdat(deck: Path) -> list[Completion]:
    """COMPDAT records (1-based I J K1 K2) from the deck and its INCLUDEs.
    I/J defaulted (1*, or 0) are taken from the WELSPECS head location."""
    lines = _expand(Path(deck))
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
