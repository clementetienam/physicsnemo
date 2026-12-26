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
"""Run viewer for the Simulate page (2026-12-17).

Any finished (or running) NVRS-CUDA run that wrote the ECLIPSE file family is read here:
  * the corner-point grid (EGRID COORD/ZCORN/ACTNUM) as the exposed faces of the active cells inside an
    i/j/k box, for the 3-D view;
  * any cell array of the INIT file (PORO, PERMX, ...) or of a report step of the UNRST file (PRESSURE,
    SWAT, SGAS, SOIL = 1 - SWAT - SGAS, RS, ...), read record by record through an offset index, so a
    200 MB restart file is never loaded whole;
  * any summary vector (WOPR, WWPR, WWCT, WGPR, WBHP, FOPR, ...) of the SMSPEC/UNSMRY pair.
A new run is launched from a deck with extra wells (added to the field schedule, history kept) and its own
end time, through the same NVRS command as the Simulate card.
"""
from __future__ import annotations

import os
import re
import struct
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException, Response

from resopt import paths

router = APIRouter()
_DT = {"INTE": ">i4", "REAL": ">f4", "DOUB": ">f8", "LOGI": ">i4"}
_SKIP_DIRS = {"data", "MODELS", "mlruns", "frames", "panels", "outputs", "__pycache__", "_fig", "field"}
_LOCK = threading.Lock()
_CACHE: dict = {}


# ------------------------------------------------------------------ binary ECLIPSE records, by offset
def _index(path: Path) -> list[tuple[str, int, str, int]]:
    """[(keyword, count, type, offset of the first data block)] of an unformatted ECLIPSE file, cached
    on the file's size and mtime (a running simulation keeps appending report steps)."""
    st = path.stat()
    key = ("idx", str(path))
    hit = _CACHE.get(key)
    if hit and hit[0] == (st.st_size, st.st_mtime) :
        return hit[1]
    out, start = [], 0
    if hit and st.st_size > hit[0][0]:  # the file grew: index only the new part
        out, start = list(hit[1]), hit[2]
    with open(path, "rb") as f:
        f.seek(start)
        pos = start
        while pos + 24 <= st.st_size:
            head = f.read(24)
            if len(head) < 24:
                break
            kw = head[4:12].decode(errors="replace").strip()
            (cnt,) = struct.unpack(">i", head[12:16])
            typ = head[16:20].decode(errors="replace")
            pos += 24
            data_at = pos
            if typ.startswith("C0"):
                item = int(typ[1:])
            elif typ == "CHAR":
                item = 8
            elif typ == "MESS":
                item = 1
            else:
                item = np.dtype(_DT.get(typ, ">i4")).itemsize
            got, ok = 0, True
            while got < cnt:
                f.seek(pos)
                b = f.read(4)
                if len(b) < 4:
                    ok = False
                    break
                (blk,) = struct.unpack(">i", b)
                if pos + 8 + blk > st.st_size:
                    ok = False
                    break
                pos += 8 + blk
                got += blk // item
            if not ok:
                break  # a record still being written
            out.append((kw, cnt, typ, data_at))
            last_good = pos
            f.seek(pos)
        else:
            last_good = pos
    end = locals().get("last_good", start)
    _CACHE[key] = ((st.st_size, st.st_mtime), out, end)
    return out


def _read(path: Path, rec) -> np.ndarray:
    kw, cnt, typ, at = rec
    if typ.startswith("C0") or typ == "CHAR":
        item = int(typ[1:]) if typ.startswith("C0") else 8
        dtype = f"S{item}"
    else:
        dtype = _DT.get(typ, ">i4")
        item = np.dtype(dtype).itemsize
    chunks, got = [], 0
    with open(path, "rb") as f:
        pos = at
        while got < cnt:
            f.seek(pos)
            (blk,) = struct.unpack(">i", f.read(4))
            chunks.append(f.read(blk))
            pos += 8 + blk
            got += blk // item
    a = np.frombuffer(b"".join(chunks), dtype=dtype)[:cnt]
    if dtype.startswith("S"):
        return np.char.strip(a.astype(str))
    return a.astype(np.float64 if typ in ("REAL", "DOUB") else np.int64)


# ------------------------------------------------------------------ runs
def _find_runs() -> list[dict]:
    """Every folder under runs/ with an UNRST (depth <= 6, the heavy training folders skipped)."""
    hit = _CACHE.get("runs")
    if hit and time.time() - hit[0] < 20:
        return hit[1]
    root = paths.RUNS
    out = []
    for d, dirs, files in os.walk(root):
        rel = Path(d).relative_to(root)
        dirs[:] = [x for x in dirs if x not in _SKIP_DIRS and not x.startswith("stale")]
        if len(rel.parts) >= 6:
            dirs[:] = []
        un = [f for f in files if f.upper().endswith(".UNRST")]
        if not un:
            continue
        stem = un[0][:-6]
        f = Path(d) / un[0]
        try:  # a WSL symlink cannot be read from Windows: skipped
            if not (Path(d) / f"{stem}.EGRID").exists():
                continue
            st = f.stat()
        except OSError:
            continue
        out.append({"id": f"{rel.as_posix()}/{stem}", "dir": str(d), "stem": stem, "mtime": st.st_mtime,
                    "mb": round(st.st_size / 1e6, 1)})
    out.sort(key=lambda r: -r["mtime"])
    _CACHE["runs"] = (time.time(), out)
    return out


def _run(rid: str) -> tuple[Path, str]:
    """A run id is "<folder under runs/>/<stem>" or, from the folder browser, an absolute "<folder>/<stem>"
    anywhere on this machine (the app only listens on this machine, and only reads)."""
    d, _, stem = rid.replace("\\", "/").rpartition("/")
    if _is_abs(d):
        base = Path(d)
    else:
        base = (paths.RUNS / d).resolve()
        if not base.is_relative_to(paths.RUNS.resolve()):
            raise HTTPException(404, f"no run {rid}")
    if not (base / f"{stem}.UNRST").exists():
        raise HTTPException(404, f"no run {rid}")
    return base, stem


def _is_abs(d: str) -> bool:
    return bool(re.match(r"^([A-Za-z]:|//|/)", d))


def _stems(d: Path) -> list[str]:
    """Run stems in one folder: an UNRST next to an EGRID."""
    try:
        names = os.listdir(d)
    except OSError:
        return []
    up = {n.upper(): n for n in names}
    out = []
    for n in names:
        if n.upper().endswith(".UNRST"):
            st = n[:-6]
            if (st + ".EGRID").upper() in up:
                out.append(st)
    return sorted(out)


_NEED = ("UNRST", "EGRID", "INIT", "SMSPEC", "UNSMRY")


def _runs_in(d: Path, prefix: str) -> list[dict]:
    """Every UNRST in one folder, with which of the files the viewer reads are there.
    EGRID and UNRST are needed for the 3-D fields; SMSPEC + UNSMRY for the well curves; INIT for perm/poro."""
    try:
        names = os.listdir(d)
    except OSError:
        return []
    up = {n.upper() for n in names}
    out = []
    for n in sorted(names):
        if not n.upper().endswith(".UNRST"):
            continue
        st = n[:-6]
        files = {x: f"{st}.{x}".upper() in up for x in _NEED}
        try:
            t = (d / n).stat()
        except OSError:
            continue
        out.append({"id": f"{str(d).replace(chr(92), '/')}/{st}", "name": prefix + st, "files": files,
                    "ok": files["EGRID"], "mb": round(t.st_size / 2**20, 1), "mtime": t.st_mtime})
    return out


@router.get("/api/sim/browse")
def sim_browse(dir: str = ""):
    """One folder for the run browser: its subfolders (those holding a run marked) and its runs,
    with the parent and a few starting points."""
    d = Path(dir) if dir else paths.RUNS
    try:
        d = d.resolve()
    except OSError:
        pass
    if not d.is_dir():
        raise HTTPException(404, f"no folder {dir}")
    folders = []
    known = [r["id"] for r in _find_runs()]  # runs/ is indexed: count the runs below each of its folders
    rr = paths.RUNS.resolve()
    try:
        ents = sorted(os.scandir(d), key=lambda e: e.name.lower())
    except OSError as e:
        raise HTTPException(403, f"cannot read {d}: {e.strerror}")
    for e in ents:
        try:
            if e.is_dir() and not e.name.startswith((".", "__")):
                fp = Path(e.path)
                below = None
                if fp.is_relative_to(rr):
                    rel = fp.relative_to(rr).as_posix() + "/"
                    below = sum(1 for k in known if k.startswith(rel))
                folders.append({"name": e.name, "path": str(fp).replace("\\", "/"), "run": bool(_stems(fp)), "below": below})
        except OSError:
            continue
    runs = _runs_in(d, "")
    nested = False
    tops = {paths.RUNS.resolve(), paths.ROOT.resolve(), Path.home().resolve()}
    if not runs and d not in tops and d.parent != d:  # point at a case folder: look one and two levels down (OUTPUT/CASE and the like)
        for e in folders[:200]:
            sub = Path(e["path"])
            runs += _runs_in(sub, e["name"] + "/")
            if len(runs) < 20:
                try:
                    for e2 in sorted(os.scandir(sub), key=lambda x: x.name.lower())[:200]:
                        if e2.is_dir():
                            runs += _runs_in(Path(e2.path), f"{e['name']}/{e2.name}/")
                except OSError:
                    pass
            if len(runs) >= 20:
                break
        nested = bool(runs)
    par = d.parent if d.parent != d else None
    roots = [("runs", paths.RUNS), ("project", paths.ROOT), ("home", Path.home())]
    if os.name == "nt":
        import string
        roots += [(f"{c}:", Path(f"{c}:/")) for c in string.ascii_uppercase if Path(f"{c}:/").exists()]
    return {"nested": nested, "dir": str(d).replace("\\", "/"), "parent": str(par).replace("\\", "/") if par else None,
            "roots": [{"name": n, "path": str(p).replace("\\", "/")} for n, p in roots if p.exists()],
            "folders": folders, "runs": runs}


def _file(rid, ext) -> Path:
    base, stem = _run(rid)
    f = base / f"{stem}.{ext}"
    if not f.exists():
        raise HTTPException(404, f"{f.name} missing")
    return f


def _grid(rid):
    f = _file(rid, "EGRID")
    key = ("grid", str(f), f.stat().st_mtime)
    if key in _CACHE:
        return _CACHE[key]
    recs = {r[0]: r for r in _index(f)}
    head = _read(f, recs["GRIDHEAD"])
    nx, ny, nz = (int(x) for x in head[1:4])
    coord = _read(f, recs["COORD"]).reshape(ny + 1, nx + 1, 6)
    zc = _read(f, recs["ZCORN"]).reshape(2 * nz, 2 * ny, 2 * nx)
    act = (_read(f, recs["ACTNUM"]) > 0) if "ACTNUM" in recs else np.ones(nx * ny * nz, bool)
    g = dict(nx=nx, ny=ny, nz=nz, coord=coord, zc=zc, act=act.reshape(nz, ny, nx), geom="EGRID")
    if _is_cartesian(coord):
        # NVRS-CUDA writes a Cartesian EGRID; the real corner-point geometry is the deck's own grid file
        cp = _deck_geometry(f.parent, nx, ny, nz)
        if cp is not None:
            g["coord"], g["zc"], g["geom"] = cp[0], cp[1], cp[2]
    _CACHE[key] = g
    return g


def _is_cartesian(coord) -> bool:
    """Vertical pillars on a regular lattice: the simplified grid, not corner-point geometry."""
    vert = np.allclose(coord[..., 0], coord[..., 3]) and np.allclose(coord[..., 1], coord[..., 4])
    dx = np.diff(coord[..., 0], axis=1)
    return bool(vert and np.allclose(dx, dx.flat[0]))


def _grdecl_values(text: str, kw: str) -> np.ndarray | None:
    m = re.search(rf"^\s*{kw}\b(.*?)/", text, re.M | re.S)
    if not m:
        return None
    out = []
    for tok in re.sub(r"--[^\n]*", "", m.group(1)).split():
        if "*" in tok:
            n, v = tok.split("*")
            out.extend([float(v)] * int(n))
        else:
            out.append(float(tok))
    return np.array(out)


def _deck_geometry(run_dir: Path, nx, ny, nz):
    """COORD and ZCORN from a GRDECL of the same dimensions: next to the run (up to three folders up,
    with its field/ and INCLUDE/GRID/ subfolders), then the surrogate's Norne data. Cached by file."""
    cands, d = [], Path(run_dir)
    for _ in range(4):
        for pat in ("*.GRDECL", "field/*.GRDECL", "INCLUDE/GRID/*.GRDECL", "*/field/*.GRDECL"):
            cands += sorted(d.glob(pat))
        d = d.parent
    cands += sorted((paths.ROOT / "surrogate" / "simulator_data").glob("*.GRDECL"))
    for c in cands:
        key = ("cp", str(c))
        if key in _CACHE:
            hit = _CACHE[key]
            if hit is not None and hit[0].shape == (ny + 1, nx + 1, 6):
                return hit
            continue
        try:
            head = c.read_text(errors="replace")[:4000]
            m = re.search(r"SPECGRID\s+(\d+)\s+(\d+)\s+(\d+)", head)
            if not m or (int(m[1]), int(m[2]), int(m[3])) != (nx, ny, nz):
                _CACHE[key] = None
                continue
            txt = c.read_text(errors="replace")
            co, zc = _grdecl_values(txt, "COORD"), _grdecl_values(txt, "ZCORN")
            if co is None or zc is None or co.size != (nx + 1) * (ny + 1) * 6 or zc.size != 8 * nx * ny * nz:
                _CACHE[key] = None
                continue
            _CACHE[key] = (co.reshape(ny + 1, nx + 1, 6), zc.reshape(2 * nz, 2 * ny, 2 * nx), c.name)
            return _CACHE[key]
        except OSError:
            continue
    return None


def _corners(g, kk, jj, ii):
    """(n, 8, 3) corner points of cells (k, j, i); corner c = ci + 2 cj + 4 ck."""
    out = np.empty((len(kk), 8, 3))
    for c in range(8):
        ci, cj, ck = c & 1, (c >> 1) & 1, (c >> 2) & 1
        z = g["zc"][2 * kk + ck, 2 * jj + cj, 2 * ii + ci]
        p = g["coord"][jj + cj, ii + ci]
        zt, zb = p[:, 2], p[:, 5]
        den = np.where(np.abs(zb - zt) < 1e-9, 1.0, zb - zt)
        t = (z - zt) / den
        out[:, c, 0] = p[:, 0] + t * (p[:, 3] - p[:, 0])
        out[:, c, 1] = p[:, 1] + t * (p[:, 4] - p[:, 1])
        out[:, c, 2] = z
    return out


# the 6 faces of a hexahedron, by corner number, and the neighbour each faces
_FACES = [((0, 2, 6, 4), (0, 0, -1)), ((1, 3, 7, 5), (0, 0, 1)),   # -i, +i
          ((0, 1, 5, 4), (0, -1, 0)), ((2, 3, 7, 6), (0, 1, 0)),   # -j, +j
          ((0, 1, 3, 2), (-1, 0, 0)), ((4, 5, 7, 6), (1, 0, 0))]   # top (k), bottom (k+1)


@router.get("/api/sim/runs")
def sim_runs():
    return _find_runs()


@router.get("/api/sim/meta")
def sim_meta(run: str):
    g = _grid(run)
    nact = int(g["act"].sum())
    out = {"nx": g["nx"], "ny": g["ny"], "nz": g["nz"], "nactive": nact}
    # report steps and the cell arrays of the restart file
    un = _file(run, "UNRST")
    idx = _index(un)
    days, keys, seen_seq = [], [], 0
    for kw, cnt, typ, at in idx:
        if kw == "SEQNUM":
            seen_seq += 1
        elif kw == "DOUBHEAD":
            days.append(float(_read(un, (kw, 1, typ, at))[0]) if cnt else 0.0)
        elif seen_seq == 1 and cnt == nact and typ in ("REAL", "DOUB") and kw not in keys:
            keys.append(kw)
    if "SWAT" in keys and "SGAS" in keys and "SOIL" not in keys:
        keys.append("SOIL")
    out["days"] = days[:seen_seq] if seen_seq else days
    out["dynamic"] = keys
    base, stem = _run(run)
    init = base / f"{stem}.INIT"
    out["units"] = "METRIC"
    if init.exists():
        ih = [r for r in _index(init) if r[0] == "INTEHEAD"]
        if ih:
            out["units"] = {1: "METRIC", 2: "FIELD", 3: "LAB"}.get(int(_read(init, ih[0])[2]), "METRIC")
    out["geometry"] = g.get("geom", "EGRID")
    out["static"] = [kw for kw, cnt, typ, at in _index(init) if cnt == nact and typ in ("REAL", "DOUB", "INTE")] \
        if init.exists() else []
    # summary vectors
    sm, us = base / f"{stem}.SMSPEC", base / f"{stem}.UNSMRY"
    vecs = {}
    if sm.exists() and us.exists():
        recs = {r[0]: r for r in _index(sm)}
        kws = list(_read(sm, recs["KEYWORDS"]))
        names = list(_read(sm, recs["WGNAMES"] if "WGNAMES" in recs else recs["NAMES"]))
        for k, w in zip(kws, names):
            w = "FIELD" if w in ("", ":+:+:+:+") or k.startswith("F") else w
            if k in ("TIME", "DAYS", "YEARS"):
                continue
            vecs.setdefault(k, [])
            if w not in vecs[k]:
                vecs[k].append(w)
    out["vectors"] = vecs
    out["running"] = time.time() - un.stat().st_mtime < 30
    out["timing"] = _timing(base)
    return out


def _timing(base) -> dict:
    """Run time and solver counts the simulator wrote (meta.json), and the GPU named in its log. {} when absent."""
    import json
    import re
    try:
        m = json.loads((base / "meta.json").read_text(errors="replace"))
    except (OSError, ValueError):
        return {}
    keep = ("wall_seconds", "linear_seconds", "amg_setup_seconds", "simulated_days", "accepted_substeps",
            "newton_total", "linear_total", "nranks")
    t = {k: m[k] for k in keep if k in m}
    for log in (base / "nvrs.log", base.parent / "nvrs.log", base / "run.log", base.parent / "run.log"):
        if log.exists():
            with open(log, errors="replace") as f:
                g = re.search(r"NVIDIA [^\n,(|]+", f.read(20000))
            if g:
                t["gpu"] = g.group(0).strip()
                break
    return t


@router.get("/api/sim/geom")
def sim_geom(run: str, i0: int = 1, i1: int = 0, j0: int = 1, j1: int = 0, k0: int = 1, k1: int = 0):
    """Exposed faces of the active cells inside the 1-based box [i0,i1] x [j0,j1] x [k0,k1] (0 = to the end),
    as float32 quads (n, 4, 3) in x, y, depth, then int32 active-cell index and int32 global cell index per face."""
    g = _grid(run)
    nx, ny, nz = g["nx"], g["ny"], g["nz"]
    i1, j1, k1 = i1 or nx, j1 or ny, k1 or nz
    key = ("geom", run, i0, i1, j0, j1, k0, k1, _file(run, "EGRID").stat().st_mtime)
    if key in _CACHE:
        return Response(_CACHE[key], media_type="application/octet-stream")
    act = g["act"]
    box = np.zeros_like(act)
    box[k0 - 1:k1, j0 - 1:j1, i0 - 1:i1] = True
    show = act & box
    aidx = np.full(act.shape, -1, np.int64)
    aidx[act] = np.arange(int(act.sum()))
    pad = np.pad(show, 1)
    kk, jj, ii = np.nonzero(show)
    quads, ai, gi = [], [], []
    cor = _corners(g, kk, jj, ii)
    for (c4, (dk, dj, di)) in _FACES:
        nb = pad[kk + 1 + dk, jj + 1 + dj, ii + 1 + di]
        sel = ~nb
        if not sel.any():
            continue
        quads.append(cor[sel][:, list(c4), :])
        ai.append(aidx[kk[sel], jj[sel], ii[sel]])
        gi.append((kk[sel] * ny + jj[sel]) * nx + ii[sel])
    q = np.concatenate(quads).astype(np.float32) if quads else np.zeros((0, 4, 3), np.float32)
    buf = struct.pack("<i", len(q)) + q.tobytes() + np.concatenate(ai).astype("<i4").tobytes() \
        + np.concatenate(gi).astype("<i4").tobytes() if len(q) else struct.pack("<i", 0)
    _CACHE[key] = buf
    return Response(buf, media_type="application/octet-stream")


def _field(run: str, key: str, step: int) -> np.ndarray:
    base, stem = _run(run)
    if key == "SOIL":
        sw, sg = _field(run, "SWAT", step), _field(run, "SGAS", step)
        return 1.0 - sw - sg
    init = base / f"{stem}.INIT"
    if init.exists():
        for r in _index(init):
            if r[0] == key:
                return _read(init, r)
    un = base / f"{stem}.UNRST"
    seq = -1
    for r in _index(un):
        if r[0] == "SEQNUM":
            seq += 1
        elif seq == step and r[0] == key:
            return _read(un, r)
    raise HTTPException(404, f"{key} not at report step {step}")


@router.get("/api/sim/field")
def sim_field(run: str, key: str, step: int = 0):
    """float32 value per active cell, little-endian, after an 8-byte header (min, max over the run)."""
    v = _field(run, key, step).astype(np.float32)
    rk = ("range", run, key, _file(run, "UNRST").stat().st_size)
    if rk not in _CACHE:  # the colour scale is fixed over the whole run: first, middle and last step
        base, stem = _run(run)
        meta_days = sim_meta(run)["days"]
        lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
        if key in sim_meta(run)["dynamic"] and meta_days:
            for s in {0, len(meta_days) // 2, len(meta_days) - 1}:
                try:
                    w = _field(run, key, s)
                    lo, hi = min(lo, float(np.nanmin(w))), max(hi, float(np.nanmax(w)))
                except HTTPException:
                    pass
        _CACHE[rk] = (lo, hi)
    lo, hi = _CACHE[rk]
    return Response(struct.pack("<ff", lo, hi) + v.astype("<f4").tobytes(), media_type="application/octet-stream")


@router.get("/api/sim/fieldall")
def sim_fieldall(run: str, key: str):
    """Every report step of one property in one go, for Play: header <iiff (steps, active cells, min, max)
    then one byte per cell and step, the value scaled to 0..255 on the run's fixed colour range."""
    un = _file(run, "UNRST")
    ck = ("all", run, key, un.stat().st_size)
    if ck in _CACHE:
        return Response(_CACHE[ck], media_type="application/octet-stream")
    sim_field(run, key, 0)  # fixes the colour range
    lo, hi = _CACHE[("range", run, key, un.stat().st_size)]
    m = sim_meta(run)
    n = len(m["days"]) if key in m["dynamic"] else 1
    nact = int(_grid(run)["act"].sum())
    q = np.zeros((n, nact), np.uint8)
    span = (hi - lo) or 1.0
    for s_ in range(n):
        try:
            v = np.asarray(_field(run, key, s_), np.float32)
        except HTTPException:
            continue
        q[s_, :v.size] = np.clip(np.rint((v - lo) / span * 255.0), 0, 255).astype(np.uint8)
    blob = struct.pack("<iiff", n, nact, lo, hi) + q.tobytes()
    for k in [k for k in _CACHE if isinstance(k, tuple) and k and k[0] == "all"][:-3]:
        _CACHE.pop(k, None)  # keep the last few in memory
    _CACHE[ck] = blob
    return Response(blob, media_type="application/octet-stream")


@router.get("/api/sim/summary")
def sim_summary(run: str, keys: str):
    """keys: 'WOPR:B-2H,WWCT:B-2H,FOPR:FIELD'. Returns the days and each vector."""
    base, stem = _run(run)
    sm, us = base / f"{stem}.SMSPEC", base / f"{stem}.UNSMRY"
    if not (sm.exists() and us.exists()):
        raise HTTPException(404, "no summary files")
    recs = {r[0]: r for r in _index(sm)}
    kws = list(_read(sm, recs["KEYWORDS"]))
    names = list(_read(sm, recs["WGNAMES"] if "WGNAMES" in recs else recs["NAMES"]))
    units = list(_read(sm, recs["UNITS"])) if "UNITS" in recs else [""] * len(kws)
    names = ["FIELD" if (w in ("", ":+:+:+:+") or k.startswith("F")) else w for k, w in zip(kws, names)]
    rows = [_read(us, r) for r in _index(us) if r[0] == "PARAMS"]
    P = np.array(rows) if rows else np.zeros((0, len(kws)))
    t = P[:, kws.index("TIME")] if "TIME" in kws else np.arange(len(P), dtype=float)
    out = {"days": t.tolist(), "series": []}
    for kw in keys.split(","):
        k, _, w = kw.partition(":")
        c = next((c for c, (a, b) in enumerate(zip(kws, names)) if a == k and b == (w or "FIELD")), None)
        if c is not None:
            out["series"].append({"key": k, "name": names[c], "unit": units[c], "y": P[:, c].tolist()})
    return out


# ------------------------------------------------------------------ a new run: extra wells, own end time
def _fielddeck(src: Path) -> Path | None:
    """The corner-point deck a wrapper deck names (None: the deck has no FIELDDECK)."""
    try:
        txt = paths.deck_text(src)
    except OSError:
        return None
    m = re.search(r"^FIELDDECK\s+(\S+)", txt, re.M)
    if not m:
        return None
    v = m[1].strip("'\"")
    return paths.local(v) if v.startswith("/") else src.parent / v


@router.get("/api/sim/decks")
def sim_decks():
    """Decks a new run can start from: NVRS wrapper decks whose field deck this machine can read."""
    R = paths.ROOT
    cands = [(R / "runs" / "norne_wf" / "placement" / "matched" / "NVRS_FULLNORNE.DATA", "Norne, history-matched model (aREKI mean)")]
    cands += [(f, f"decks/{f.name}") for f in sorted((R / "decks").glob("*.DATA"))]
    cands += [(f, f"runs/simview/{f.parent.name}") for f in sorted((paths.RUNS / "simview").glob("*/CASE.DATA"))][-10:]
    out = []
    for f, label in cands:
        if not f.exists():
            continue
        fd = _fielddeck(f)
        try:
            ok = fd is None or fd.exists()
        except OSError:
            ok = False
        if ok:
            out.append({"path": str(f), "label": label})
    return out


def build_run(deck: str, wells: list[dict], t_end: float, prod_bhp: float = 150.0, inj_bhp: float = 450.0,
              name: str = "") -> Path:
    """Write runs/simview/<name>/CASE.DATA: the deck with the wells added at the start of the field
    schedule (the history kept) and the run ended at t_end days. Returns the run folder."""
    from resopt.optim.forward import NVRSForward as NvrsForward
    from resopt.optim.wells import Plan, Well
    src = Path(deck)
    if not src.exists():
        raise HTTPException(400, f"no deck {deck}")
    fd = _fielddeck(src)
    if fd is not None and not fd.exists():
        raise HTTPException(400, f"{src.name} names FIELDDECK {fd}, which this machine cannot read; "
                                 "choose another deck (the history-matched Norne model works)")
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", name or time.strftime("%Y%m%d_%H%M%S"))
    run = paths.RUNS / "simview" / name
    run.mkdir(parents=True, exist_ok=True)
    ws = []
    for n, w in enumerate(wells):
        kind = "INJ" if str(w.get("kind", "PROD")).upper().startswith("I") else "PROD"
        ws.append(Well(str(w.get("name") or f"{'I' if kind == 'INJ' else 'P'}N{n + 1}")[:8], kind,
                       int(w["i"]), int(w["j"]), int(w["k1"]), int(w["k2"]), float(w.get("rate") or 0.0)))
    fw = NvrsForward(src, t_end=t_end, prod_bhp=prod_bhp, inj_bhp_max=inj_bhp, keep_history=True,
                     use_wsl=os.name == "nt", workdir=run)
    fw._link_dir(src.parent, run, skip=(src,))
    plan = Plan(ws)
    wrapped = fw._field_deck(run, plan)
    if wrapped is None:  # a deck without FIELDDECK: its own SCHEDULE gets the wells, END at t_end
        text = paths.deck_text(src)
        if ws:
            m = re.search(r"^SCHEDULE\b.*$", text, re.M)
            text = (text[:m.end()] + "\n" + plan.schedule(prod_bhp, inj_bhp, None) + text[m.end():]) if m \
                else text + "\n" + plan.schedule(prod_bhp, inj_bhp, None)
        wrapped = f"{text}\nTEND      {t_end:g}\n"
    out = run / "OUTPUT"
    (run / "CASE.DATA").write_text(wrapped + f"\nOUTDIR {paths.to_wsl(out) if os.name == 'nt' else out}\n",
                                   newline="\n")
    (run / "wells.json").write_text(__import__("json").dumps({"deck": str(src), "t_end": t_end, "wells": wells}, indent=1))
    _CACHE.pop("runs", None)
    return run
