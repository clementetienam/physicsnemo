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

"""A field case: its run deck, its ECLIPSE field deck, and how to make member runs of it.

    case = Case("SMALL3P")              # decks/SMALL3P.DATA -> FIELDDECK SMALL3P/SMALL3P_FIELD.DATA
    case.dims, case.actnum              # (nx, ny, nz), bool (nx*ny*nz,) natural order
    deck = case.member(out, k, perm, poro, schedule=..., tend=...)
    Ensemble(gpus=[0, 1], per_gpu=4).run([deck, ...])

A member is a copy of the field deck with the member's rock INCLUDEd after the grid
(it overrides the base PERMX/PERMY/PERMZ/PORO), optionally a new SCHEDULE, and a copy of
the run deck pointing FIELDDECK at it.  The field deck's own INCLUDEs are rewritten
relative to the member's directory, where the copy lives.

Ensemble runs:  several NVRS processes per GPU (``per_gpu``).  On a Linux host with the
CUDA MPS daemon available, ``mps=True`` starts it so those processes share the GPU
concurrently instead of time-slicing; without it (WSL, Windows) they still overlap
their CPU, I/O and small kernels.  ``OnlineDt`` learns the time step while the ensemble
runs: every finished member's accepted substeps update the sequence the next member
is given (DTSEQFILE), with NVRS's own controller taking over after DTSEQFALLBACK
failed attempts.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from resopt import paths

_INC = re.compile(r"^(\s*INCLUDE\s*\n\s*)'([^']+)'", re.M | re.I)


def _linux(p: Path | str) -> str:
    """A path NVRS can open (Linux form)."""
    s = str(p)
    if s.startswith("/"):
        return s
    if s.startswith("\\\\wsl.localhost\\") or s.startswith("//wsl.localhost/"):
        parts = s.replace("\\", "/").split("/")
        return "/" + "/".join(parts[4:])
    return paths.to_wsl(Path(s))


def _dims(text: str):
    m = re.search(r"^\s*DIMENS\s*\n\s*(\d+)\s+(\d+)\s+(\d+)", text, re.M | re.I)
    if m:
        return tuple(int(x) for x in m.groups())
    # a self-contained NVRS deck: NX, NY, NZ on their own lines
    v = {k: re.search(rf"^\s*{k}\s+(\d+)", text, re.M) for k in ("NX", "NY", "NZ")}
    if all(v.values()):
        return tuple(int(v[k].group(1)) for k in ("NX", "NY", "NZ"))
    raise ValueError("deck has no DIMENS (or NX, NY, NZ)")


# the per-cell files of a self-contained NVRS deck; each member gets its own
_ROCK_FILES = ("PERMFILE", "POROFILE", "PERMZFILE")
_FILE_KW = re.compile(r"^(\s*([A-Z][A-Z0-9_]*FILE|PRESSUREPRIOR)\s+)(\S+)(.*)$", re.M)


def _scalar(text: str, key: str, default: float) -> float:
    m = re.search(rf"^\s*{key}\s+([-+0-9.eE]+)", text, re.M)
    return float(m.group(1)) if m else default


class Case:
    def __init__(self, name: str, decks: Path | None = None):
        self.name = name
        self.run_deck = Path(decks) / f"{name}.DATA" if decks else paths.case_deck(name)
        if not self.run_deck.exists():
            raise FileNotFoundError(self.run_deck)
        # A deck without FIELDDECK (one written in Deck Studio, say) is self-contained: NVRS's own
        # keywords, the grid from NX/NY/NZ, the rock from PERMFILE/POROFILE or PERMMIN/PERMMAX.
        self.native = paths.field_deck(self.run_deck) is None
        if self.native:
            self.field = self.run_deck
            self.field_text = paths.deck_text(self.run_deck)
            self.dims = _dims(self.field_text)
            self.synthetic = True
            self.actnum = np.ones(int(np.prod(self.dims)), bool)
            self.metric = False
            return
        self.field = paths.field_deck(self.run_deck)
        if self.field is None or not self.field.exists():
            raise FileNotFoundError(f"{self.run_deck}: FIELDDECK {self.field} not found (./install.sh data)")
        self.field_text = self.field.read_text(errors="replace")
        self.dims = _dims(self.field_text)
        self.synthetic = name.upper() != "NORNE"
        n = int(np.prod(self.dims))
        if name.upper() == "NORNE":
            from resopt.pipeline import _norne_array
            self.actnum = _norne_array("ACTNUM_0704.prop", n).astype(bool)
        else:
            self.actnum = np.ones(n, bool)
        self.metric = bool(re.search(r"^\s*METRIC\s*$", self.field_text, re.M))

    # ------------------------------------------------------------------ member decks
    def _relocate_includes(self, text: str, member_dir: Path) -> str:
        """NVRS joins an INCLUDE onto the including deck's directory, so the copy in the
        member directory names the originals by a path relative to itself."""
        import posixpath
        base, here = _linux(self.field.parent), _linux(member_dir)

        def fix(m):
            v = m.group(2)
            target = v if v.startswith("/") else posixpath.normpath(f"{base}/{v}")
            return f"{m.group(1)}'{posixpath.relpath(target, here)}'"
        return _INC.sub(fix, text)

    def base_rock(self):
        """(perm mD, poro) of the deck itself, natural order: its PERMFILE/POROFILE, or the
        stand-in field NVRS makes from PERMMIN/PERMMAX/POROMIN/POROMAX (physics_host.cu)."""
        nx, ny, nz = self.dims
        n = nx * ny * nz
        t = self.field_text

        def read(key):
            m = re.search(rf"^\s*{key}\s+(\S+)", t, re.M)
            if not m:
                return None
            f = Path(m.group(1).strip("'\""))
            f = paths.local(str(f)) if str(f).startswith("/") else self.run_deck.parent / f
            return np.loadtxt(f).ravel()[:n] if f.exists() else None
        kmin, kmax = _scalar(t, "PERMMIN", 5.0), _scalar(t, "PERMMAX", 500.0)
        pmin, pmax = _scalar(t, "POROMIN", 0.05), _scalar(t, "POROMAX", 0.30)
        perm, poro = read("PERMFILE"), read("POROFILE")
        if perm is None:
            k, j, i = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
            s = np.sin(0.173 * (i + 1)) + np.cos(0.119 * (j + 2)) + np.sin(0.071 * (k + 3))
            tt = (0.5 * (s + 3.0) / 3.0).ravel()
            perm = kmin + (kmax - kmin) * tt
            if poro is None:
                poro = pmin + (pmax - pmin) * tt
        if poro is None:
            tt = (perm - perm.min()) / max(perm.max() - perm.min(), 1e-30)
            poro = pmin + (pmax - pmin) * tt
        return perm.astype(float), np.maximum(poro.astype(float), pmin)

    def _native_member(self, d: Path, perm, poro, tend, extra, kv_kh) -> Path:
        """A self-contained deck: the member's rock as PERMFILE/POROFILE beside it (Kz from the
        deck's own KZMULT, so any PERMZFILE is dropped), every other file the deck names made
        absolute (NVRS runs in the member folder)."""
        txt = self.field_text
        if perm is not None:
            p = np.asarray(perm, float)
            phi = np.asarray(poro if poro is not None else self.base_rock()[1], float)
            for name, v in (("PERM.txt", p), ("PORO.txt", phi)):
                np.savetxt(d / name, v, fmt="%.6g")
            txt = re.sub(rf"^\s*({'|'.join(_ROCK_FILES)})\s+.*$\n?", "", txt, flags=re.M)
            txt = f"PERMFILE  {_linux(d / 'PERM.txt')}\nPOROFILE  {_linux(d / 'PORO.txt')}\n" + txt

        def absolute(m):
            v = m.group(3).strip("'\"")
            if v.startswith("/") or m.group(2) in _ROCK_FILES and perm is not None:
                return m.group(0)
            f = (self.run_deck.parent / v).resolve()
            return f"{m.group(1)}{_linux(f)}{m.group(4)}" if f.exists() else m.group(0)
        txt = _FILE_KW.sub(absolute, txt)
        if tend is not None:
            txt = re.sub(r"^(\s*TEND\s+)\S+", lambda m: m.group(1) + f"{tend:g}", txt, flags=re.M)
        txt = re.sub(r"^\s*OUTDIR\s+\S+.*$", "", txt, flags=re.M)
        (d / "CASE.DATA").write_text(txt + f"\n{extra}\nOUTDIR {_linux(d / 'OUTPUT')}\n")
        return d / "CASE.DATA"

    def member(self, out: Path, k: int | str, perm=None, poro=None, schedule: str | None = None,
               tend: float | None = None, extra: str = "", kv_kh: float = 0.1) -> Path:
        """Write member ``k`` under ``out`` and return its run deck.  ``perm``/``poro``: full
        grid, natural order (inactive cells are ignored by NVRS)."""
        d = Path(out) / (f"M{k:04d}" if isinstance(k, (int, np.integer)) else str(k))
        d.mkdir(parents=True, exist_ok=True)
        if self.native:
            if schedule is not None:
                raise NotImplementedError(f"{self.name}: well schedules for optimisation need an ECLIPSE "
                                          "field deck (FIELDDECK); a self-contained NVRS deck keeps its own wells")
            return self._native_member(d, perm, poro, tend, extra, kv_kh)
        txt = self._relocate_includes(self.field_text, d)
        if perm is not None:
            from resopt.cases.synthetic import rock_include
            p = np.asarray(perm, float)
            phi = np.asarray(poro if poro is not None else np.full(p.size, 0.2), float)
            (d / "MEMBER.INC").write_text(rock_include(p, phi, kv_kh))
            inc = "INCLUDE\n 'MEMBER.INC' /\n"
            m = re.search(r"^\s*(EDIT|PROPS)\s*$", txt, re.M)
            txt = txt[:m.start()] + inc + txt[m.start():] if m else txt + inc
        if schedule is not None:
            m = re.search(r"^\s*SCHEDULE\s*$", txt, re.M)
            txt = txt[:m.end()] + "\n" + schedule + "END\n" if m else txt + "\nSCHEDULE\n" + schedule + "END\n"
        (d / "FIELD.DATA").write_text(txt)
        run = paths.deck_text(self.run_deck)
        run = re.sub(r"^(\s*FIELDDECK\s+)\S+", lambda m: m.group(1) + _linux(d / "FIELD.DATA"), run, flags=re.M)
        if tend is not None:
            run = re.sub(r"^(\s*TEND\s+)\S+", lambda m: m.group(1) + f"{tend:g}", run, flags=re.M)
        run = re.sub(r"^\s*OUTDIR\s+\S+.*$", "", run, flags=re.M)
        (d / "CASE.DATA").write_text(run + f"\n{extra}\nOUTDIR {_linux(d / 'OUTPUT')}\n")
        return d / "CASE.DATA"


# ---------------------------------------------------------------------- real-time dt
class OnlineDt:
    """Learn NVRS's time step from the ensemble as it runs.

    Each finished member's accepted substeps (OUTDIR/dt_sequence.txt) are added to a
    running model: dt as a function of time, the per-time median over the members
    seen so far, scaled by ``safety``.  ``file()`` writes the current prediction for
    the next member; NVRS imposes it (DTSEQFILE) and falls back to its own controller
    after ``fallback`` failed attempts (DTSEQFALLBACK)."""

    def __init__(self, out: Path, fallback: int = 3, safety: float = 0.9, min_members: int = 1, grid: int = 400,
                 keep: int = 50):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.fallback, self.safety, self.min_members, self.keep = fallback, safety, min_members, keep
        self.seqs: list[tuple[np.ndarray, np.ndarray]] = []
        self.lock = threading.Lock()
        self.grid = grid
        self.version = 0
        self.store = self.out / "learned.npz"
        if self.store.exists():  # what earlier runs of this case taught it
            z = np.load(self.store, allow_pickle=True)
            self.seqs = [(np.asarray(t), np.asarray(d)) for t, d in z["seqs"]]
            self.version = int(z["version"])

    @classmethod
    def for_case(cls, name: str, **kw) -> "OnlineDt":
        """The case's persistent real-time dt model (runs/ml/<case>/online_dt): every run of
        the case resopt launches uses it and adds to it."""
        return cls(paths.RUNS / "ml" / name / "online_dt", **kw)

    def learn(self, out_dir: Path):
        f = Path(out_dir) / "dt_sequence.txt"
        if not f.exists():
            return
        a = np.loadtxt(f, comments="#", ndmin=2)
        if a.size == 0:
            return
        with self.lock:
            self.seqs = (self.seqs + [(a[:, 0], a[:, 1])])[-self.keep:]
            self.version += 1
            S = np.empty(len(self.seqs), object)
            S[:] = self.seqs
            np.savez(self.store, seqs=S, version=self.version)

    def keywords(self) -> str:
        with self.lock:
            if len(self.seqs) < self.min_members:
                return ""
            t_end = max(t[-1] + d[-1] for t, d in self.seqs)
            T = np.linspace(0, t_end, self.grid)
            D = np.array([np.interp(T, t, d, right=d[-1]) for t, d in self.seqs])
            dt = self.safety * np.median(D, 0)
            path = self.out / f"dt_online_v{self.version:04d}.txt"
            lines, t = ["# online dt: median of %d finished members x %.2f" % (len(self.seqs), self.safety)], 0.0
            while t < t_end - 1e-9:
                h = float(max(np.interp(t, T, dt), 1e-3))
                lines.append(f"{t:.10g} {h:.10g}")
                t += h
            path.write_text("\n".join(lines) + "\n")
        return f"DTSEQFILE {_linux(path)}\nDTSEQFALLBACK {self.fallback}\nDTKEEP 1\n"


# ---------------------------------------------------------------------- ensemble runner
def nvrs_binary(tensorcore: bool = False) -> str:
    b = f"{paths.NVRS_BUILD_CUDA}/nvrs_cuda" + ("_tc" if tensorcore else "")
    return b


class Ensemble:
    def __init__(self, gpus=(1,), per_gpu: int = 2, mps: bool = False, online_dt: OnlineDt | None = None,
                 tensorcore: bool = False, env: str = ""):
        self.gpus, self.per_gpu = list(gpus), max(1, int(per_gpu))
        # members render no plots (that was 30 s of a 64 s run); plots=True renders them in
        # the background after the run, the simulator does not wait (NVRS detaches it)
        self.plots = False
        self.mps = mps and self._mps_available()
        self.dt = online_dt
        self.bin = nvrs_binary(tensorcore)
        self.env = env
        self._slot = 0
        self._lock = threading.Lock()

    _warm = False

    def warm_up(self):
        """Boot WSL and bring up each GPU once before any member is timed.  On Windows an idle
        WSL VM shuts down; its cold boot plus the first CUDA context inside it cost ~23 s, which
        was being charged to the first member (SMALL3P truth: 40.8 s wall for a 17.9 s solve)."""
        if Ensemble._warm:
            return
        t = time.time()
        for g in self.gpus:
            subprocess.run(paths.shell(f"CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={g} nvidia-smi -L"),
                           capture_output=True)
        Ensemble._warm = True
        if time.time() - t > 3:
            print(f"  (WSL/GPU start-up {time.time() - t:.1f} s, before any run is timed)", flush=True)

    @staticmethod
    def _mps_available() -> bool:
        try:
            r = subprocess.run(paths.shell("command -v nvidia-cuda-mps-control && ! grep -qi microsoft /proc/version"),
                               capture_output=True, timeout=20)
            return r.returncode == 0
        except Exception:
            return False

    def _mps(self, start: bool):
        for g in self.gpus:
            pipe = f"/tmp/resopt-mps-{g}"
            cmd = (f"export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={g} CUDA_MPS_PIPE_DIRECTORY={pipe} CUDA_MPS_LOG_DIRECTORY={pipe}; "
                   + (f"mkdir -p {pipe}; nvidia-cuda-mps-control -d" if start else "echo quit | nvidia-cuda-mps-control"))
            subprocess.run(paths.shell(cmd), capture_output=True)

    def run(self, decks: list[Path], on_done=None) -> list[int]:
        """Run every deck; returns the exit codes.  ``on_done(i, deck, rc, seconds)``."""
        self.warm_up()
        if self.mps:
            self._mps(True)
        try:
            jobs = list(enumerate(decks))
            rcs = []
            # seed the real-time dt: with nothing learned yet, the first member runs alone,
            # so every member after it starts from a learned time step
            while self.dt is not None and jobs and len(self.dt.seqs) < self.dt.min_members:
                rcs.append(self._one(*jobs.pop(0), on_done))
                if rcs[-1] != 0:
                    break
            with ThreadPoolExecutor(len(self.gpus) * self.per_gpu) as ex:
                return rcs + list(ex.map(lambda a: self._one(*a, on_done), jobs))
        finally:
            if self.mps:
                self._mps(False)

    def _one(self, i, deck: Path, on_done):
        with self._lock:
            g = self.gpus[self._slot % len(self.gpus)]
            self._slot += 1
        deck = Path(deck)
        extra = self.dt.keywords() if self.dt else ""
        if extra:
            txt = deck.read_text()
            txt = re.sub(r"^\s*(DTSEQFILE|DTSEQFALLBACK)\s+.*$", "", txt, flags=re.M)
            deck.write_text(txt.replace("\nOUTDIR ", f"\n{extra}OUTDIR ", 1))
        mps = (f"export CUDA_MPS_PIPE_DIRECTORY=/tmp/resopt-mps-{g}; " if self.mps else "")
        cmd = (f"{self.env}{mps}cd {_linux(deck.parent)} && CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={g} NVRS_AUTOPLOT={1 if self.plots else 0} "
               f"mpirun --bind-to none -n 1 {self.bin} {deck.name} > nvrs.log 2>&1")
        t = time.time()
        rc = subprocess.run(paths.shell(cmd)).returncode
        dt = time.time() - t
        out = deck.parent / "OUTPUT"
        if rc == 0 and self.dt is not None:
            self.dt.learn(out)
        if on_done:
            on_done(i, deck, rc, dt)
        return rc


def nvrs_env() -> str:
    """Shell prefix that puts the NVRS libraries on the path."""
    return f"source {_linux(paths.ROOT / 'scripts' / 'nvrs_env.sh')} >/dev/null 2>&1; "


def copy_tree_files(src: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    for f in Path(src).iterdir():
        if f.is_file():
            shutil.copy2(f, dst / f.name)


__all__ = ["Case", "OnlineDt", "Ensemble", "nvrs_env", "os"]
