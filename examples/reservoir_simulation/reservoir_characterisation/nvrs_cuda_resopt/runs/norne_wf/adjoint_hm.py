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
"""Single-model history matching of Norne with NVRS-CUDA's discrete adjoint (2026-12-16).

Every forward run is NVRS-CUDA on the Ada.  One forward + one backward run gives the data misfit
and its gradient in every cell's permeability (k / maxK), every cell's porosity and the log of
every fault multiplier:

    J(x) = 1/2 sum ((y(x) - d) / sigma)^2  +  1/2 sum ((x - x_prior) / s_prior)^2

y: WOPR, WWPR, WGPR of the 22 producers at report steps 1..ASSIM (200 by default), d: the same
from the NVRS-CUDA run of the true Norne model (surrogate/TRUE_MODEL_NVRS), sigma: 25 % of the
datum (Norne's Noise_level) with a floor.  x_prior, s_prior: mean and spread of the 110 labelled
members (surrogate/data/static.pkl.gz).  L-BFGS-B on whitened variables, at most 10 iterations.

Simulator gradients (adjoint.cu, NVRS_ADJ_CELLS=1 + NVRS_ADJ_WELLOBS): dF/dlog T of every
connection pair, dF/dlog WI and dF/dlog PV of every cell.  Chain rule here:
  * permeability: two-point half transmissibilities, k_dir * ntg * area / half-length, with
    PERMY = PERMX and PERMZ = f_layer PERMX (FULLNORNE.DATA), so
    dln T_ij / dln k_i = r_i / (r_i + r_j),  r = half-length / (k_dir ntg)  (ntg only sideways);
    Peaceman WI proportional to k (k_x = k_y):  dln WI / dln k = 1;
  * porosity: PV proportional to phi:  dF/dphi = dF/dlog PV / phi;
  * fault multipliers: every pair across a fault face (FAULTS, NNCs included) carries the
    fault's MULTFLT:  dF/dlog m_f = sum over its pairs of dF/dlog T.
"check" compares g . v with central differences of full NVRS runs on the same substeps along
random directions in each parameter group before the match.

    python runs/norne_wf/adjoint_hm.py check            # gradient check only
    python runs/norne_wf/adjoint_hm.py hm [--iters 10]  # check, then the match
"""
import argparse
import gzip
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io as sio

R = Path(__file__).resolve().parents[2]
SUR = R / "surrogate"
sys.path.insert(0, str(R))
sys.path.insert(0, str(SUR / "src"))
from resopt.hm.nvrs_adjoint import active_index, read_cell_gradient  # noqa: E402
from resopt.generic_ar.eclio import read_compdat  # noqa: E402
from resopt.ml.pressure_prior import read_ecl  # noqa: E402
from utils.ecl_binary import EclBinaryParser  # noqa: E402
from utils.array_utils import find_first_numeric_row  # noqa: E402

NX, NY, NZ = 46, 112, 22
# BIN = "/root/nvrs_adj/cuda/nvrs_cuda"
BIN = "/root/nvrs_adj2/cuda/nvrs_cuda"  # (2026-12-16) same adjoint, transposed-solve tolerance from NVRS_ADJ_TOL
# ADJ_TOL = "1e-4"
ADJ_TOL = "1e-7"  # (2026-12-16) 1e-4 halved the linear iterations but saved no time (backward 124 s either way) and moved the gradient (norm 6201 -> 4117)
# converged substeps: the adjoint linearises R = 0 at the accepted states, and the line search
# compares misfits that Newton exit noise must not move (30-day check: loose CNV = FD noise)
TIGHT = "CNVRELAXED 1e-3\nCNVTOL 1e-3\nMBTOL 1e-8\nNEWTONTOL 1e-8\nNEWTONMAX 50\nNEWTONSTALLMAX 0\n"
# (2026-12-16) user: at most 30 minutes a match.  The strict set costs 15-25 min a full-history run;
# the deck's own settings (the production run) about 1 min.  --conv tight brings the strict set back.
CONV = {"deck": "", "tight": TIGHT}
LOG = R / "runs/norne_wf/adjoint_hm.log"
# LINE = "-" * 78
LINE = "-" * 115  # the full width of the iteration table (2026-12-16)


def say(msg=""):
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8", newline="\n") as f:
        f.write(str(msg) + "\n")


def wsl(p: Path) -> str:
    s = str(Path(p).resolve()).replace("\\", "/")
    return f"/mnt/{s[0].lower()}{s[2:]}"


def well_table(vec, q, names):
    """(rows, wells) of a summary vector; a well the run has not opened yet (no column) is 0"""
    cols = vec[q]
    have = [w for w in names if w in cols.columns.get_level_values(0)]
    v = cols[have]
    a = np.array(v.iloc[find_first_numeric_row(v):].to_numpy(float), copy=True)
    out = np.zeros((a.shape[0], len(names)))
    for c, w in enumerate(have):
        out[:, names.index(w)] = a[:, c]
    out[out < 0] = 0
    return out


# ------------------------------------------------------------------ the case
class Case:
    def __init__(self, work: Path, assim: int, gpu: str, conv: str = "deck"):
        self.work, self.gpu = work, gpu
        self.conv = CONV[conv]
        sd = SUR / "simulator_data"
        self.sd = sd
        self.maxK = float(np.ravel(sio.loadmat(SUR / "data" / "conversions.mat")["maxK"])[0])
        # grid, active cells, geometry
        self.idx, dims = active_index(SUR / "TRUE_MODEL_NVRS" / "FULLNORNE.EGRID")
        assert dims == (NX, NY, NZ), dims
        self.act = self.idx >= 0
        self.na = int(self.act.sum())
        g = np.flatnonzero(self.act)
        self.gi, self.gj, self.gk = g % NX, (g // NX) % NY, g // (NX * NY)
        self.dx, self.dy, self.dz = self._geometry(sd / "FULLNORNE2.EGRID")  # corner-point grid; the run EGRID holds placeholder sizes
        self.ntg = self._read_prop(sd / "ntg.dat", "NTG")[self.act]
        self.fz = self._kvkh(sd / "FULLNORNE.DATA")[self.gk]
        # faults: names in multflt.dat order, faces from FAULTS
        self.fnames = [ln.split()[0] for ln in (sd / "multflt.dat").read_text().splitlines()
                       if len(ln.split()) > 1 and re.match(r"^[0-9.eE+-]+$", ln.split()[1].rstrip("/"))]
        self.faces = self._faults(sd)
        # truth: the NVRS-CUDA run of the true model, every report step
        self.producers, self.t, self.d = self._truth(assim)
        self.cells = self._well_cells()

    # -- geometry from the corner-point grid
    @staticmethod
    def _geometry(egrid):
        rec = dict((k, a) for k, a in read_ecl(egrid) if k in ("COORD", "ZCORN", "ACTNUM"))
        coord = np.asarray(rec["COORD"], float).reshape(NY + 1, NX + 1, 6)
        z = np.asarray(rec["ZCORN"], float).reshape(NZ, 2, NY, 2, NX, 2)
        top = z[:, 0].mean(axis=(2, 4))      # (NZ, NY, NX) mean of the 4 top corners
        bot = z[:, 1].mean(axis=(2, 4))
        dz = np.abs(bot - top)
        px, py = coord[..., 0], coord[..., 1]
        ex = np.hypot(np.diff(px, axis=1), np.diff(py, axis=1))     # (NY+1, NX)
        ey = np.hypot(np.diff(px, axis=0), np.diff(py, axis=0))     # (NY, NX+1)
        dx = 0.5 * (ex[:-1] + ex[1:])                               # (NY, NX)
        dy = 0.5 * (ey[:, :-1] + ey[:, 1:])
        act = np.asarray(rec["ACTNUM"]) > 0
        full = lambda a2: np.broadcast_to(a2, (NZ, NY, NX)).ravel()  # noqa: E731
        return full(dx)[act], full(dy)[act], dz.ravel()[act]

    @staticmethod
    def _read_prop(path, key):
        toks = path.read_text(errors="replace").split()
        out, on = [], False
        for t in toks:
            if t.upper() == key:
                on = True
                continue
            if not on:
                continue
            if t.startswith("/"):
                break
            if "*" in t:
                n, v = t.split("*")
                out += [float(v)] * int(n)
            else:
                out.append(float(t))
        a = np.asarray(out, float)
        assert a.size == NX * NY * NZ, (path, a.size)
        return a

    @staticmethod
    def _kvkh(deck):
        f = np.ones(NZ)
        for m in re.finditer(r"'PERMZ'\s+([0-9.eE+-]+)\s+\d+\s+\d+\s+\d+\s+\d+\s+(\d+)\s+(\d+)", deck.read_text(errors="replace")):
            f[int(m[2]) - 1:int(m[3])] = float(m[1])
        return f

    def _faults(self, sd):
        txt = re.sub(r"--.*", "", (sd / "FAULT_JUN_05.INC").read_text(errors="replace"))
        body = txt.split("FAULTS", 1)[1]
        out = {}
        for m in re.finditer(r"'?([A-Za-z0-9_]+)'?\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+'?([XYZIJK]-?)'?\s*/", body):
            name = m[1]
            i1, i2, j1, j2, k1, k2 = (int(m[q]) - 1 for q in range(2, 8))
            out.setdefault(name, []).append((i1, i2, j1, j2, k1, k2, m[8].upper().replace("I", "X").replace("J", "Y").replace("K", "Z")))
        return out

    def fault_of_pairs(self, pairs):
        """fault index (multflt.dat order) of every connection pair, -1 if none"""
        key = {}
        for f, name in enumerate(self.fnames):
            for (i1, i2, j1, j2, k1, k2, face) in self.faces.get(name, []):
                for k in range(k1, k2 + 1):
                    for j in range(j1, j2 + 1):
                        for i in range(i1, i2 + 1):
                            if face in ("X", "X-"):
                                o = (i + (1 if face == "X" else -1), j, None)
                            elif face in ("Y", "Y-"):
                                o = (i, j + (1 if face == "Y" else -1), None)
                            else:
                                o = (i, j, k + (1 if face == "Z" else -1))
                            key[(i, j, k) + o] = f
        a, b = pairs[:, 0], pairs[:, 1]
        out = np.full(len(pairs), -1)
        for n in range(len(pairs)):
            p, q = a[n], b[n]
            for u, v in ((p, q), (q, p)):
                ci, cj, ck = int(self.gi[u]), int(self.gj[u]), int(self.gk[u])
                ni, nj, nk = int(self.gi[v]), int(self.gj[v]), int(self.gk[v])
                f = key.get((ci, cj, ck, ni, nj, None), key.get((ci, cj, ck, ni, nj, nk), -1))
                if f >= 0:
                    out[n] = f
                    break
        return out

    def _truth(self, assim):
        raw = __import__("pandas").read_excel(self.sd / "Flow.xlsx", header=None)
        names = [str(x) for x in raw.iloc[1, 1:23]]
        here = os.getcwd()
        os.chdir(SUR / "TRUE_MODEL_NVRS")
        vec = EclBinaryParser("FULLNORNE").read_vectors()
        os.chdir(here)
        t = vec["TIME"]
        t = t.iloc[find_first_numeric_row(t):].to_numpy(float).ravel()
        d = {}
        for q in ("WOPR", "WWPR", "WGPR"):
            v = vec[q][names]
            a = np.array(v.iloc[find_first_numeric_row(v):].to_numpy(float), copy=True)
            a[a < 0] = 0
            d[q] = a[:assim]
        return names, t[:assim], d

    def _well_cells(self):
        cells = {}
        for c in read_compdat(self.sd / "FULLNORNE.DATA"):
            if c.well not in self.producers:
                continue
            for k in range(c.k1, c.k2 + 1):
                g = (c.i - 1) + NX * (c.j - 1) + NX * NY * (k - 1)
                if 0 <= g < self.idx.size and self.idx[g] >= 0 and int(self.idx[g]) not in cells.setdefault(c.well, []):
                    cells[c.well].append(int(self.idx[g]))
        missing = [w for w in self.producers if not cells.get(w)]
        assert not missing, f"no completions found for {missing}"
        return cells

    # -- observations
    noise = "norne"  # (2026-12-16) aREKI's data rule; "flat": 25 % of the datum, floor 5 % of the largest

    def sigma(self):
        s = {}
        for q, a in self.d.items():
            if self.noise == "norne":
                # aREKI (Norne ensemble_generation / history_matching): data <= 1e-4 dropped (NaN here),
                # each datum scaled by s = 10^-floor(log10 d) into [1, 10), variance 0.25 x the scaled
                # datum; in raw units sd = sqrt(0.25 d s) / s
                d = np.abs(np.asarray(a, float))
                sd = np.full_like(d, np.nan)
                k = d > 1e-4
                sc = 10.0 ** (-np.floor(np.log10(d[k])))
                sd[k] = np.sqrt(0.25 * d[k] * sc) / sc
                s[q] = sd
                continue
            floor = 0.05 * float(np.max(np.abs(a))) if np.any(a) else 1.0
            s[q] = 0.25 * np.maximum(np.abs(a), floor)
        return s

    def write_wellobs(self, path: Path, scale):
        kind = {"WOPR": 0, "WWPR": 1, "WGPR": 2}
        sg = self.sigma()
        L = ["# NVRS_ADJ_WELLOBS: Norne producers, true NVRS model (runs/norne_wf/adjoint_hm.py)"]
        L += [f"W {i} {len(self.cells[w])} " + " ".join(map(str, self.cells[w])) for i, w in enumerate(self.producers)]
        L += [f"S {k} {s:.12g}" for k, s in enumerate(scale)]
        n = 0
        for q, a in self.d.items():
            for it, tt in enumerate(self.t):
                for iw in range(len(self.producers)):
                    if not np.isfinite(sg[q][it, iw]):
                        continue  # dropped datum (aREKI: <= 1e-4)
                    L.append(f"O {tt:.10g} {iw} {kind[q]} {a[it, iw]:.10g} {sg[q][it, iw]:.10g}")
                    n += 1
        path.write_text("\n".join(L) + "\n", newline="\n")
        return n

    # -- one NVRS-CUDA run of the model (k mD, phi, fault multipliers)
    def run(self, tag, k_md, phi, flt, wobs: Path, adjoint=True, dtseq: Path | None = None, tend=None,
            objonly=False):
        d = self.work / tag
        if d.exists():
            shutil.rmtree(d)
        fld = d / "field"
        fld.mkdir(parents=True)
        for f in self.sd.iterdir():
            if f.is_file() and f.name not in ("permx.dat", "porosity.dat", "multflt.dat") and not f.name.startswith("Flow"):
                try:
                    os.link(f, fld / f.name)
                except OSError:
                    shutil.copy2(f, fld / f.name)
        full_k = np.zeros(NX * NY * NZ)
        full_p = np.zeros(NX * NY * NZ)
        full_k[self.act], full_p[self.act] = k_md, phi
        np.savetxt(fld / "permx.dat", full_k.astype(np.float32), fmt="%.4f", header="PERMX", footer="/", comments="")
        np.savetxt(fld / "porosity.dat", full_p.astype(np.float32), fmt="%.4f", header="PORO", footer="/", comments="")
        mf = ["MULTFLT"] + [f"{n} {float(v):.8g} /" for n, v in zip(self.fnames, flt)] + ["/"]
        (fld / "multflt.dat").write_text("\n".join(mf) + "\n", newline="\n")
        txt = (R / "decks" / "NORNE.DATA").read_text().replace("\r", "")
        lines = []
        for ln in txt.split("\n"):
            if ln.startswith("FIELDDECK "):
                ln = f"FIELDDECK  {wsl(fld / 'FULLNORNE.DATA')}"
            elif ln.startswith("OUTDIR ") or ln.startswith("CASENAME "):
                continue
            lines.append(ln)
        extra = self.conv + ("ADJOINT 1\n" if adjoint else "") + "CASENAME FULLNORNE\n"
        if dtseq is not None:
            extra += f"DTSEQFILE {wsl(dtseq)}\nDTKEEP 1\n"
        extra += f"TEND {float(tend if tend is not None else self.t[-1]):.10g}\nOUTDIR out\n"
        (d / "CASE.DATA").write_text("\n".join(lines) + "\n" + extra, newline="\n")
        env = "NVRS_AUTOPLOT=0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=" + self.gpu
        if adjoint:
            env += f" NVRS_ADJ_CELLS=1 NVRS_ADJ_TOL={ADJ_TOL} NVRS_ADJ_WELLOBS={wsl(wobs)}" + (" NVRS_ADJ_OBJONLY=1" if objonly else "")
        t0 = time.time()
        r = subprocess.run(["wsl", "-d", "Ubuntu-24.04", "--", "bash", "-lc", f"cd {wsl(d)} && env {env} mpirun --bind-to none -n 1 {BIN} CASE.DATA"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        (d / "nvrs.log").write_text(r.stdout + "\n" + r.stderr, encoding="utf-8")
        m = re.findall(r"\[adjoint\] objective ([-+0-9.eE]+)", r.stdout)
        if r.returncode != 0 or (adjoint and not m):
            raise RuntimeError(f"NVRS run {tag} failed (exit {r.returncode}); see {d / 'nvrs.log'}")
        return d / "out", (float(m[-1]) if m else float("nan")), time.time() - t0

    # -- chain rule to (k / maxK, phi, log fault multiplier)
    def gradient(self, out: Path, k_md, phi, fault_idx=None):
        F, pairs, gT, gWI, gPV = read_cell_gradient(out, self.na)
        i, j = pairs[:, 0], pairs[:, 1]
        vert = (self.gi[i] == self.gi[j]) & (self.gj[i] == self.gj[j])
        # half-length / (k_dir ntg) on each side; sideways the half-length along the pair's direction
        Lx = np.where(self.gi[i] != self.gi[j], 1.0, 0.0)
        half_i = np.where(vert, self.dz[i] / (self.fz[i] * k_md[i]),
                          (Lx * self.dx[i] + (1 - Lx) * self.dy[i]) / (k_md[i] * self.ntg[i]))
        half_j = np.where(vert, self.dz[j] / (self.fz[j] * k_md[j]),
                          (Lx * self.dx[j] + (1 - Lx) * self.dy[j]) / (k_md[j] * self.ntg[j]))
        s = half_i + half_j
        glnk = np.zeros(self.na)
        np.add.at(glnk, i, gT * half_i / s)
        np.add.at(glnk, j, gT * half_j / s)
        glnk += gWI
        gm = glnk / (k_md / self.maxK)                  # d/d(k / maxK) = d/dln k / (k / maxK)
        gphi = gPV / phi
        # if fault_idx is None:
        #     fault_idx = self.fault_of_pairs(pairs)
        # (2026-12-16) the connection list changes between runs (123,903 vs 129,885 pairs once the
        # rock moved: connections whose transmissibility drops out are not written), so the fault of
        # each pair is looked up by the pair itself, cached across runs, never by its position
        code = pairs[:, 0].astype(np.int64) * self.na + pairs[:, 1].astype(np.int64)
        cache = self.__dict__.setdefault("_fault_cache", {})
        new = np.array([c not in cache for c in code.tolist()], bool)
        if new.any():
            for c, f in zip(code[new].tolist(), self.fault_of_pairs(pairs[new]).tolist()):
                cache[c] = f
        fault_idx = np.array([cache[c] for c in code.tolist()], int)
        gf = np.zeros(len(self.fnames))
        on = fault_idx >= 0
        np.add.at(gf, fault_idx[on], gT[on])
        return float(F), gm, gphi, gf, fault_idx


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "hm"])
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--assim", type=int, default=200, help="report steps assimilated")
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--eps", type=float, default=1e-2)
    ap.add_argument("--skip-check", action="store_true")
    # (2026-12-16) start: the prior mean, or the HM competition's champion (aREKI best); the prior
    # term stays centred on the prior mean either way (the same MAP problem from two starts)
    # ap.add_argument("--start", choices=["prior", "champion"], default="prior")
    ap.add_argument("--start", choices=["prior", "champion", "mean"], default="prior",
                    help="prior mean, the aREKI champion (best), or the aREKI mean")
    ap.add_argument("--conv", choices=["deck", "tight"], default="deck")
    # (2026-12-16) user: dv08 too slow, back to the residual-normalised step with Armijo / strong Wolfe
    # ap.add_argument("--method", choices=["dv08", "dorn", "lbfgs"], default="dorn",
    # (2026-12-16, user) lm: Levenberg-Marquardt on a finite-difference Jacobian (Frechet derivative) of the
    # weighted residuals in the reduced coordinates, no adjoint; the adjoint's permeability gradient failed
    # its check (482 %)
    ap.add_argument("--lm-h", type=float, default=0.5, help="lm: forward-difference step in prior standard deviations")
    ap.add_argument("--lm-par", type=int, default=2, help="lm: NVRS-CUDA runs at once on the GPU")
    ap.add_argument("--dct-box", default="", help="dct: keep the lowest-frequency box nz,ny,nx of each field (e.g. 2,6,3) instead of --dct-energy")
    ap.add_argument("--method", choices=["dv08", "dorn", "lbfgs", "lm"], default="dorn",
                    help="dorn: propagation-backpropagation, residual-normalised step, 1 run an iteration")
    ap.add_argument("--relax", type=float, default=0.5, help="relaxation lambda of the dorn step")
    ap.add_argument("--sob-alpha", type=float, default=1.0, help="dv08: alpha of (alpha I - beta Laplacian)^-1")
    ap.add_argument("--sob-beta", type=float, default=0.08, help="dv08: beta of (alpha I - beta Laplacian)^-1")
    ap.add_argument("--noise", choices=["norne", "flat"], default="norne",
                    help="norne: aREKI's rule (drop <= 1e-4, power-of-ten scaling, var 0.25 x scaled datum); flat: 25 %% of the datum, floor 5 %% of the largest")
    ap.add_argument("--dct-energy", type=float, default=0.99,
                    help="dct: share of the start field's anomaly energy (DCT coefficients past the mean) to keep and update")
    ap.add_argument("--kvar", choices=["kmax", "logk"], default="logk",
                    help="the optimiser's permeability variable: k/maxK, or ln(k/maxK) (sensitivity even across cells); "
                         "the simulator, the saved model and every other tool still see k/maxK and mD")
    ap.add_argument("--fix-dt", action="store_true",
                    help="every run of the match on the first run's accepted substeps (DTSEQFILE): a smooth cost for the line search")
    ap.add_argument("--param", choices=["cells", "pca", "dct"], default="cells",
                    help="cells: every cell's k/maxK and porosity; pca: coefficients of the prior ensemble's principal components")
    ap.add_argument("--pca-energy", type=float, default=0.99, help="pca: share of the prior variance the kept components hold")
    ap.add_argument("--budget-min", type=float, default=30.0, help="wall-clock limit of the match, minutes")
    a = ap.parse_args()
    global LOG
    if a.start != "prior":
        LOG = LOG.with_name(f"adjoint_hm_{a.start}.log")
    if os.environ.get("ADJ_HM_TEST"):  # (2026-12-16) test runs: own log and folder, off the GUI
        LOG = Path(os.environ["ADJ_HM_TEST"]) / "adjoint_hm_test.log"
    a.iters = min(a.iters, 10)  # the user's cap
    work = (Path(os.environ["ADJ_HM_TEST"]) if os.environ.get("ADJ_HM_TEST") else R / "runs/norne_wf/adjoint_hm") / (time.strftime("%Y%m%d_%H%M%S") + ("" if a.start == "prior" else f"_{a.start}")
                                               + ("" if a.param == "cells" else f"_{a.param}"))
    work.mkdir(parents=True, exist_ok=True)
    (work / "start.txt").write_text(a.start + "\n")
    # (work / "param.txt").write_text(a.param + "\n")
    (work / "param.txt").write_text(a.param + ("lm" if a.method == "lm" else "") + "\n")
    LOG.write_text("", encoding="utf-8")
    say(LINE + f"\n  Norne history matching with the NVRS-CUDA adjoint   ({time.strftime('%c')})\n" + LINE)
    t_start = time.time()
    case = Case(work, a.assim, a.gpu, a.conv)
    case.noise = a.noise
    say(f"  {'forward':30s} NVRS-CUDA, GPU {a.gpu} (Ada), {BIN}")
    say(f"  {'parameters':30s} {'ln(k/maxK)' if a.kvar == 'logk' else 'k/maxK'} and porosity in {case.na} active cells, {len(case.fnames)} fault multipliers (log)")
    say(f"  {'data':30s} WOPR, WWPR, WGPR of {len(case.producers)} producers, report steps 1-{a.assim} "
        f"(day {case.t[-1]:.0f}), true NVRS model")
    # say(f"  {'noise':30s} 25 % of the datum, floor 5 % of the quantity's largest value")
    say(f"  {'noise':30s} " + ("aREKI's rule: data <= 1e-4 dropped, each datum scaled into [1, 10), variance 0.25 x the scaled datum"
                               if a.noise == "norne" else "25 % of the datum, floor 5 % of the quantity's largest value"))
    say(f"  {'convergence':30s} " + (CONV[a.conv].strip().replace("\n", "; ") or "the deck's own (production settings)"))
    say(f"  {'time budget':30s} {a.budget_min:.0f} minutes for the match; the best model so far is kept when it runs out")
    say(f"  {'work folder':30s} {work.relative_to(R)}\n" + LINE)

    # prior: the 110 labelled members
    st = pickle.load(gzip.open(SUR / "data" / "static.pkl.gz"))
    Kall = np.asarray(st["ensemble"], float)
    Pall = np.asarray(st["ensemblep"], float)
    Fall = np.asarray(st["ensemblefault"], float)
    if Kall.shape[0] != NX * NY * NZ:
        Kall, Pall = Kall.T, Pall.T
    if Fall.shape[0] != len(case.fnames):
        Fall = Fall.T
    # the members are stored in deck order (Fortran: i fastest), the same as the active index
    # (2026-12-16) member 0 of the labelled set is the true model itself: it must not be in the prior
    tk = case._read_prop(case.sd / "permx.dat", "PERMX")
    tp = case._read_prop(case.sd / "porosity.dat", "PORO")
    is_truth = (np.abs(Kall[case.act] - tk[case.act][:, None]).max(0) < 1e-2) & \
               (np.abs(Pall[case.act] - tp[case.act][:, None]).max(0) < 1e-3)
    keep = ~is_truth
    if is_truth.any():
        say(f"  labelled member(s) {np.flatnonzero(is_truth).tolist()} equal the true model: left out of the prior")
    Kall, Pall, Fall = Kall[:, keep], Pall[:, keep], Fall[:, keep]
    Km = Kall[case.act] / case.maxK if Kall.max() > 1.5 else Kall[case.act]
    Pm = Pall[case.act]
    Fl = np.log(np.clip(Fall, 1e-4, 1.0))
    # (2026-12-16, user) --kvar logk: the optimiser works in y = ln(k/maxK); in k/maxK the gradient goes as
    # 1/k, so a few low-k cells dominated it (norms of 1e8 to 1e9) and every step was tiny.  The prior mean,
    # spread, bounds, PCA and DCT bases below are all in y; evaluate() gets k/maxK = exp(y).
    LOGK = a.kvar == "logk"
    Km_lin = Km
    # (2026-12-16, user) the same 1 mD floor as aREKI (NORNE_HM_KMIN), not 1e-3 mD
    KMIN = float(os.environ.get("NORNE_HM_KMIN", "1.0"))
    if LOGK:
        Km = np.log(np.clip(Km, KMIN / case.maxK, 1.0))
    x0 = np.concatenate([Km.mean(1), Pm.mean(1), Fl.mean(1)])
    if LOGK:
        # (2026-12-16) start from the same arithmetic-mean field as before, ln(mean k), not the geometric mean
        # mean(ln k): members floored at 1e-3 mD pulled cells down and choked wells (misfit 2.1e7 vs 5.6e4)
        x0[:case.na] = np.log(np.clip(Km_lin.mean(1), KMIN / case.maxK, 1.0))
    # sp = np.concatenate([np.maximum(Km.std(1), 1e-3), np.maximum(Pm.std(1), 5e-3), np.maximum(Fl.std(1), 0.1)])
    sp = np.concatenate([np.maximum(Km.std(1), 0.05 if LOGK else 1e-3), np.maximum(Pm.std(1), 5e-3), np.maximum(Fl.std(1), 0.1)])
    # lo = np.concatenate([np.full(case.na, 50.0 / case.maxK), np.full(case.na, 0.01), np.full(len(case.fnames), np.log(1e-4))])
    # (2026-12-16) user: aREKI's bounds.  k in [minK, maxK] (conversions.mat, 0 and 4914.8 mD), with
    # 1e-3 mD for minK = 0 (the transmissibility gradient is undefined at k = 0); porosity in aREKI's
    # [Low_P, High_P] = [0.05, 0.5] (ensemble_generation.py); faults in [1e-4, 1]
    minK = float(np.ravel(sio.loadmat(SUR / "data" / "conversions.mat")["minK"])[0])
    # lo = np.concatenate([np.full(case.na, max(minK, 1e-3) / case.maxK), ...
    lo = np.concatenate([np.full(case.na, max(minK, KMIN) / case.maxK), np.full(case.na, 0.05), np.full(len(case.fnames), np.log(1e-4))])
    # hi = np.concatenate([np.full(case.na, 20000.0 / case.maxK), np.full(case.na, 0.6), np.zeros(len(case.fnames))])
    # (2026-12-16) aREKI's bounds: k/maxK <= 1 (maxK = 4914.8 mD, conversions.mat), porosity <= 0.6, faults <= 1;
    # its lower k bound is minK = 0, here minn = 50 mD (a zero k has no log-gradient)
    # hi = np.concatenate([np.ones(case.na), np.full(case.na, 0.6), np.zeros(len(case.fnames))])
    hi = np.concatenate([np.ones(case.na), np.full(case.na, 0.5), np.zeros(len(case.fnames))])
    if LOGK:
        lo[:case.na], hi[:case.na] = np.log(lo[:case.na]), np.log(hi[:case.na])
    x0 = np.clip(x0, lo, hi)
    na, nf = case.na, len(case.fnames)

    def to_real(y):
        """the optimiser's variable -> (k/maxK, phi, log fault multiplier), what evaluate() and split() take"""
        if not LOGK:
            return y
        r = np.array(y, float, copy=True)
        r[:na] = np.exp(r[:na])
        return r
    say(f"  prior: {Km.shape[1]} labelled members, mean and spread per cell "
        f"(k {np.median(to_real(x0)[:na]) * case.maxK:.0f} mD median, phi {np.median(x0[na:2 * na]):.3f} median)")
    xs = x0.copy()
    if a.start in ("champion", "mean"):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import hm_to_deck
        kc, pc, fc, src = hm_to_deck.load_model("BEST" if a.start == "champion" else "MEAN", None)  # 12-16: BEST, CHAMPION may now be the mean
        kc, pc, fc = (np.asarray(v, float).reshape(-1, order="F") for v in (kc, pc, fc))
        mc = kc[case.act] if kc.max() <= 1.0 + 1e-6 else kc[case.act] / case.maxK
        n_low = int((mc <= 0).sum())
        # xs = np.clip(np.concatenate([mc, pc[case.act], np.log(np.clip(fc, 1e-4, 1.0))]), lo, hi)
        mcy = np.log(np.clip(mc, KMIN / case.maxK, 1.0)) if LOGK else mc
        xs = np.clip(np.concatenate([mcy, pc[case.act], np.log(np.clip(fc, 1e-4, 1.0))]), lo, hi)
        say(f"  start = {'champion of the HM competition (aREKI best)' if a.start == 'champion' else 'aREKI mean'}: {Path(src).name}")
        if n_low:
            say(f"  {n_low} active cells of the start model are at 0 mD (aREKI's minK); they start at the floor")
    else:
        say("  start = prior mean")
    np.savez_compressed(work / "start_model.npz", x=to_real(xs))

    def split(x):
        return x[:na] * case.maxK, x[na:2 * na], np.exp(x[2 * na:])

    # unit factors simulator -> summary (METRIC sm3/day), from a short calibration run
    wobs = work / "obs.wobs"
    case.write_wellobs(wobs, (1, 1, 1, 1, 1))
    # k0, p0, f0 = split(xs)
    k0, p0, f0 = split(to_real(xs))  # (2026-12-16) xs is ln(k/maxK) with --kvar logk
    out, _, tc = case.run("calib", k0, p0, f0, wobs, tend=case.t[min(19, len(case.t) - 1)])
    w = np.loadtxt(out / "adjoint_wellobs.txt", comments="#", ndmin=2)
    os.chdir(out)
    vec = EclBinaryParser("FULLNORNE").read_vectors()
    os.chdir(R)
    tt = vec["TIME"]
    tt = tt.iloc[find_first_numeric_row(tt):].to_numpy(float).ravel()
    scale = [1.0] * 5
    for kind, q in enumerate(("WOPR", "WWPR", "WGPR")):
        A = well_table(vec, q, case.producers)
        rat = []
        for row in w[w[:, 2] == kind]:
            it = int(np.argmin(np.abs(tt - row[0])))
            if abs(tt[it] - row[0]) < 1e-3 and abs(row[3]) > 1e-9 and abs(A[it, int(row[1])]) > 1e-6:
                rat.append(A[it, int(row[1])] / row[3])
        if rat:
            scale[kind] = float(np.median(rat))
            say(f"  unit factor {q}: {scale[kind]:.8g} (spread {np.min(rat):.6g} to {np.max(rat):.6g}, {len(rat)} values)")
    # water and oil are both liquid surface rates in the same units: early steps have no water to
    # calibrate on, and a factor of 1 would weight the water data 6.3 times wrong (2026-12-16)
    if scale[1] == 1.0 and scale[0] != 1.0:
        scale[1] = scale[0]
        say(f"  unit factor WWPR: {scale[1]:.8g} (no water in the calibration steps: the oil factor, same liquid unit)")
    n_obs = case.write_wellobs(wobs, scale)
    say(f"  {n_obs} observations written ({tc:.0f} s calibration run)\n" + LINE)

    fidx = {}

    def evaluate(x, tag, objonly=False, dtseq=None):
        k, p, f = split(x)
        out, F, dt = case.run(tag, k, p, f, wobs, dtseq=dtseq, objonly=objonly)
        if objonly:
            return F, None, dt, out
        F, gm, gp, gf, fi = case.gradient(out, k, p, fidx.get("i"))
        fidx["i"] = fi
        # f = exp(x_f): dF/dx_f = dF/dlog f
        return F, np.concatenate([gm, gp, gf]), dt, out

    # ---- gradient check: g . v against central differences of full runs on the same substeps
    if a.mode == "check" or not a.skip_check:
        say("  Gradient check: adjoint g.v against central differences, same substeps\n")
        # F0, g0, dt0, out0 = evaluate(xs, "check_base")
        F0, g0, dt0, out0 = evaluate(to_real(xs), "check_base")  # (2026-12-16) xs is in the optimiser's variable
        nf_ = int((fidx["i"] >= 0).sum())
        say(f"  base run: F = {F0:.6g}, {dt0:.0f} s; {nf_} connection pairs on fault faces")
        dts = out0 / "dt_sequence.txt"
        rng = np.random.default_rng(0)
        rows = []
        for name, sl in (("permeability", slice(0, na)), ("porosity", slice(na, 2 * na)), ("faults", slice(2 * na, 2 * na + nf))):
            v = np.zeros_like(x0)
            v[sl] = sp[sl] * rng.standard_normal(sl.stop - sl.start)
            e = a.eps
            # (2026-12-16) in the optimiser's variable: y = ln(k/maxK) with --kvar logk, dF/dy = k/maxK dF/d(k/maxK)
            Fp, _, _, _ = evaluate(to_real(np.clip(xs + e * v, lo, hi)), f"check_{name}_p", objonly=True, dtseq=dts)
            Fm, _, _, _ = evaluate(to_real(np.clip(xs - e * v, lo, hi)), f"check_{name}_m", objonly=True, dtseq=dts)
            gy = np.array(g0, float, copy=True)
            if LOGK:
                gy[:na] *= np.exp(xs[:na])
            fd, ad = (Fp - Fm) / (2 * e), float(gy @ v)
            rel = abs(ad - fd) / max(abs(fd), 1e-30)
            rows.append((name, ad, fd, rel))
            say(f"  {name:14s} adjoint {ad:13.6g}   central difference {fd:13.6g}   relative difference {rel:7.2%}")
        json.dump({"rows": rows}, open(work / "check.json", "w"))
        if a.mode == "check":
            return 0
        bad = [r for r in rows if r[3] > 0.05]
        if bad:
            say(f"  gradient check above 5 % for {', '.join(r[0] for r in bad)}: the match is not started")
            return 1
        say(LINE)

    # ---- L-BFGS-B on whitened z: x = x0 + sp z
    from scipy.optimize import minimize
    hist = []
    best = {"J": np.inf}
    it = [0]  # L-BFGS iteration the next run belongs to (line-search runs share it)
    # one table, like train.py's epoch log (2026-12-16)
    COLS = (f"  {'iteration':>9s} | {'run':4s} | {'data misfit':>12s} | {'prior term':>11s} | {'cost J':>12s} | "
            f"{'J / J0':>7s} | {'grad norm':>9s} | {'run time':>8s} | {'elapsed':>8s} | {'best':4s} |")

    class Budget(Exception):
        pass

    DTS = [None]
    retry = [False]  # (2026-12-16) the row is the shorter retry step of the same iteration ("5/10 r")

    def fg(z, objonly=False):
        # x = np.clip(x0 + sp * z, lo, hi)
        xr = to_x(z) if PC is not None else x0 + sp * z
        x = np.clip(xr, lo, hi)
        clipped = xr != x  # (2026-12-16) d clip / dx = 0 there: those cells pass no gradient
        tag = f"E{len(hist):03d}"
        last = max([h.get("time", 0) for h in hist] or [0])
        if hist and time.time() - t_start + last > 60 * a.budget_min:
            raise Budget()
        if a.fix_dt and DTS[0] is None:
            # (2026-12-16) record the substeps with one forward run of the start, then evaluate the start
            # itself on them: the adaptive run (397 substeps) and the imposed ones (398-399) differed by
            # 2-5 % in misfit for the same rock, more than a short step gains
            _, _, dt0_, out0_ = evaluate(to_real(x), "E000_dt", objonly=True)
            if (out0_ / "dt_sequence.txt").exists():
                DTS[0] = out0_ / "dt_sequence.txt"
                say(f"  substeps recorded from a forward run of the start ({dt0_:.0f} s); every run below imposes them")
            else:
                say(f"  no dt_sequence.txt from the forward run of the start: the first full run records them")
        try:
            # F, g, dt, out = evaluate(x, tag, objonly=objonly)
            # F, g, dt, out = evaluate(x, tag, objonly=objonly, dtseq=DTS[0] if a.fix_dt else None)
            F, g, dt, out = evaluate(to_real(x), tag, objonly=objonly, dtseq=DTS[0] if a.fix_dt else None)
            if g is not None and LOGK:
                g = np.array(g, float, copy=True)
                g[:na] *= np.exp(x[:na])  # dF/dy = dF/d(k/maxK) * k/maxK
            if a.fix_dt and DTS[0] is None and (out / "dt_sequence.txt").exists():
                DTS[0] = out / "dt_sequence.txt"  # (2026-12-16) the first run's substeps for every later run
        except RuntimeError as e:
            # say(f"  {it[0] + 1:>4d}/{a.iters:<4d} | {tag} | run failed: {e}")
            say(f"  {it[0] + 1:>4d}/{a.iters:<2d}{' r' if retry[0] else '  '} | {tag} | run failed: {e}")
            J = 1e3 * max(best["J"] if np.isfinite(best["J"]) else 1e6, 1.0)
            hist.append({"tag": tag, "J": J, "failed": True})
            return J, np.zeros_like(z)
        reg = 0.5 * float(z @ z) if a.method != "dv08" else 0.0  # dv08: J = 1/2 |R(K)|^2, eq. (21)
        J = F + reg
        # (2026-12-16) objonly: a forward-only trial (no adjoint), no gradient
        if g is not None:
            g = np.where(clipped, 0.0, g)
        gz = None if g is None else (to_gz(g, z) if PC is not None else g * sp + (z if a.method != "dv08" else 0.0))
        gnorm = float(np.linalg.norm(gz)) if gz is not None else float("nan")
        hist.append({"tag": tag, "F": F, "reg": reg, "J": J, "gnorm": gnorm, "time": dt})
        # say(f"  {tag}  data misfit {F:13.6g}   prior term {reg:11.5g}   J {J:13.6g}   |grad| {np.linalg.norm(gz):10.4g}   {dt:5.0f} s")
        J0 = hist[0].get("J", J)
        # say(f"  {it[0] + 1:>4d}/{a.iters:<4d} | {tag} | {F:12.5g} |
        say(f"  {it[0] + 1:>4d}/{a.iters:<2d}{' r' if retry[0] else '  '} | {tag} | {F:12.5g} | {reg:11.4g} | {J:12.5g} | {J / J0:7.3f} | "
            f"{(f'{gnorm:9.1f}' if gz is not None else f'{chr(45):>9s}')} | {dt:6.0f} s | {(time.time() - t_start) / 60:6.1f} m | {'*' if (J < best['J'] and gz is not None) else '':^4s} |")
        if J < best["J"] and gz is not None:
            # best.update(J=J, F=F, x=x.copy(), tag=tag)
            best.update(J=J, F=F, x=to_real(x), tag=tag)  # saved and split in k/maxK
        for f in out.glob("state_*.bin"):
            f.unlink()  # keep the summaries, not the states
        return J, gz

    zlo, zhi = (lo - x0) / sp, (hi - x0) / sp
    z_start = (xs - x0) / sp
    PC = None
    if a.param == "pca":
        # (2026-12-16) reduced space: k/maxK and porosity of every cell from the principal components of the
        # prior ensemble, whitened per cell by sp: x_kp = xb + sp * (M xi), M = U_r S_r of the scaled anomalies
        # A = (X - mean) / sp / sqrt(N - 1); faults stay one coefficient each.  The adjoint gradient over the
        # cells maps to xi by one product: dJ/dxi = M^T (sp * dF/dx) + xi.  The base xb is the start model
        # (prior mean, or the champion), so xi = 0 at the start and the prior term 1/2 |xi|^2 is centred there.
        import torch
        Xkp = np.vstack([Km, Pm])
        A = (Xkp - Xkp.mean(1, keepdims=True)) / sp[:2 * na, None] / np.sqrt(Xkp.shape[1] - 1)
        U, S, _ = torch.linalg.svd(torch.tensor(A, device="cuda"), full_matrices=False)
        U, S = U.cpu().numpy(), S.cpu().numpy()
        en = np.cumsum(S ** 2) / np.sum(S ** 2)
        r_ = int(min(np.searchsorted(en, a.pca_energy) + 1, len(S) - 1))
        PC = {"M": U[:, :r_] * S[:r_], "xb": xs[:2 * na].copy(), "r": r_}
        say(f"  {'parameters':30s} {r_} principal components of the {Xkp.shape[1]}-member prior ({'ln(k/maxK)' if LOGK else 'k/maxK'} and porosity jointly, "
            f"{en[r_ - 1]:.1%} of its variance) + {nf} fault multipliers = {r_ + nf} numbers instead of {2 * na + nf}")

        def to_x(z):
            xi = z[:r_]
            return np.concatenate([PC["xb"] + sp[:2 * na] * (PC["M"] @ xi), x0[2 * na:] + sp[2 * na:] * z[r_:]])

        def to_gz(g, z):
            return np.concatenate([PC["M"].T @ (g[:2 * na] * sp[:2 * na]) + z[:r_], g[2 * na:] * sp[2 * na:] + z[r_:]])

        zlo = np.concatenate([np.full(r_, -np.inf), zlo[2 * na:]])
        zhi = np.concatenate([np.full(r_, np.inf), zhi[2 * na:]])
        z_start = np.concatenate([np.zeros(r_), z_start[2 * na:]])
    DC = None
    if a.param == "dct":
        # (2026-12-16) user: DCT of the start model's k/maxK and porosity (3-D, orthonormal, on the full
        # 46 x 112 x 22 grid, inactive cells at the active mean); the coefficients holding --dct-energy of the
        # field's anomaly energy (the mean term always kept) are the unknowns, the rest stay at the start
        # values; x = IDCT(c) on the active cells.  Coefficients whitened by their spread over the prior
        # members' DCTs: c = c0 + s z, prior term 1/2 |z|^2.  The orthonormal IDCT's adjoint is the DCT, so
        # dJ/dz = s * DCT(dF/dx on the grid)[kept] + z.  No matrices: one FFT each way.
        from scipy.fft import dctn, idctn
        shp = (NZ, NY, NX)

        def grid(v, fill):
            gfull = np.full(NX * NY * NZ, fill)
            gfull[case.act] = v
            return gfull.reshape(shp)

        DC = {"blocks": []}
        for o, Xm in ((0, Km), (na, Pm)):
            v0 = xs[o:o + na]
            C0 = dctn(grid(v0, float(v0.mean())), norm="ortho").ravel()
            e = C0 ** 2
            e[0] = 0.0
            order = np.argsort(e)[::-1]
            cum = np.cumsum(e[order]) / max(e.sum(), 1e-300)
            nk = int(np.searchsorted(cum, a.dct_energy) + 1)
            K = np.r_[0, order[:nk]]
            K = np.unique(K)
            if a.dct_box:
                # (2026-12-16) the lowest frequencies only: a box in (z, y, x) wavenumbers, the mean term included
                bz, by, bx = (int(v) for v in a.dct_box.split(","))
                K = np.arange(C0.size).reshape(shp)[:bz, :by, :bx].ravel()
            Cm = np.stack([dctn(grid(Xm[:, j], float(Xm[:, j].mean())), norm="ortho").ravel()[K] for j in range(Xm.shape[1])], 1)
            sK = np.maximum(Cm.std(1), 1e-6 * max(np.abs(C0[K]).max(), 1e-12))
            DC["blocks"].append({"o": o, "C0": C0, "K": K, "s": sK})
            _share = float((C0[K][1:] ** 2).sum() / max(e.sum(), 1e-300))
            say(f"  {'DCT ' + (('ln(k/maxK)' if LOGK else 'k/maxK') if o == 0 else 'porosity'):30s} {K.size} of {C0.size} coefficients "
                f"({100.0 * K.size / C0.size:.2f} %) hold {_share:.0%} of the start field's anomaly energy (+ the mean)"
                + (f", the lowest-frequency box {a.dct_box} (z, y, x)" if a.dct_box else ""))
        nz_ = sum(b["K"].size for b in DC["blocks"])
        say(f"  {'parameters':30s} {nz_} DCT coefficients + {nf} fault multipliers = {nz_ + nf} numbers instead of {2 * na + nf}")

        def to_x(z):
            out, q = [], 0
            for b in DC["blocks"]:
                C = b["C0"].copy()
                C[b["K"]] += b["s"] * z[q:q + b["K"].size]
                q += b["K"].size
                out.append(idctn(C.reshape(shp), norm="ortho").ravel()[case.act])
            return np.concatenate(out + [x0[2 * na:] + sp[2 * na:] * z[q:]])

        def to_gz(g, z):
            out, q = [], 0
            for b in DC["blocks"]:
                G = dctn(grid(g[b["o"]:b["o"] + na], 0.0), norm="ortho").ravel()
                out.append(b["s"] * G[b["K"]] + z[q:q + b["K"].size])
                q += b["K"].size
            return np.concatenate(out + [g[2 * na:] * sp[2 * na:] + z[q:]])

        zlo = np.concatenate([np.full(nz_, -np.inf), zlo[2 * na:]])
        zhi = np.concatenate([np.full(nz_, np.inf), zhi[2 * na:]])
        z_start = np.concatenate([np.zeros(nz_), z_start[2 * na:]])
        PC = DC  # the same map hooks in fg
    # say(f"  L-BFGS-B, at most {a.iters} iterations, {a.budget_min:.0f} minutes; * in the best column marks a new lowest cost; r marks a shorter retry step of the same iteration\n" + LINE)
    if a.method == "dv08":
        say(f"  Dorn & Villegas (Inverse Problems 24, 2008), pixel-by-pixel case (one region, no level set):\n"
            f"  J = 1/2 |R(K)|^2 (21); gradient R'(K)*R(K) from the NVRS-CUDA adjoint (18); well cells held (known from logs);\n"
            f"  gradient projected to W1 by (alpha I - beta Laplacian)^-1, alpha {a.sob_alpha:g}, beta {a.sob_beta:g} (35);\n"
            f"  K(t + tau) = K(t) - tau C grad (31), C per group (perm, porosity, faults); tau by Armijo and strong Wolfe\n"
            f"  {a.iters} iterations, {a.budget_min:.0f} minutes; * in the best column marks a new lowest cost; r marks a shorter retry step of the same iteration\n" + LINE)
    elif a.method == "dorn":
        say(f"  propagation-backpropagation (Dorn; Villegas et al.): forward run, adjoint back-propagation of the residual,\n"
            f"  step tau = lambda (J - J*) / |g|^2 with J* = N_obs / 2 = {0.5 * n_obs:.0f} (noise level), lambda = {a.relax:g};\n"
            f"  Armijo (c1 1e-4) and strong Wolfe (c2 0.9) on every step, the slope from the run's own adjoint gradient;\n"
            f"  Armijo fails: one cubic step; Wolfe fails: lambda x2 (too short) or x0.5 (overshoot). 1 run, 2 at most\n"
            f"  {a.iters} iterations, {a.budget_min:.0f} minutes; * in the best column marks a new lowest cost; r marks a shorter retry step of the same iteration\n" + LINE)
    elif a.method == "lm":
        say(f"  Levenberg-Marquardt on the weighted residuals r = (y - d) / sigma and the prior z: J = 1/2 |r|^2 + 1/2 |z|^2;\n"
            f"  Jacobian dr/dz by forward differences (step {a.lm_h:g} prior standard deviations), one forward run per unknown,\n"
            f"  {a.lm_par} at a time; step (Jr'Jr + I + mu diag) dz = -(Jr' r + z), three mu tried at once, Broyden updates between\n"
            f"  full Jacobians; every run on the substeps of the start's forward run; {a.iters} iterations, {a.budget_min:.0f} minutes\n" + LINE)
    else:
        say(f"  L-BFGS (10 pairs) with an Armijo test; a failed step gets one cubic retry, forward only (no adjoint);\n"
            f"  {a.iters} iterations, {a.budget_min:.0f} minutes; * in the best column marks a new lowest cost; r marks a shorter retry step of the same iteration\n" + LINE)
    if a.method != "lm":
        say(COLS + "\n" + LINE)

    # def _next(_z):
    #     it[0] += 1
    # (2026-12-16) scipy's L-BFGS-B spent 3-min runs on line-search trials (first unit step: J 10,928 -> 77,005).
    # Own loop: the first step is sized to cut 20 % of J on the linear model; a trial passing Armijo is
    # accepted with its own gradient (1 run); otherwise one cubic (Hermite) step from J and slope at both
    # ends (Oliver, Reynolds & Liu 2008), 2 runs at most.  Bounds by projection.
    proj = lambda z: np.clip(z, zlo, zhi)  # noqa: E731

    def two_loop(g, S, Y):
        q, al = g.copy(), []
        for s_, y_ in reversed(list(zip(S, Y))):
            r_ = 1.0 / (y_ @ s_)
            al.append(r_ * (s_ @ q))
            q -= al[-1] * y_
        if S:
            q *= (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1])
        for (s_, y_), a_ in zip(zip(S, Y), reversed(al)):
            q += s_ * (a_ - (y_ @ q) / (y_ @ s_))
        return q

    def cubic(J0, d0, J1, d1):
        """minimiser in (0, 1) of the cubic through J and slope at t = 0 and t = 1"""
        b1 = d0 + d1 - 3.0 * (J1 - J0)
        rad = b1 * b1 - d0 * d1
        if rad >= 0 and (d1 - d0 + 2 * np.sqrt(rad)) != 0:
            t = 1.0 - (d1 + np.sqrt(rad) - b1) / (d1 - d0 + 2 * np.sqrt(rad))
        else:
            t = -d0 / (2.0 * (J1 - J0 - d0))  # quadratic from J0, slope and J1
        return float(np.clip(t, 0.05, 0.5))

    iters_done = 0
    try:
      if a.method == "lm":
        import concurrent.futures as cf
        nzv = len(z_start)

        def resid(out):
            w = np.loadtxt(out / "adjoint_wellobs.txt", comments="#", ndmin=2)
            w = w[np.lexsort((w[:, 2], w[:, 1], w[:, 0]))]
            return (w[:, 3] - w[:, 4]) / w[:, 5]

        def fwd(z, tag):
            xr = to_x(z)
            x = np.clip(xr, lo, hi)
            F, _, dt, out = evaluate(to_real(x), tag, objonly=True, dtseq=DTS[0])
            r = resid(out)
            for f_ in out.glob("state_*.bin"):
                f_.unlink()
            return F, r, x, dt

        def many(zs, tags):
            with cf.ThreadPoolExecutor(max_workers=max(1, a.lm_par)) as ex:
                return list(ex.map(lambda q: fwd(*q), zip(zs, tags)))

        zc = z_start.copy()  # (2026-12-16) the prior term centred on the start, faults included

        def keep(F, z, x, tag, dt, kind):
            J_ = F + 0.5 * float((z - zc) @ (z - zc))
            hist.append({"tag": tag, "F": F, "reg": 0.5 * float((z - zc) @ (z - zc)), "J": J_, "time": dt, "kind": kind})
            if J_ < best["J"]:
                best.update(J=J_, F=F, x=to_real(x), tag=tag)
            return J_

        # substeps from one forward run of the start, then the start on them
        _, _, dt0_, out0_ = evaluate(to_real(np.clip(to_x(z_start), lo, hi)), "E000_dt", objonly=True)
        DTS[0] = out0_ / "dt_sequence.txt" if (out0_ / "dt_sequence.txt").exists() else None
        say(f"  substeps recorded from a forward run of the start ({dt0_:.0f} s): "
            + ("every run below imposes them" if DTS[0] else "no dt_sequence.txt, runs are adaptive"))
        z = proj(z_start.copy())
        zc = z.copy()
        F, r, x, dt = fwd(z, "E000")
        J = keep(F, z, x, "E000", dt, "start")
        J0 = J
        say(f"  start: data misfit {F:.6g} (1/2|r|^2 {0.5 * float(r @ r):.6g}, {r.size} data), normalised 2F/N {2 * F / r.size:.3f}\n" + LINE)
        say("  iteration | runs | data misfit | 2F/N  | prior term |    cost J | J / J0 |    mu    | elapsed | step")
        say(LINE)
        Jr, fresh, mu, nj = None, False, 1.0, 0
        tj_last = [0.0]
        for k in range(a.iters):
            if Jr is None or not fresh and k > 0 and Jr is None:
                pass
            if Jr is None:
                if nj and time.time() - t_start + tj_last[0] > 60 * a.budget_min:
                    say("  no time left for another full Jacobian within the budget")
                    raise Budget()
                t_j = time.time()
                zs = []
                for i in range(nzv):
                    zz = z.copy(); zz[i] += a.lm_h
                    zs.append(zz)
                res = many(zs, [f"J{nj}_{i:03d}" for i in range(nzv)])
                Jr = np.stack([(q[1] - r) / a.lm_h for q in res], 1)
                tj_last[0] = time.time() - t_j
                fresh, nj = True, nj + 1
                say(f"  Jacobian {nj}: {nzv} forward runs in {(time.time() - t_j) / 60:.1f} min, |dr/dz| columns "
                    f"{np.linalg.norm(Jr, axis=0).min():.3g} to {np.linalg.norm(Jr, axis=0).max():.3g}")
                if time.time() - t_start > 60 * a.budget_min:
                    raise Budget()
            H = Jr.T @ Jr + np.eye(nzv)
            gz_ = Jr.T @ r + (z - zc)
            mus = [mu / 4.0, mu, mu * 8.0]
            steps = [proj(z - np.linalg.solve(H + m_ * np.diag(np.diag(H)), gz_)) - z for m_ in mus]
            tags = [f"E{len(hist) + i:03d}" for i in range(len(mus))]
            res = many([z + d_ for d_ in steps], tags)
            Js = [keep(q[0], z + d_, q[2], t_, q[3], "trial") for q, d_, t_ in zip(res, steps, tags)]
            ib = int(np.argmin(Js))
            ok = Js[ib] < J
            el = (time.time() - t_start) / 60
            Fb = res[ib][0]
            say(f"  {k + 1:>4d}/{a.iters:<4d} | {len(hist):4d} | {Fb:11.6g} | {2 * Fb / r.size:5.2f} | {0.5 * float((z + steps[ib] - zc) @ (z + steps[ib] - zc)):10.4g} | "
                f"{Js[ib]:9.6g} | {Js[ib] / J0:6.3f} | {mus[ib]:8.3g} | {el:5.1f} m | {'accepted' if ok else 'rejected'} |{np.linalg.norm(steps[ib]):.3g}|")
            if ok:
                d_ = steps[ib]
                r_new = res[ib][1]
                Jr = Jr + np.outer(r_new - r - Jr @ d_, d_) / max(float(d_ @ d_), 1e-30)  # Broyden
                fresh = False
                dec = (J - Js[ib]) / J
                z, r, J, mu = z + d_, r_new, Js[ib], max(mus[ib] / 2.0, 1e-4)
                iters_done = k + 1
                if dec < 1e-3:
                    say("  relative decrease below 0.1 %: stopped")
                    break
            elif fresh:
                mu = mus[-1] * 8.0
            else:
                Jr = None  # Broyden model failed: a full Jacobian at the current point
            if time.time() - t_start > 60 * a.budget_min:
                raise Budget()
        msg = f"{iters_done} LM iterations accepted, {nj} full Jacobians"
      elif a.method == "dv08":
        import torch
        dev = torch.device("cuda")
        # graph Laplacian of the active cells (i, j, k neighbours), on the GPU
        lin = case.gi + NX * case.gj + NX * NY * case.gk
        pos = {int(v): n for n, v in enumerate(lin)}
        I_, J_ = [], []
        for di, dj, dk in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            ok = (case.gi + di < NX) & (case.gj + dj < NY) & (case.gk + dk < NZ)
            nb = lin + di + NX * dj + NX * NY * dk
            for n in np.flatnonzero(ok):
                m = pos.get(int(nb[n]))
                if m is not None:
                    I_.append(n); J_.append(m)
        I_, J_ = np.array(I_), np.array(J_)
        deg = np.bincount(np.r_[I_, J_], minlength=na).astype(float)
        Aadj = torch.sparse_coo_tensor(torch.tensor(np.vstack([np.r_[I_, J_], np.r_[J_, I_]])),
                                       torch.ones(2 * I_.size, dtype=torch.float64), (na, na), device=dev).coalesce()
        degt = torch.tensor(deg, device=dev)

        def sobolev(gv):
            """u = (alpha I - beta Laplacian)^-1 g by conjugate gradients; -Laplacian = D - A on the cell graph"""
            b = torch.tensor(gv, device=dev)
            op = lambda u: a.sob_alpha * u + a.sob_beta * (degt * u - torch.sparse.mm(Aadj, u[:, None])[:, 0])  # noqa: E731
            u = b / (a.sob_alpha + a.sob_beta * degt); r = b - op(u); q = r / (a.sob_alpha + a.sob_beta * degt)
            pk = q.clone(); rq = r @ q
            for _ in range(200):
                Ap = op(pk); al_ = rq / (pk @ Ap); u += al_ * pk; r -= al_ * Ap
                if torch.linalg.norm(r) < 1e-8 * torch.linalg.norm(b):
                    break
                q = r / (a.sob_alpha + a.sob_beta * degt); rq2 = r @ q; pk = q + (rq2 / rq) * pk; rq = rq2
            return u.cpu().numpy()

        wells = np.zeros(na, bool)
        for cl in case.cells.values():
            wells[cl] = True
        say(f"  cell graph: {na} cells, {I_.size} neighbour pairs; {int(wells.sum())} well cells held")
        CAP = (0.05, 0.02, 0.5)  # C per group: a unit step moves the largest cell by 5 % of maxK, 0.02 porosity, 0.5 in log m

        def direction(gz):
            gx = gz / sp
            d = np.zeros_like(gx)
            for grp, (o, n_) in enumerate(((0, na), (na, na), (2 * na, len(gx) - 2 * na))):
                gg = gx[o:o + n_].copy()
                if grp < 2:
                    gg[wells] = 0.0
                    gg = sobolev(gg)
                    gg[wells] = 0.0
                m_ = np.max(np.abs(gg)) if gg.size else 0.0
                if m_ > 0:
                    d[o:o + n_] = -CAP[grp] * gg / m_
            return d / sp  # in z

        C1, C2 = 1e-4, 0.9
        zb = proj(z_start)
        Jb, gb = fg(zb)
        tau = 1.0
        for k in range(a.iters - 1):
            it[0] = k + 1
            dz = direction(gb)
            p = proj(zb + tau * dz) - zb
            d0 = float(gb @ p)
            Jn, gn = fg(zb + p)
            d1 = float(gn @ p)
            if Jn > Jb + C1 * d0:                      # Armijo fails: one cubic step
                t = cubic(Jb, d0, Jn, d1)
                tau *= t
                p = proj(zb + t * p) - zb
                Jn, gn = fg(zb + p)
                d1 = float(gn @ p) / t if t > 0 else d1
                if Jn >= Jb:
                    tau *= 0.5
                    iters_done = k + 2
                    continue
            if abs(d1) > C2 * abs(d0):                 # strong Wolfe fails: too short x2, overshoot x0.5
                tau *= 2.0 if d1 < 0 else 0.5
            zb, Jb, gb = zb + p, Jn, gn
            iters_done = k + 2
        msg = f"{iters_done} of {a.iters} iterations done"
      elif a.method == "dorn":
        Jstar, lam = 0.5 * n_obs, a.relax
        C1, C2 = 1e-4, 0.9  # Armijo and strong-Wolfe constants (Nocedal & Wright)
        zb = proj(z_start)
        Jb, gb = fg(zb)
        for k in range(a.iters - 1):
            if hist[-1].get("F", np.inf) <= Jstar:
                say(f"  data misfit at the noise level (discrepancy principle): stopped")
                break
            it[0] = k + 1
            tau = lam * max(Jb - Jstar, 0.05 * Jb) / max(float(gb @ gb), 1e-30)
            # zn = proj(zb - tau * gb)
            # Jn, gn = fg(zn)
            # if Jn < Jb:
            #     zb, Jb, gb = zn, Jn, gn
            # else:
            #     lam *= 0.5
            # (2026-12-16) Armijo + strong Wolfe on the Dorn step; the slope at the trial comes with
            # its adjoint gradient, so the curvature test is free.  Armijo fails: one cubic step
            # (Hermite, J and slope at both ends), then lambda shrinks.  Curvature: slope still steep
            # downhill -> step too short, lambda x2; slope turned steep uphill -> overshoot, lambda x0.5.
            p = proj(zb - tau * gb) - zb
            d0 = float(gb @ p)
            Jn, gn = fg(zb + p)
            d1 = float(gn @ p)
            if Jn > Jb + C1 * d0:                      # Armijo (sufficient decrease) fails
                t = cubic(Jb, d0, Jn, d1)
                lam *= t
                p = proj(zb + t * p) - zb
                retry[0] = True
                # Jn, gn = fg(zb + p)
                # (2026-12-16) the retry is a forward-only run (~45 s, no adjoint): its cost decides;
                # only a retry that lowers the cost gets its gradient run
                Jn, _ = fg(zb + p, objonly=True)
                retry[0] = False
                if Jn >= Jb:
                    lam *= 0.5
                    iters_done = k + 2
                    continue
                Jn, gn = fg(zb + p)
                d1 = float(gn @ p) / t if t > 0 else d1
            if abs(d1) > C2 * abs(d0):                 # strong Wolfe curvature fails
                lam *= 2.0 if d1 < 0 else 0.5
            zb, Jb, gb = zb + p, Jn, gn
            iters_done = k + 2
        msg = f"{iters_done} of {a.iters} iterations done"
      else:
        z = proj(z_start)
        J, g = fg(z)
        S, Y = [], []
        shrink = 1.0
        # (2026-12-16) trust radius on the step, in prior standard deviations (|p| in whitened z): the
        # 20-step test overshot by 50 % with 3-sigma first steps; doubled after a kept step, cut after a miss
        delta = 0.5
        for k in range(a.iters - 1):  # row 1/10 is the start model, rows 2..10 the updates
            d = -two_loop(g, S, Y)
            if g @ d >= 0:
                d, S, Y = -g, [], []
            t0 = shrink * (1.0 if S else min(1.0, 0.2 * J / max(-(g @ d), 1e-30)))
            p = proj(z + t0 * d) - z
            pn = float(np.linalg.norm(p))
            if pn > delta:
                p = proj(z + (delta / pn) * t0 * d) - z
            it[0] = k + 1
            J1, g1 = fg(z + p)
            if J1 > J + 1e-4 * (g @ p):
                t = cubic(J, g @ p, J1, g1 @ p)
                p = proj(z + t * p) - z
                retry[0] = True
                # J1, g1 = fg(z + p)
                # (2026-12-16) forward-only retry; its gradient run only when it lowers the cost
                J1, _ = fg(z + p, objonly=True)
                retry[0] = False
                if J1 >= J:
                    # say(f"  {k + 2:>4d}/{a.iters:<4d} | no lower cost along the direction: stopped")
                    # break
                    S, Y, shrink = [], [], shrink * 0.25  # steepest descent, a quarter of the step
                    delta = 0.25 * float(np.linalg.norm(p)) / max(t, 1e-3)
                    iters_done = k + 2
                    continue
                J1, g1 = fg(z + p)
            sy = p @ (g1 - g)
            if sy > 1e-12:
                S.append(p.copy()); Y.append(g1 - g)
                S, Y = S[-10:], Y[-10:]
            z, J, g = z + p, J1, g1
            shrink = min(1.0, shrink * 2.0)
            delta = min(2.0 * delta, 4.0) if float(np.linalg.norm(p)) >= 0.9 * delta else delta
            iters_done = k + 2
        msg = f"{iters_done} of {a.iters} iterations done"
    except Budget:
        msg = f"time budget of {a.budget_min:.0f} minutes reached"
    say(LINE + f"\n  {msg}; {len(hist)} NVRS-CUDA forward + adjoint runs in {(time.time() - t_start) / 60:.1f} minutes")
    F_start = hist[0]["F"] if hist and "F" in hist[0] else float("nan")
    say(f"  data misfit: start {F_start:.6g} -> best {best['F']:.6g} ({best['tag']}), "
        f"{(1 - best['F'] / F_start):.1%} lower")
    k, p, f = split(best["x"])
    full_k, full_p = np.zeros(NX * NY * NZ), np.zeros(NX * NY * NZ)
    full_k[case.act], full_p[case.act] = k, p
    # np.savez_compressed(work / "adjoint_hm_best.npz", PERM=full_k, PORO=full_p, FAULT=f, x=best["x"], x0=x0, xs=xs)
    np.savez_compressed(work / "adjoint_hm_best.npz", PERM=full_k, PORO=full_p, FAULT=f, x=best["x"], x0=to_real(x0), xs=to_real(xs))
    json.dump(hist, open(work / "history.json", "w"), indent=1)
    say(f"  matched model: {(work / 'adjoint_hm_best.npz').relative_to(R)}\n" + LINE)
    # the comparison page: adjoint vs aREKI best (champion) and mean, all NVRS-CUDA over 247 steps
    say("  Comparison with aREKI: NVRS-CUDA runs of the adjoint and start models over all report steps ...")
    r = subprocess.run([sys.executable, str(Path(__file__).with_name("adjoint_hm_compare.py")), "--out", str(work),
                        "--assim", str(a.assim), "--gpu", a.gpu], capture_output=True, text=True, encoding="utf-8", errors="replace")
    for ln in (r.stdout + r.stderr).splitlines()[-8:]:
        say("  " + ln)
    return 0


if __name__ == "__main__":
    sys.exit(main())
