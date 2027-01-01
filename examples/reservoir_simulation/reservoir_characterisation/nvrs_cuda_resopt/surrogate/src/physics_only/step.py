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
"""The correction of one report step as compiled launches (step.cu): the equations and the order of work of correction.loop3, which
stays for steps that are repeated shorter."""
import ctypes as ct
import json
import os

import torch

import balance as B
from black_oil import CROCK, PHI, PLO, PROCK, RHO, M
from pressure_solver import grouping
from rock_curves import NAMES

P, I, D = ct.c_void_p, ct.c_int, ct.c_double
LIB = ct.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libstep.so"))
i4, f4, f8 = torch.int32, torch.float32, torch.float64
# work per report step; the scores against NVRS-CUDA do not change with tighter values
OUTER, PR, PR2, NWT = 3, 2, 1, (2, 2, 2)     # rounds; pressure solves in the first round and in the others; water and gas updates in each
LIN, TOL, MX = 6, 0.1, 60                    # sweeps of an update; share of the pressure error left by a solve, and its most iterations
LIMS, DPX, EPS = 0.2, 60.0, 1e-3             # largest change of a saturation and of a pressure (bar); step of the numerical slopes
MOVE, STILL = 3e-3, 5e-3                     # a round ends once less than this share of the cells (STILL) moves more than MOVE
EVERY, KEEP, GROUP = 48, 12, 3               # report steps between new groups of cells and between new coarse matrices; groups' size
# other values for one service, e.g. more rounds where new wells disturb the field (physics_only.placement_step)
_own = json.loads(os.environ.get("EQ_STEP") or "{}")
OUTER, LIN, TOL, MX, STILL = (_own.get(k, v) for k, v in dict(rounds=OUTER, sweeps=LIN, pressure_tolerance=TOL, pressure_iterations=MX, still=STILL).items())
NWT = (int(_own["updates"]),) * 3 if "updates" in _own else NWT


class Col(ct.Structure):
    _fields_ = [("v", ct.c_float), ("o", I), ("p", P)]


class CModel(ct.Structure):
    _fields_ = [(k, I) for k in ("n", "m", "nr", "three", "hyst", "match_g", "match_o", "pad")] \
        + [(k, P) for k in ("z", "pv", "T", "th", "a", "b", "rid", "crow", "ccol", "ce")] + [(k, I) for k in ("no", "ng", "nw", "ns", "ngs", "pad2")] \
        + [(k, P) for k in ("rs", "pb", "bo", "mo", "cb", "cm", "pg", "rv", "bg", "mg", "pcx", "pcy", "sw", "krw", "krow", "sg", "krg", "krog")] \
        + [("pw", D * 4), ("rho", D * 3)] + [(k, D) for k in ("prock", "crock", "plo", "phi", "vap")] + [("t", ct.c_float * 8), ("d", Col * 11), ("i", Col * 11)] \
        + [(k, P) for k in ("swl", "span", "pcs", "swf")]


class CWells(ct.Structure):
    _fields_ = [("np", I), ("nw", I)] + [(k, P) for k in ("c", "wl", "wp", "wr", "wi", "Q")]


class COpt(ct.Structure):
    _fields_ = [("outer", I), ("pr", I), ("pr2", I), ("nwt", I * 3), ("lin", I), ("mx", I)] + [(k, D) for k in ("tol", "lims", "dpx", "eps", "cx", "move", "still")]


LIB.step_new.argtypes, LIB.step_new.restype = [P, P, I, I, I], P
LIB.step_free.argtypes = [P]
LIB.step_begin.argtypes = [P, P, D, P, P, P]
LIB.step_system.argtypes = [P]
LIB.step_coarse.argtypes = [P, P, P, P]
LIB.step_pressure.argtypes = [P, I, I, P, P]
LIB.step_carry.argtypes = [P, I]
LIB.step_end.argtypes = [P, P, P]
LIB.step_its.argtypes = [P]


class Stepper:
    """holds the work arrays of one batch of rocks on the GPU"""

    def __init__(self, R):
        F, a = B.F, R.Fa
        self.R, self.keep = R, []
        n, m = len(R.z), len(R.a)
        on = lambda t, k: self._hold(t.to(k).contiguous())  # noqa: E731
        side = torch.cat([torch.arange(m, device=R.a.device) * 2, torch.arange(m, device=R.a.device) * 2 + 1])[R.cperm]
        t = a.t
        pick = lambda v: Col(float(v), 0, None) if v.dim() == 0 else Col(0.0, 0, on(v, f4))  # noqa: E731
        s = CModel(n, m, R.n, int(a.three), int(a.hyst), int(a.match_g), int(a.match_o), 0, *(on(v, f8) for v in (R.z, R.pv, R.T, R.th)),
                   *(on(v, i4) for v in (R.a, R.b, R.rid, R.crow, R.ccol, side)), len(F.rs), len(F.pg), len(F.pcx), len(a.T["sw"]), len(a.T["sg"]), 0,
                   *(on(getattr(F, k), f4) for k in ("rs", "pb", "bo", "mo", "cb", "cm", "pg", "rv", "bg", "mg", "pcx", "pcy")),
                   *(on(a.T[k], f4) for k in ("sw", "krw", "krow", "sg", "krg", "krog")), (D * 4)(*F.pw[:4]), (D * 3)(*RHO), PROCK, CROCK, PLO, PHI, F.VAP,
                   (ct.c_float * 8)(*(float(t[k]) for k in ("sw_lo", "sw_up", "sw_cr", "so_wcr", "sg_lo", "sg_up", "sg_cr", "so_gcr"))),
                   (Col * 11)(*(pick(a.d[k.lower()]) for k in NAMES)), (Col * 11)(*(pick(a.i[k.lower()]) for k in NAMES)), *(on(v, f8) for v in (a.swl, a.span, a.pcs)), on(a.swl, f4))
        o = COpt(OUTER, PR, PR2, (I * 3)(*NWT), LIN, MX, TOL, LIMS, DPX, EPS, 200.0, MOVE, STILL)
        self.w = [self._wells(w) for w in R.w]
        self.maxp, self.maxw = max(len(w[0]) for w in R.w), max(len(w[3]) for w in R.w)
        torch.cuda.empty_cache()
        self.c = LIB.step_new(ct.byref(s), ct.byref(o), self.maxp, self.maxw, max(n, R.n * max(r.N for r in R.rs)))
        if not self.c:
            raise MemoryError("not enough GPU memory for this batch of rocks")
        self.g, self.d, self.per = (torch.zeros(k, dtype=f4, device=R.z.device) for k in (m, n, max(self.maxp, 1)))
        self.rate = torch.zeros(4, max(self.maxw, 1), dtype=f8, device=R.z.device)
        self.H, self.age, self.count = None, 0, 0

    def _hold(self, t):
        self.keep.append(t)
        return t.data_ptr()

    def _wells(self, w):
        c, wl, wi, Q, wr = w
        wp = torch.cat([wl.new_zeros(1), torch.bincount(wl, minlength=len(Q)).cumsum(0)])
        on = lambda t, k: self._hold(t.to(k).contiguous()) if t.numel() else None  # noqa: E731
        return CWells(len(c), len(Q), on(c, i4), on(wl, i4), on(wp, i4), on(wr, i4), on(wi, f8), on(Q[:, :11], f8))

    def _coarse(self, n):
        """groups of cells and the inverse of their matrix: only a preconditioner, so kept for a few steps"""
        R = self.R
        c, wl, _wi, Q, _wr = R.w[n]
        nw = len(Q)
        if self.H is not None and self.count % EVERY and self.age < KEEP:
            self.age += 1
            self.count += 1
            return
        LIB.step_coarse(self.c, self.g.data_ptr(), self.d.data_ptr(), self.per.data_ptr())
        g, dg, per = self.g.double(), self.d.double(), self.per[:len(c)].double()
        if self.count % EVERY == 0 or self.H is None:
            self.H = grouping(R, g, GROUP)
            self.H["ag4"] = self.H["ag"].to(i4).contiguous()
        H = self.H
        mx, nb = H["mx"], H["n"]
        go = g[H["o"]]
        C = torch.zeros(nb * mx * mx, dtype=f8, device=g.device).index_add_(0, H["ij"], torch.cat([-go, -go, go, go])).index_add_(0, H["dd"], dg)
        if nw:
            C.index_add_(0, H["dd"][c], per)
        C = C.reshape(nb, mx, mx)
        if nw:
            V = torch.zeros(nb * mx * nw, dtype=f8, device=g.device).index_add_(0, H["ag"][c] * nw + wl, per).reshape(nb, mx, nw)
            sp = torch.zeros(nw, dtype=f8, device=g.device).index_add_(0, wl, per).clamp_(min=1e-30)
            C = C - (V / sp) @ V.transpose(1, 2)
        q = C.diagonal(dim1=1, dim2=2)
        q.copy_(torch.where(q <= 0, torch.ones_like(q), q * (1 + 1e-9) + 1e-12))
        self.Ci = torch.cholesky_inverse(torch.linalg.cholesky_ex(C)[0]).float().contiguous()
        self.age = 1
        self.count += 1

    def __call__(self, x, n, y=None):
        """state after report step n from state x (and a first guess y), and the wells' pressure, water, oil and gas"""
        y = y or x
        ptr = lambda v: (P * len(v))(*(t.data_ptr() for t in v))  # noqa: E731
        hold = [t.contiguous() for t in (*x[:4], *x[4], *y[:4])]
        L = self.w[n]
        LIB.step_begin(self.c, ct.byref(L), float(B.days[B.LF[n + 1]] - B.days[B.LF[n]]), ptr(hold[:4]), ptr(hold[4:7]), ptr(hold[7:]))
        for o in range(OUTER):
            for k in range(PR2 if o else PR):
                LIB.step_system(self.c)
                if k + o == 0:
                    self._coarse(n)
                LIB.step_pressure(self.c, self.H["n"], self.H["mx"], self.H["ag4"].data_ptr(), self.Ci.data_ptr())
            LIB.step_carry(self.c, NWT[min(o, len(NWT) - 1)])
        out = [torch.empty_like(t) for t in hold[:4]]
        e = LIB.step_end(self.c, ptr(out), self.rate.data_ptr())
        if e:
            raise RuntimeError(f"GPU error {e} in step.cu")
        return out, self.rate.reshape(-1)[:4 * L.nw].reshape(4, L.nw).clone() if L.nw else None

    def __del__(self):
        if getattr(self, "c", None):
            LIB.step_free(self.c)
            self.c = None
