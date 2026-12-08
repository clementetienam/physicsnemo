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

"""SMALL3P: a small synthetic channelised field for testing the whole workflow.

    python -m resopt.cases.synthetic [--seed 7]

Writes

    decks/SMALL3P.DATA                  the NVRS run deck (relative permeability, solver, outputs)
    decks/SMALL3P/SMALL3P_FIELD.DATA    the ECLIPSE field deck: 50 x 50 x 10 Cartesian grid,
                                        three-phase PVT tables (PVTO/PVDG/PVTW/DENSITY/ROCK),
                                        EQUIL, and the history SCHEDULE
    decks/SMALL3P/ROCK.INC              the truth's PERMX/PERMY/PERMZ/PORO
    decks/SMALL3P/truth_*.npy           its facies and permeability

The field: 100 x 100 x 20 ft cells; sinuous fluvial sand channels and levees in shale,
one draw of the object-based (non-Gaussian) prior ``resopt.hm.priors.channel_ensemble``.
Wells: an inverted five-spot -- I1 in the centre injecting water at a fixed rate, P1-P4
at the corners on BHP below the bubble point, so gas comes out of solution (GOR) and water
breaks through (water cut).  History: 3,240 days in 27 report steps of 120 days.

The engineering numbers below are in FIELD units; the field deck is written in METRIC,
which is the units NVRS's field-deck path (and Norne) exercises.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

NX, NY, NZ = 50, 50, 10
DX, DY, DZ = 100.0, 100.0, 20.0      # ft
TOP = 8000.0                         # ft
HISTORY_DAYS = 3240.0
REPORT_DAYS = 120.0                  # 27 report steps over the history

# inverted five-spot: injector in the centre, producers at the corners (1-based I, J)
WELLS = [("I1", 25, 25, "INJ"), ("P1", 6, 6, "PROD"), ("P2", 45, 6, "PROD"),
         ("P3", 6, 45, "PROD"), ("P4", 45, 45, "PROD")]
PROD_BHP = 1800.0      # psi, below the 3,000 psi bubble point near the wells: free gas, GOR
INJ_RATE = 3000.0      # stb/day of water (rate control; the BHP varies below the cap)
INJ_BHP_MAX = 7000.0   # psi
P_INIT = 3200.0        # psi at the datum
DATUM = 8100.0         # ft

# unit conversions FIELD -> METRIC
FT, PSI, STB, MSCF_STB = 0.3048, 1 / 14.5038, 0.158987, 178.108
RB_MSCF = 0.158987 / 28.3168  # rb/Mscf -> rm3/sm3
LB_FT3 = 16.0185

# SPE1-style black oil (FIELD): Rs Mscf/stb, P psia, Bo rb/stb, mu cP
PVTO = [(0.001, 14.7, 1.062, 1.040), (0.0905, 264.7, 1.150, 0.975), (0.180, 514.7, 1.207, 0.910),
        (0.371, 1014.7, 1.295, 0.830), (0.636, 2014.7, 1.435, 0.695), (0.775, 2514.7, 1.500, 0.641),
        (0.930, 3014.7, 1.565, 0.594)]
PVTO_UNDERSAT = (1.270, [(4014.7, 1.695, 0.510), (5014.7, 1.671, 0.549), (9014.7, 1.579, 0.740)])
PVDG = [(14.7, 166.666, .0080), (264.7, 12.093, .0096), (514.7, 6.274, .0112), (1014.7, 3.197, .0140),
        (2014.7, 1.614, .0189), (2514.7, 1.294, .0208), (3014.7, 1.080, .0228), (4014.7, .811, .0268),
        (5014.7, .649, .0309), (9014.7, .386, .0470)]


def _arr(kw, v, per=8):
    body = "\n".join(" ".join(f"{x:.5g}" for x in v[i:i + per]) for i in range(0, len(v), per))
    return f"{kw}\n{body}\n/\n"


def rock_include(perm, poro, kv_kh=0.1) -> str:
    """PERMX/Y/Z (mD) and PORO, natural order."""
    return _arr("PERMX", perm) + _arr("PERMY", perm) + _arr("PERMZ", kv_kh * np.asarray(perm)) + _arr("PORO", poro)


def well_records(wells, prod_bhp=PROD_BHP, inj_rate=INJ_RATE, rates=None, bhps=None, lrat=None,
                 inj_bhp_max=INJ_BHP_MAX) -> str:
    """WELSPECS/COMPDAT/WCONPROD/WCONINJE for ``wells`` [(name, i, j, kind[, k1, k2])] (FIELD
    numbers in, METRIC records out).  ``rates``: injector water rates by name (stb/day);
    ``bhps``: producer BHPs by name (psi); ``lrat``: producer liquid-rate targets by name
    (stb/day; the producer then runs on LRAT with its BHP as the floor); ``inj_bhp_max``: the
    injectors' BHP ceiling (psi), the cap that stops a plan pressuring the field up."""
    rates, bhps, lrat = rates or {}, bhps or {}, lrat or {}
    s = ["WELSPECS"]
    for w in wells:
        s.append(f"  '{w[0]}' 'G1' {w[1]} {w[2]} 1* '{'WATER' if w[3] == 'INJ' else 'OIL'}' /")
    s += ["/", "COMPDAT"]
    for w in wells:
        k1, k2 = (w[4], w[5]) if len(w) > 5 else (1, NZ)
        s.append(f"  '{w[0]}' {w[1]} {w[2]} {k1} {k2} 'OPEN' 1* 1* {0.5 * FT:.4f} /")
    s += ["/", "WCONPROD"]
    for w in wells:
        if w[3] != "PROD":
            continue
        bhp = bhps.get(w[0], prod_bhp) * PSI
        if w[0] in lrat:  # name status mode ORAT WRAT GRAT LRAT RESV BHP
            s.append(f"  '{w[0]}' 'OPEN' 'LRAT' 3* {lrat[w[0]] * STB:.3f} 1* {bhp:.3f} /")
        else:
            s.append(f"  '{w[0]}' 'OPEN' 'BHP' 5* {bhp:.3f} /")
    s += ["/", "WCONINJE"]
    s += [f"  '{w[0]}' 'WATER' 'OPEN' 'RATE' {rates.get(w[0], inj_rate) * STB:.3f} 1* {inj_bhp_max * PSI:.3f} /"
          for w in wells if w[3] == "INJ"]
    return "\n".join(s + ["/"]) + "\n"


def tstep(days, step=REPORT_DAYS) -> str:
    n = int(round(days / step))
    return f"TSTEP\n  {n}*{days / n:g} /\n"


def history_schedule() -> str:
    return well_records(WELLS) + tstep(HISTORY_DAYS)


def _props() -> str:
    L = ["PROPS", "PVTO"]
    L += [f" {rs * MSCF_STB:.3f} {p * PSI:.3f} {b} {m} /" for rs, p, b, m in PVTO]
    rs, rows = PVTO_UNDERSAT
    L.append(f" {rs * MSCF_STB:.3f} " + "\n        ".join(f"{p * PSI:.3f} {b} {m}" for p, b, m in rows) + " /")
    L += ["/", "PVDG"] + [f" {p * PSI:.3f} {bg * RB_MSCF:.6f} {mu}" for p, bg, mu in PVDG]
    L[-1] += " /"
    L += ["PVTW", f" {4014.7 * PSI:.3f} 1.029 {3.13e-6 * 14.5038:.4e} 0.31 0 /",
          "DENSITY", f" {53.66 * LB_FT3:.2f} {64.49 * LB_FT3:.2f} {0.0533 * LB_FT3:.4f} /",
          "ROCK", f" {3000 * PSI:.3f} {4e-6 * 14.5038:.4e} /"]
    return "\n".join(L) + "\n"


def field_deck(rock_inc="ROCK.INC", schedule: str | None = None) -> str:
    n = NX * NY * NZ
    return f"""-- SMALL3P synthetic channel field (resopt.cases.synthetic), METRIC.  Author: Clement Etienam
RUNSPEC
TITLE
 SMALL3P
DIMENS
 {NX} {NY} {NZ} /
OIL
WATER
GAS
DISGAS
METRIC
START
 1 'JAN' 2030 /
WELLDIMS
 20 {NZ} 2 20 /
GRID
DXV
 {NX}*{DX * FT:g} /
DYV
 {NY}*{DY * FT:g} /
DZV
 {NZ}*{DZ * FT:g} /
TOPS
 {NX * NY}*{TOP * FT:g} /
INCLUDE
 '{rock_inc}' /
ACTNUM
 {n}*1 /
{_props()}SOLUTION
EQUIL
 {DATUM * FT:.1f} {P_INIT * PSI:.2f} {9500 * FT:.1f} 0 {7000 * FT:.1f} 0 1 0 0 /
RSVD
 {7000 * FT:.1f} {0.93 * MSCF_STB:.2f}
 {9500 * FT:.1f} {0.93 * MSCF_STB:.2f} /
SUMMARY
FOPR
FWPR
FGPR
FWIR
FWCT
WOPR
 /
WWPR
 /
WGPR
 /
WWCT
 /
WBHP
 /
WWIR
 /
SCHEDULE
{schedule if schedule is not None else history_schedule()}END
"""


RUN_DECK = """-- SPDX-FileCopyrightText: Copyright (c) 2024 - 2026 NVIDIA CORPORATION & AFFILIATES.
-- SPDX-FileCopyrightText: All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
--
-- Author: Clement Etienam
--
-- ===========================================================================
-- SMALL3P -- a small synthetic channelised field for testing the whole workflow.
-- Written by `python -m resopt.cases.synthetic`; edit that, not this.
--
--   50 x 50 x 10 cells (100 x 100 x 20 ft), three-phase black oil with
--   SPE1-style PVT tables.  Rock: sinuous fluvial sand channels and levees in
--   shale -- one draw of resopt's object-based, non-Gaussian prior.
--   Wells: an inverted five-spot -- I1 in the centre injecting 3,000 stb/day
--   of water, P1-P4 at the corners on 1,800 psi BHP, below the 3,000 psi
--   bubble point near the wells, so gas comes out of solution (GOR) and water
--   breaks through (water cut).  History: 3,240 days, 27 report steps.
--   The grid, rock, PVT, equilibration and schedule come from the ECLIPSE
--   deck (FIELDDECK, METRIC); relative permeability, solver and outputs from
--   this file.  Solver settings follow NORNE.DATA.
-- ===========================================================================

TITLE      SMALL3P SYNTHETIC CHANNEL FIELD
FIELDDECK  SMALL3P/SMALL3P_FIELD.DATA
USESCHEDULE 1
REPORTDATES 1
PVTTABLES  1
-- Equilibration gradients in bar/m (this run deck is METRIC): reservoir oil
-- (859.55 + 165.6 x 0.8538)/1.565 = 640 kg/m3, water 1033/1.029 = 1004 kg/m3,
-- gas 0.8538/0.0058 = 147 kg/m3 at the datum, times g = 9.80665e-5 bar/(kg/m3 m).
GRADOIL    0.0627
GRADWATER  0.0985
GRADGAS    0.0144
-- Phase densities as specific gravities (DENSITY / 1000): the flow potentials
-- use these, and NVRS's defaults (oil 0.8, gas 0.01) make the live oil heavier
-- than water.
RHOW       1.03303
RHOO       0.85955
RHOG       0.00085380
SWCONNATE  0.15
NCOMP      3
MODEL      BLACKOIL
OUTDIR     OUTPUT
CASENAME   SMALL3P

SWI      0.15
SWR      0.15
GRAVITY  1

SWOF
 0.00  1.0000 0.0000
 0.15  1.0000 0.0000
 0.20  0.7000 0.0050
 0.30  0.4000 0.0300
 0.40  0.2000 0.0800
 0.50  0.0800 0.1500
 0.60  0.0200 0.2400
 0.70  0.0020 0.3500
 0.80  0.0000 0.4500
 1.00  0.0000 0.5000
/

SGOF
 0.00  1.0000 0.0000
 0.05  0.8000 0.0000
 0.10  0.5500 0.0300
 0.20  0.2800 0.1100
 0.30  0.1200 0.2300
 0.40  0.0400 0.3800
 0.50  0.0050 0.5600
 0.60  0.0000 0.7500
 0.85  0.0000 1.0000
/

JACOBIAN  ANALYTIC
AIM       0
CONNLIST  1
WELLXFLOW 2
WELLSCHUR 9
PVSWITCH  1
KRYLOV    FGMRES
LINTOL    1e-4
LINMAXIT  200
RESTART   80
MIXED     1              -- FP32 AmgX multigrid inside CPR (mixed precision)
EMULATE   1              -- df64 operator
LINSOLVER AMGX
AMGFAST   1
AMGREUSE  10
AMGREUSEGROWTH 2.0
NEWTONMAX 30
NEWTONTOL 1e-3
LINESEARCH 6
NEWTONSTALLMAX 4
DTKEEP    1
DTCONTROL 1
DTFAILCAP 0.75
DTCAPGROW 1.1
OPMCONV   1
MBTOL     1e-4           -- signed material balance (channel contrasts of 1e4 need more than Norne's 3.5e-5)
CNVRELAXED 10.0
APPLEYARD 1
DPMAX     1000
DSMAX     0.15
DTGROW    2
DTREPORT  120
DTMAX     30           -- substeps converge in ~3-5 Newton: 30 days is 17 % faster than 10 on a hard member
TEND      3240

-- outputs: ECLIPSE binary (EGRID/INIT/UNRST/SMSPEC/UNSMRY: ResInsight), RSM,
-- VTK (ParaView), CSV, and the self-contained HTML report (AUTOPLOT)
ECLOUT       1
MAKECSV      1
MAKEVTK      1
MAKESUMMARY  1
"""


def main(argv=None):
    from resopt.hm.priors import channel_ensemble
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[2]
    ap.add_argument("--decks", default=str(root / "decks"))
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    decks = Path(a.decks)
    out = decks / "SMALL3P"
    out.mkdir(parents=True, exist_ok=True)
    perm, poro, fac = channel_ensemble((NX, NY, NZ), np.ones(NX * NY * NZ, bool), 1, seed=10_000 + a.seed)
    (out / "ROCK.INC").write_text(rock_include(perm[0], poro[0]))
    np.save(out / "truth_facies.npy", fac[0])
    np.save(out / "truth_perm.npy", perm[0].astype(np.float32))
    (out / "SMALL3P_FIELD.DATA").write_text(field_deck())
    (decks / "SMALL3P.DATA").write_text(RUN_DECK)
    print(f"wrote {decks / 'SMALL3P.DATA'} and {out}: channel sand {np.mean(fac[0] == 2):.2f}, "
          f"levee {np.mean(fac[0] == 1):.2f}, mean perm {perm[0].mean():.0f} mD, mean poro {poro[0].mean():.3f}")


if __name__ == "__main__":
    main()
