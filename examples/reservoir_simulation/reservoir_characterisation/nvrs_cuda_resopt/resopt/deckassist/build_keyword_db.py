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

"""Build the NVRS-CUDA deck keyword database from the simulator source.

Sources of truth, so the database can never drift from the parser:
  * src/deck.cpp      ``k == "KEY"`` branches -> the Deck field each keyword sets,
                      the admissible values (``v == "..."``) and error messages
  * include/deck.hpp  the comment block above each field and its default value

Usage:
    python -m resopt.deckassist.build_keyword_db <path/to/cuda> [-o keywords.json]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ECLIPSE_SECTIONS = {
    "RUNSPEC": "Section: dimensions, phases, units and start date. Must come first.",
    "GRID": "Section: grid geometry (COORD/ZCORN or DX/DY/DZ/TOPS), PERMX/Y/Z, PORO, NTG, ACTNUM, faults.",
    "EDIT": "Section: edits to the computed pore volumes and transmissibilities.",
    "PROPS": "Section: PVT (PVTO/PVDG/PVTW/DENSITY), rock (ROCK) and saturation functions (SWOF/SGOF).",
    "REGIONS": "Section: region numbers (SATNUM, PVTNUM, EQLNUM, FIPNUM).",
    "SOLUTION": "Section: initial state, by EQUIL (equilibration) or explicit PRESSURE/SWAT/SGAS.",
    "SUMMARY": "Section: which summary vectors (FOPR, WOPR, WBHP, ...) to write.",
    "SCHEDULE": "Section: wells, controls and report times (WELSPECS, COMPDAT, WCONPROD, WCONINJE, DATES, TSTEP).",
}

# ECLIPSE/OPM keywords NVRS reads from an OPM-format deck such as Norne.  Short,
# factual summaries; the full record layout is in the OPM Flow manual.
ECLIPSE_KEYWORDS = {
    "DIMENS": ("NX NY NZ /", "Grid dimensions for a Cartesian or corner-point grid."),
    "OIL": ("", "Oil phase present."), "WATER": ("", "Water phase present."),
    "GAS": ("", "Gas phase present."), "DISGAS": ("", "Dissolved gas in oil (R_s) is active."),
    "VAPOIL": ("", "Vaporised oil in gas (R_v) is active."),
    "METRIC": ("", "Metric units: bar, m, sm3/day, cP, mD."),
    "FIELD": ("", "Field units: psia, ft, stb/day and Mscf/day, cP, mD."),
    "START": ("DAY 'MON' YEAR /", "Simulation start date."),
    "TABDIMS": ("NTSFUN NTPVT NSSFUN NPPVT ... /", "Table dimensions for saturation and PVT tables."),
    "WELLDIMS": ("NWMAX NCWMAX NGMAX NWGMAX /", "Maximum wells, connections per well, groups."),
    "EQLDIMS": ("NTEQUL ... /", "Number of equilibration regions."),
    "COORD": ("x1 y1 z1 x2 y2 z2 ... /", "Corner-point pillar coordinates, (NX+1)(NY+1) pillars."),
    "ZCORN": ("z ... /", "Corner-point corner depths, 8*NX*NY*NZ values."),
    "ACTNUM": ("0|1 ... /", "Active-cell flag per cell."),
    "PERMX": ("k ... /", "Permeability in x, mD, one value per cell."),
    "PERMY": ("k ... /", "Permeability in y, mD."), "PERMZ": ("k ... /", "Permeability in z, mD."),
    "PORO": ("phi ... /", "Porosity per cell, fraction."), "NTG": ("ntg ... /", "Net-to-gross per cell."),
    "MULTX": ("m ... /", "Transmissibility multiplier on the +x face."),
    "MULTY": ("m ... /", "Transmissibility multiplier on the +y face."),
    "MULTZ": ("m ... /", "Transmissibility multiplier on the +z face."),
    "FAULTS": ("'NAME' I1 I2 J1 J2 K1 K2 'FACE' /", "Fault traces by cell range and face."),
    "MULTFLT": ("'NAME' mult /", "Transmissibility multiplier applied across a named fault."),
    "EQUALS": ("'ARRAY' value I1 I2 J1 J2 K1 K2 /", "Set an array to a value over a box."),
    "MULTIPLY": ("'ARRAY' factor I1 I2 J1 J2 K1 K2 /", "Scale an array over a box."),
    "COPY": ("'FROM' 'TO' box /", "Copy one array to another over a box."),
    "INCLUDE": ("'path' /", "Read keywords from another file at this point."),
    "PVTO": ("Rs p Bo mu_o / ...", "Live-oil PVT: B_o and mu_o by R_s and pressure (saturated and undersaturated rows)."),
    "PVDG": ("p Bg mu_g /", "Dry-gas PVT table."),
    "PVTW": ("p_ref Bw cw mu_w c_mu /", "Water PVT, B_w = B_w,ref / (1 + x + x^2/2) with x = c_w (p - p_ref)."),
    "DENSITY": ("rho_o rho_w rho_g /", "Surface densities."),
    "ROCK": ("p_ref c_r /", "Rock compressibility at a reference pressure."),
    "SWOF": ("Sw krw krow Pcow /", "Water-oil saturation table."),
    "SGOF": ("Sg krg krog Pcog /", "Gas-oil saturation table."),
    "SATNUM": ("n ... /", "Saturation-table region per cell."), "PVTNUM": ("n ... /", "PVT region per cell."),
    "EQLNUM": ("n ... /", "Equilibration region per cell."), "FIPNUM": ("n ... /", "Fluid-in-place region per cell."),
    "EQUIL": ("D_ref p_ref D_owc Pc_owc D_goc Pc_goc ... /", "Hydrostatic equilibration: datum, contacts, capillary pressure at the contacts."),
    "RSVD": ("depth Rs /", "R_s versus depth for equilibration."),
    "WELSPECS": ("'W' 'G' I J D_ref 'PHASE' /", "Define a well: group, head location, reference depth, preferred phase."),
    "COMPDAT": ("'W' I J K1 K2 'OPEN' satnum CF diam Kh skin /", "Well connections (completions)."),
    "WCONPROD": ("'W' 'OPEN' 'CTRL' ORAT WRAT GRAT LRAT RESV BHP /", "Producer controls."),
    "WCONINJE": ("'W' 'TYPE' 'OPEN' 'CTRL' RATE RESV BHP /", "Injector controls."),
    "WCONHIST": ("'W' 'OPEN' 'CTRL' ORAT WRAT GRAT ... /", "Observed producer rates (history mode)."),
    "WCONINJH": ("'W' 'TYPE' 'OPEN' RATE BHP ... /", "Observed injector rates (history mode)."),
    "GCONINJE": ("'G' 'PHASE' 'CTRL' RATE ... /", "Group injection controls."),
    "WECON": ("'W' minORAT minGRAT maxWCT ... /", "Well economic limits."),
    "DATES": ("DAY 'MON' YEAR /", "Advance to these report dates."),
    "TSTEP": ("dt ... /", "Advance by these report-step lengths (days)."),
    "TUNING": ("dt_init dt_max ... /", "Timestep and convergence tuning (ECLIPSE)."),
    "END": ("", "End of the deck; anything after it is ignored."),
}


# NVRS keywords whose Deck field carries no comment in deck.hpp (or whose comment
# sits above a neighbouring field).  Each text is read off the code: field name,
# default and the branch in main.cu / deck.cpp that consumes it.
CURATED = {
    "AGGLEVELS": "BoomerAMG: number of coarse levels built by aggressive coarsening (HYPRE agg_num_levels).",
    "AGGPMAX": "BoomerAMG: maximum interpolation elements per row on aggressively coarsened levels (0 = no limit).",
    "AGGTRUNC": "BoomerAMG: truncation factor for interpolation on aggressively coarsened levels (0 = none).",
    "AIMCFL": "Adaptive implicit (AIM): throughput-CFL threshold below which a cell's saturation is treated explicitly.",
    "AMGNONGALERKIN": "BoomerAMG: drop tolerance for non-Galerkin coarse operators (0 = exact Galerkin RAP).",
    "AMGREUSEGROWTH": "Rebuild the reused AMG hierarchy when the Krylov count grows by more than this factor over the count at build time.",
    "AMGSEQTHRESH": "BoomerAMG: below this many rows the coarse levels are set up sequentially on the host.",
    "CASENAME": "Base name of the ECLIPSE-format output files (EGRID, INIT, UNRST, SMSPEC, UNSMRY, RSM).",
    "CUDAGRAPHGUARDAFTER": "Number of CUDA graph captures after which the CUDAGRAPHMINREUSE guard is evaluated.",
    "DRSEPS": "CPRDECOUPLE DRS: an equation enters the pressure row when a_ii >= DRSEPS * sum_j |a_ij|.",
    "DTCAPPROBEFACTOR": "Factor by which a learned dt failure ceiling is raised on a probe.",
    "DTCAPPROBEITERS": "A substep counts as cheap for ceiling probing when it converges in at most this many Newton iterations.",
    "DTFAILCAP": "On a convergence failure the dt ceiling drops to DTFAILCAP times the length that failed; 0 turns the ceiling off.",
    "DTTARGET": "Newton iterations per substep regarded as comfortable; the step-length controller steers towards it.",
    "GRAVITY": "1 includes gravity in the phase potentials, 0 ignores it.",
    "LINMAXIT": "Maximum outer Krylov (FGMRES/BiCGSTAB) iterations per linear solve.",
    "LINTOL": "Relative residual tolerance of the outer Krylov solve.",
    "MGRINTERP": "HYPRE MGR: interpolation type.",
    "MGRRELAX": "HYPRE MGR: relaxation type on the F-points.",
    "MGRSMOOTHITS": "HYPRE MGR: global smoother sweeps.",
    "MGRSWEEPS": "HYPRE MGR: F-relaxation sweeps per level.",
    "NEWTONMAX": "Maximum Newton iterations per substep before the substep is declared failed and chopped.",
    "NEWTONTOL": "Newton convergence tolerance: ratio of the current residual to the residual the substep started from (see the MB criterion).",
    "OUTDIR": "Directory for all output: logs, ECLIPSE files, dt_sequence.txt, figures.",
    "PATM": "Atmospheric (stock-tank) pressure.",
    "PBUB": "Bubble-point pressure for the analytic black-oil PVT (ignored when PVT tables are read).",
    "PERMZFILE": "File of vertical permeability values, one per cell.",
    "PINIT": "Initial reservoir pressure for a non-equilibrated start (ignored under EQUIL).",
    "POROMAX": "Upper clip on porosity read from file or generated.",
    "POROMIN": "Lower clip on porosity read from file or generated.",
    "RESTART": "GMRES restart length (basis vectors kept before restarting).",
    "SGINIT": "Initial gas saturation for a non-equilibrated start.",
    "SOINIT": "Initial oil saturation for a non-equilibrated start.",
    "SUBSTEPS": "Number of Newton substeps a report step is initially divided into.",
    "SWI": "Irreducible (connate) water saturation for analytic Corey curves.",
    "SWINIT": "Initial water saturation for a non-equilibrated start.",
    "SWR": "Residual water saturation for analytic Corey curves.",
    "TITLE": "Free-text run title printed in the banner and the report.",
}


def _comment_blocks(hpp: str) -> dict[str, dict]:
    """Map each field name in deck.hpp to {comment, type, default}."""
    out: dict[str, dict] = {}
    lines = hpp.splitlines()
    pending: list[str] = []
    decl = re.compile(
        r"^\s*(?P<type>(?:std::)?[\w:<>]+)\s+(?P<names>[\w\s,=.\-+eE\"']+?)\s*;\s*(?://\s*(?P<trail>.*))?$"
    )
    for ln in lines:
        s = ln.strip()
        if s.startswith("//"):
            pending.append(s[2:].strip())
            continue
        m = decl.match(ln)
        if m and m.group("type") not in ("return", "using", "namespace"):
            for part in m.group("names").split(","):
                part = part.strip()
                if not part:
                    continue
                name, _, default = part.partition("=")
                name = name.strip()
                if re.fullmatch(r"\w+", name):
                    text = " ".join(pending)
                    if m.group("trail"):
                        text = (text + " " + m.group("trail")).strip()
                    out[name] = {"type": m.group("type"), "default": default.strip() or None, "comment": text}
        if not s.startswith("//"):
            pending = [] if s else pending
    return out


def _keywords_from_cpp(cpp: str) -> dict[str, dict]:
    """Find ``k == "KEY"`` branches, the field they set and the values they accept."""
    kws: dict[str, dict] = {}
    for m in re.finditer(r'(?:\bk|tk\[0\])\s*==\s*"([A-Z0-9_]+)"', cpp):
        key = m.group(1)
        seg = cpp[m.end(): m.end() + 1500]
        stop = re.search(r"\n\s*else if \(k ==|\n\s*\};", seg)
        body = seg[: stop.start()] if stop else seg[:300]
        field = re.search(r"d\.(\w+)", body)
        values = sorted(set(re.findall(r'v\s*==\s*"(\w[^"]*)"', body)))
        err = re.search(r'runtime_error\(\s*"([^"]+)', body)
        entry = kws.setdefault(key, {"keyword": key, "fields": [], "values": [], "errors": []})
        if field and field.group(1) not in entry["fields"]:
            entry["fields"].append(field.group(1))
        for v in values:
            if v not in entry["values"]:
                entry["values"].append(v)
        if err:
            entry["errors"].append(err.group(1))
    return kws


def build(cuda_dir: Path) -> dict:
    cpp = (cuda_dir / "src" / "deck.cpp").read_text(encoding="utf-8", errors="replace")
    hpp = (cuda_dir / "include" / "deck.hpp").read_text(encoding="utf-8", errors="replace")
    fields = _comment_blocks(hpp)
    kws = _keywords_from_cpp(cpp)

    # The comment block also mentions keyword names directly ("DTSEQFILE: ...").
    for k, e in kws.items():
        docs, default, typ = [], None, None
        for f in e["fields"]:
            if f in fields:
                docs.append(fields[f]["comment"])
                default = default or fields[f]["default"]
                typ = typ or fields[f]["type"]
        if not any(docs):
            hit = re.search(r"//\s*" + re.escape(k) + r"\b[^\n]*(?:\n\s*//[^\n]*)*", hpp)
            if hit:
                docs.append(" ".join(x.strip().lstrip("/").strip() for x in hit.group(0).splitlines()))
        e["description"] = CURATED.get(k) or " ".join(d for d in docs if d).strip()
        e["default"] = default
        e["type"] = typ
        e["kind"] = "nvrs"
        e["syntax"] = f"{k} <value>" if not e["values"] else f"{k} {'|'.join(e['values'])}"

    for k, desc in ECLIPSE_SECTIONS.items():
        kws[k] = {"keyword": k, "kind": "section", "syntax": k, "description": desc,
                  "values": [], "default": None, "fields": [], "errors": [], "type": None}
    for k, (syn, desc) in ECLIPSE_KEYWORDS.items():
        if k in kws and kws[k]["kind"] == "nvrs":
            kws[k]["description"] = (kws[k]["description"] + " ECLIPSE: " + desc).strip()
            continue
        kws[k] = {"keyword": k, "kind": "eclipse", "syntax": f"{k}\n  {syn}" if syn else k,
                  "description": desc, "values": [], "default": None, "fields": [], "errors": [], "type": None}
    return {"source": str(cuda_dir), "count": len(kws), "keywords": dict(sorted(kws.items()))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cuda_dir", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path(__file__).with_name("keywords.json"))
    a = ap.parse_args()
    db = build(a.cuda_dir)
    a.out.write_text(json.dumps(db, indent=1), encoding="utf-8")
    undocumented = [k for k, v in db["keywords"].items() if not v["description"]]
    print(f"{db['count']} keywords -> {a.out}; {len(undocumented)} without a description")
    if undocumented:
        print("  " + " ".join(undocumented))


if __name__ == "__main__":
    main()
