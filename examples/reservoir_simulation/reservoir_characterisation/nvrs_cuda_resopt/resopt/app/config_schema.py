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

"""Turn a commented YAML file into a schema of clickable controls, and save edits back.

Every leaf becomes one control:
  "Yes"/"No", TRUE/FALSE, true/false     -> toggle
  value with a known choice set          -> segmented buttons
  int / float                            -> stepper (with the comment as help text)
  list of numbers / list of rows         -> table editor
  string                                 -> text box
The comment block directly above a key (and any trailing comment) becomes its help
text, so the YAML stays the single source of documentation.  Saving uses ruamel.yaml
round-trip mode, so comments, ordering and formatting survive.
"""

from __future__ import annotations

import io
import os
import re
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML

# Choice sets the comments describe in prose; key name -> options.
CHOICES = {
    "fno_type": ["FNO", "PINO"],
    "training_mode": ["data", "physics", "data_physics"],
    "model_type": ["FNO", "TRANSOLVER"],
    "assimilation": ["aREKI", "ESMDA", "DDPM-DSI"],
    "Relperm": [1, 2],
    "pde_method": [1, 2],
    "train_interest": [1, 2],
    "unroll_cost": ["AUTO", "TEACHER"],
    "Do_param_method": ["DCT", "VCAE"],
    "Generate_ensemble": ["afresh", "pre-trained"],
    "Type_of_experts": [1, 2, 3],
    "prior_method": ["two-point", "multiple-point", "mpslib"],
    "mpslib_method": ["mps_snesim_tree", "mps_snesim_list", "mps_genesim"],
    "forward_engine": ["NVRS-CUDA", "OPM-Flow"],
    "linsolver": ["AMGX", "HYPRE", "GINKGO"],
    "optimiser": ["GA", "PSO", "EnOpt", "GA+EnOpt", "PSO+EnOpt"],
    "dt_model": ["none", "QuantileGBM", "FNO1d"],
    "prior_model": ["none", "Extrapolate", "PODRidge", "FNO3d"],
    "binary": ["nvrs_cuda", "nvrs_cuda_tc", "nvrs_cuda_fp64"],
    "jacobian": ["ANALYTIC", "TENSORCORE"],
    "tc_precision": ["TF32", "FP32"],
    "numerical_solver": ["nvrs", "flow"],
    "mode": ["twin", "check"],
    "forward": ["proxy", "surrogate", "nvrs"],
    "history_match_forward": ["proxy", "surrogate", "nvrs"],
    "optimise_forward": ["proxy", "surrogate", "nvrs"],
    "target": ["locations", "rates", "both"],
    "competition": ["Yes", "No"],
    # HM competition: champion by data RMSE alone (field case) or RMSE + rock SSIM to a known true model
    "champion_rule": ["rmse+ssim", "rmse"],
    # the field parameterisations of resopt/hm/param.py (make()), vcae the default
    "parameterisation": ["vcae", "none", "pca", "dct", "ksvd", "kmeans", "normal_score", "logit", "level_set",
                         "autoencoder", "gan", "wgan", "ddim"],
}
# Where the same key has a different choice set in one place (dotted path -> options).
CHOICES_BY_PATH = {
    # "custom.INVERSE_PROBLEM.assimilation": ["aREKI", "ESMDA"],
    # "history_matching.assimilation": ["aREKI", "ESMDA", "EKI", "EnKF", "EnRML", "IES2", "RML",
    #                                   "ADJOINT", "DDPM-DSI"],
    # EKI and RML removed (user 2026-12-12)
    # EnKF removed too (user 2026-12-12)
    # IES removed too (user 2026-12-12)
    "history_matching.assimilation": ["aREKI", "ESMDA", "EnRML", "IES2",
                                      "ADJOINT", "DDPM-DSI"],
    # Norne: any of the nine alone (competition "No"), or the main loop of the competition (aREKI / ESMDA)
    # "custom.INVERSE_PROBLEM.assimilation": ["aREKI", "ESMDA", "EKI", "EnKF", "EnRML", "IES2", "RML"],
    "custom.INVERSE_PROBLEM.assimilation": ["aREKI", "ESMDA", "EnRML", "IES2"],
    # well model used downstream (user 2026-12-17: pick from a list, not typed)
    "custom.INVERSE_PROBLEM.Train_Moe": ["HYBRID", "FNO", "MoE", "BOTH", "LSTM"],
    "custom.geostats.type_geo": [1, 2, 3],
    "custom.geostats.mps.training_image": ["channels", "checkerboard", "strebelle", "lines", "bangladesh", "stones", "maze", "file"],
    "custom.geostats.mps.method": ["mps_snesim_tree", "mps_snesim_list", "mps_genesim"],
}
# Lists of names picked by clicking: the values the code reads at that path. The current values
# are always offered too, so nothing in a file disappears from its list.
_RATES = ["WOPR", "WWPR", "WGPR"]  # producer rates the labelled runs write (simulator_data/summaryShort.inc)
MULTI_BY_PATH = {
    "custom.well_measurements": _RATES,
    "loss.well_loss.outputs": _RATES,
    "custom.input_properties": ["PERM", "PORO", "FAULT", "PINI", "SINI", "SGINI", "SOINI"],
    "custom.output_properties": ["PRESSURE", "SWAT", "SGAS", "SOIL"],
    "custom.input_properties2": ["PERM", "PORO", "FAULT", "PRESSURE_PRIOR", "SWAT_PRIOR", "SGAS_PRIOR", "SOIL_PRIOR",
                                 "WGIR", "WWIR", "WTIR", "DELTA_TIME", "TIME"],
    "custom.output_properties2": ["PRESSURE", "SWAT", "SGAS", "SOIL", "DELTA_PRESSURE", "DELTA_SWAT", "DELTA_SGAS",
                                  "DELTA_SOIL"],
}
# Plain help for settings whose YAML comment is too terse to act on. Used in place of the comment.
HELP_BY_PATH = {
    "custom.PERMX_INCLUDE": "Name of the permeability file that each member's deck INCLUDEs. The workflow writes "
                            "one per member, with that member's permeability, into the member's folder; the deck "
                            "must INCLUDE a file of this name. A name, not a path.",
    "custom.PORO_INCLUDE": "Name of the porosity file each member's deck INCLUDEs, written per member like "
                           "PERMX_INCLUDE. A name, not a path.",
    "custom.FAULT_INCLUDE": "Name of the fault-multiplier file (MULTFLT) each member's deck INCLUDEs, written per "
                            "member with that member's fault multipliers. A name, not a path.",
    "custom.FAULT_INCLUDEE": "The original fault-multiplier file of the field (MULTFLT, one line per fault). It is "
                             "read, never written: it gives the fault names and base values the members are drawn "
                             "around. Path from surrogate/src.",
    "custom.file_location": "Folder holding the field's deck and every file it INCLUDEs. Its contents are copied "
                            "into each member's run folder before the member files above are written. Path from "
                            "surrogate/src.",
    "custom.COMPLETIONS_DATA": "The well completion schedule (COMPDAT and friends) of the field. The surrogate "
                               "reads the well names and the cells each well is open in from it. Path from "
                               "surrogate/src.",
    "custom.FAULT_DATA": "The fault definitions (FAULTS keyword): which cell faces each named fault cuts. Used with "
                         "FAULT_INCLUDEE to turn fault multipliers into a field on the grid. Path from surrogate/src.",
    "custom.DECK": "Start here: pick the field's main simulation deck (.DATA). The other file settings on this "
                   "page are then filled in from the deck's own INCLUDE files, so you do not need to know their "
                   "names. Each member runs a copy of the deck with its own rock files.",
    "custom.SUMMARY_DATA": "Where the deck's SUMMARY section is: its summary include, or the deck itself when "
                           "the section is written inline. Filled in from DECK. The wells listed under WOPR are the "
                           "producers the surrogate learns (taken in well-name order). Path from surrogate/src.",
}

# what each list name means, shown beside it in the page
NAME_HELP = {
    "WOPR": "well oil production rate", "WWPR": "well water production rate", "WGPR": "well gas production rate",
    "WWIR": "well water injection rate", "WGIR": "well gas injection rate", "WTIR": "total injection rate of a well",
    "PERM": "permeability of each cell (k / max k)", "PORO": "porosity of each cell",
    "FAULT": "fault transmissibility multipliers", "PINI": "initial pressure", "SINI": "initial water saturation",
    "SGINI": "initial gas saturation", "SOINI": "initial oil saturation",
    "PRESSURE": "cell pressure", "SWAT": "water saturation", "SGAS": "gas saturation", "SOIL": "oil saturation",
    "PRESSURE_PRIOR": "pressure at the previous step", "SWAT_PRIOR": "water saturation at the previous step",
    "SGAS_PRIOR": "gas saturation at the previous step", "SOIL_PRIOR": "oil saturation at the previous step",
    "DELTA_TIME": "length of the time step", "TIME": "time since the start",
    "DELTA_PRESSURE": "change of pressure over the step", "DELTA_SWAT": "change of water saturation over the step",
    "DELTA_SGAS": "change of gas saturation over the step", "DELTA_SOIL": "change of oil saturation over the step",
}
# lists the labelled data and the trained model were built with: changing one means both again
DATA_LISTS = {"custom.well_measurements", "loss.well_loss.outputs", "custom.input_properties",
              "custom.output_properties", "custom.input_properties2", "custom.output_properties2"}
BOOL_PAIRS = [("Yes", "No"), ("TRUE", "FALSE"), ("True", "False"), ("true", "false"), ("yes", "no")]


def _yaml():
    y = YAML()
    y.preserve_quotes = True
    y.width = 4096
    return y


def _comment_for(parent, key) -> str:
    txt = []
    ca = getattr(parent, "ca", None)
    if ca is None:
        return ""
    item = ca.items.get(key)
    if item:
        for tok in item:
            if tok is None:
                continue
            toks = tok if isinstance(tok, list) else [tok]
            for t in toks:
                if t is not None and hasattr(t, "value"):
                    txt.append(t.value)
    text = " ".join(txt)
    text = re.sub(r"#\s?", "", text)
    text = re.sub(r"[─═╔╗╚╝║]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _inline_comments(path: Path) -> dict[str, str]:
    """`key: value  # comment` -> {dotted.key: comment}."""
    out, stack = {}, []
    for raw in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^(\s*)([A-Za-z_][\w\-]*)\s*:(.*)$", raw)
        if not m or raw.strip().startswith("#"):
            continue
        indent = len(m.group(1))
        while stack and stack[-1][0] >= indent:
            stack.pop()
        stack.append((indent, m.group(2)))
        rest = m.group(3)
        if "#" in rest and not re.search(r"""['"][^'"]*#""", rest):
            out[".".join(k for _, k in stack)] = rest.split("#", 1)[1].strip()
    return out


def _leading_comments(path: Path) -> dict[str, str]:
    """Comment block immediately above each key, by dotted path (ruamel attaches
    those to the *previous* node, so they are collected from the text instead)."""
    out, stack, buf = {}, [], []
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if s.startswith("#"):
            t = re.sub(r"^#\s?", "", s)
            if not re.fullmatch(r"[─═╔╗╚╝║ ]*", t):
                buf.append(t)
            continue
        m = re.match(r"^(\s*)([A-Za-z_][\w\-]*)\s*:", raw)
        if not m:
            if not s:
                continue
            buf = []
            continue
        indent = len(m.group(1))
        while stack and stack[-1][0] >= indent:
            stack.pop()
        stack.append((indent, m.group(2)))
        out[".".join(k for _, k in stack)] = " ".join(buf).strip()
        buf = []
    return out


def _control(key: str, v: Any, path: str = "") -> dict:
    # GPU indices are picked from the GPUs the server finds, never typed.
    if key in ("gpus", "gpu_ids") and isinstance(v, list):
        return {"kind": "gpus"}
    if key in ("gpu", "nvrs_gpu", "NVRS_GPU") and isinstance(v, int) and not isinstance(v, bool):
        return {"kind": "gpu"}
    if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
        opts = list(MULTI_BY_PATH.get(path, []))
        opts += [x for x in v if x not in opts]
        return {"kind": "multi", "options": opts, "help": {o: NAME_HELP[o] for o in opts if o in NAME_HELP},
                "note": "Changing this means labelling and training again." if path in DATA_LISTS else ""}
    # A choice set applies only when the current value is one of its options, so a key that
    # is a Yes/No switch in one section and a choice in another (forward) gets the right control.
    if path in CHOICES_BY_PATH and str(v) in [str(o) for o in CHOICES_BY_PATH[path]]:
        return {"kind": "choice", "options": CHOICES_BY_PATH[path]}
    if key in CHOICES and str(v) in [str(o) for o in CHOICES[key]]:
        return {"kind": "choice", "options": CHOICES[key]}
    if isinstance(v, bool):
        return {"kind": "toggle", "on": True, "off": False}
    if isinstance(v, str):
        for on, off in BOOL_PAIRS:
            if v in (on, off):
                return {"kind": "toggle", "on": on, "off": off}
        return {"kind": "text"}
    if isinstance(v, int):
        return {"kind": "number", "step": 1, "integer": True}
    if isinstance(v, float):
        step = 10 ** (int(f"{abs(v):e}".split("e")[1]) - 1) if v else 0.1
        return {"kind": "number", "step": step, "integer": False}
    if isinstance(v, list):
        return {"kind": "table" if v and isinstance(v[0], list) else "list"}
    return {"kind": "text"}


# Names the code writes into each run folder (not files to pick), and folders outside this tree.
NOT_FILES = {"custom.PERMX_INCLUDE", "custom.PORO_INCLUDE", "custom.FAULT_INCLUDE", "custom.geostats.mps.exe_folder",
             "ckpt_path"}
_ROOT = Path(__file__).resolve().parents[2]


def _linux_cfg(cfg_path: Path) -> bool:
    """DECK_CONFIG.yaml is read by the surrogate scripts on the Linux side (WSL)."""
    return cfg_path.name == "DECK_CONFIG.yaml"


_MPS_DIRS: list[str] | None = None


def _mpslib_folders() -> list[str]:
    """Folders on the training machine (WSL on Windows) that hold the MPSlib programs. One look, then cached."""
    global _MPS_DIRS
    if _MPS_DIRS is None:
        import subprocess
        from resopt import paths
        cmd = f"bash {paths.to_wsl(Path(__file__).with_name('find_mpslib.sh'))}"
        try:
            r = subprocess.run(paths.shell(cmd), capture_output=True, text=True, timeout=30)
            _MPS_DIRS = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
        except Exception:
            _MPS_DIRS = []
    return _MPS_DIRS


# the member files a deck INCLUDEs, and the keyword each should start with
_MEMBER_INC = {"custom.PERMX_INCLUDE": "PERMX", "custom.PORO_INCLUDE": "PORO", "custom.FAULT_INCLUDE": "MULTFLT"}


def _deck_includes(deck: Path) -> list[tuple[str, str, str]]:
    """(name as written, section, first keyword of the file) for every INCLUDE of a deck."""
    out, section = [], ""
    lines = deck.read_text(errors="replace").splitlines()
    for i, ln in enumerate(lines):
        t = ln.split("--", 1)[0].strip()
        w = t.split()[0].upper() if t else ""
        if w in ("RUNSPEC", "GRID", "EDIT", "PROPS", "REGIONS", "SOLUTION", "SUMMARY", "SCHEDULE"):
            section = w
        elif w == "INCLUDE":
            nxt = next((x.split("--", 1)[0].strip() for x in lines[i + 1:] if x.split("--", 1)[0].strip()), "")
            name = nxt.strip("'\" /").strip("'\"")
            if name:
                out.append((name, section, _first_keyword(deck.parent / name)))
    return out


def _member_include_control(cfg_path: Path, p: str, v: Any):
    """PERMX/PORO/FAULT_INCLUDE: a menu of the names the deck (custom.DECK) INCLUDEs, the right kind first."""
    try:
        deck = _yaml().load(cfg_path.read_text(encoding="utf-8"))["custom"]["DECK"]
    except Exception:
        return None
    src = cfg_path.resolve().parents[1]
    d = Path(str(deck)) if Path(str(deck)).is_absolute() else (src / str(deck)).resolve()
    if not d.is_file():
        return None
    want = _MEMBER_INC[p]
    incs = _deck_includes(d)
    incs.sort(key=lambda x: (x[2] != want, x[1] != "GRID"))
    labels = {n: f"{n}   ({sec or 'deck'}, file starts with {kw or '?'})" for n, sec, kw in incs}
    ok = any(n == str(v) and kw == want for n, _, kw in incs)
    note = (f"The files {d.name} INCLUDEs; this one must start with {want}." if ok else
            f"{v} is not an INCLUDE of {d.name} starting with {want}: pick one from the list.")
    return {"kind": "file", "folder": False, "options": [n for n, _, _ in incs], "labels": labels, "note": note}


def _file_control(cfg_path: Path, p: str, v: Any):
    """A file or folder picker for a path setting whose target exists: the entries of its folder.

    A relative value is read the way the code reads it: from the config's working folder
    (surrogate/src for DECK_CONFIG.yaml), else from the surrogate folder or the repository root.
    The options keep the value's own form (same relative prefix), so the code reads them unchanged."""
    if p == "workflow.case":  # a deck in decks/ or decks/user (Deck Studio), named without .DATA
        names = sorted({f.stem for d in ("decks", "decks/user") for f in (_ROOT / d).glob("*.DATA")} | {str(v)})
        return {"kind": "file", "folder": False, "options": names,
                "note": "Decks in decks/ and those saved from Deck Studio (decks/user). A Deck Studio deck runs as "
                        "it is; history matching changes its rock through PERMFILE/POROFILE."}
    if p == "custom.geostats.mps.exe_folder":  # where the MPSlib programs are, found on the machine
        found = _mpslib_folders()
        ok = str(v) in found
        note = (f"MPSlib programs found in {len(found)} folder(s) on this machine; any of them works." if ok else
                f"No MPSlib programs in {v}. Pick a folder from the list." if found else
                "No MPSlib programs found on this machine: install scikit-mps in the training venv "
                "(pip install scikit-mps), or build MPSlib and type its folder under Other path.")
        return {"kind": "file", "folder": True, "options": found or [str(v)], "note": note}
    if p in _MEMBER_INC:
        return _member_include_control(cfg_path, p, v)
    if p in NOT_FILES or not isinstance(v, str) or not v.strip():
        return None
    q = Path(v)
    bases = [Path("/")] if q.is_absolute() else [cfg_path.resolve().parents[1], cfg_path.resolve().parents[2], _ROOT]
    for b in bases:
        t = (b / q).resolve() if not q.is_absolute() else q
        if not t.exists() or (not q.is_absolute() and not t.is_relative_to(_ROOT)):
            continue
        folder = t.parent
        pre = v.replace("\\", "/").rsplit("/", 1)[0] + "/" if "/" in v.replace("\\", "/") else ""
        if t.is_dir():
            def _isdir(d):  # a WSL symlink (surrogate/RUNS while labelling) cannot be read from Windows
                try:
                    return d.is_dir()
                except OSError:
                    return False
            items = sorted(d.name for d in folder.iterdir() if _isdir(d) and not d.name.startswith("."))
            return {"kind": "file", "folder": True, "options": [pre + n for n in items],
                    "base": "" if q.is_absolute() else str(b), "dir": str(folder), "linux": _linux_cfg(cfg_path)}
        ext = t.suffix.lower()
        def _isfile(f):
            try:
                return f.is_file()
            except OSError:
                return False
        files = sorted((f for f in folder.iterdir() if _isfile(f) and not f.name.startswith(".")),
                       key=lambda f: (f.suffix.lower() != ext, f.name.lower()))
        return {"kind": "file", "folder": False, "options": [pre + f.name for f in files][:300],
                "base": "" if q.is_absolute() else str(b), "dir": str(folder), "linux": _linux_cfg(cfg_path)}
    return None


def _first_keyword(f: Path) -> str:
    """The first ECLIPSE keyword in an include file (comments and blank lines skipped)."""
    try:
        with open(f, errors="replace") as h:
            for ln in h:
                t = ln.split("--", 1)[0].strip()
                if t:
                    return t.split()[0].upper()
    except OSError:
        pass
    return ""


def deck_files(cfg_path: Path, deck: str) -> dict:
    """The file settings of DECK_CONFIG worked out from the deck itself.

    Reads the deck's INCLUDE files and recognises each by its first keyword (PERMX, PORO,
    MULTFLT, FAULTS, WELSPECS/COMPDAT) or its section (SUMMARY). Paths are written relative to
    surrogate/src, as the code reads them; the three member files are bare names."""
    src = cfg_path.resolve().parents[1]
    d = Path(deck)
    d = d if d.is_absolute() else (src / d).resolve()
    if not d.is_file():
        return {"error": f"no deck at {d}", "values": {}, "found": {}}
    def rel(p: Path) -> str:  # relative to surrogate/src; another drive gets its full path, as WSL reads it
        if Path(p).drive.lower() != src.drive.lower():
            from resopt import paths
            return paths.to_wsl(Path(p))
        return os.path.relpath(p, src).replace("\\", "/")
    vals, found, missing = {"custom.file_location": rel(d.parent), "custom.DECK": rel(d)}, {}, []
    section = ""
    lines = d.read_text(errors="replace").splitlines()
    for i, ln in enumerate(lines):
        t = ln.split("--", 1)[0].strip()
        if not t:
            continue
        w = t.split()[0].upper()
        if w in ("RUNSPEC", "GRID", "EDIT", "PROPS", "REGIONS", "SOLUTION", "SUMMARY", "SCHEDULE"):
            section = w
            continue
        if w != "INCLUDE":
            continue
        nxt = next((x.split("--", 1)[0].strip() for x in lines[i + 1:] if x.split("--", 1)[0].strip()), "")
        name = nxt.strip("'\" /").strip("'\"")
        f = (d.parent / name)
        if not f.is_file():
            continue
        kw = _first_keyword(f)
        pick = {"PERMX": ["custom.PERMX_INCLUDE"], "PORO": ["custom.PORO_INCLUDE"],
                "MULTFLT": ["custom.FAULT_INCLUDE", "custom.FAULT_INCLUDEE"], "FAULTS": ["custom.FAULT_DATA"]}.get(kw, [])
        if section == "SCHEDULE" and (kw in ("WELSPECS", "COMPDAT") or "COMPDAT" in f.read_text(errors="replace")):
            pick = ["custom.COMPLETIONS_DATA"]
        if section == "SUMMARY":
            pick = ["custom.SUMMARY_DATA"]
        for k in pick:
            if k in vals:
                continue  # the first one wins
            vals[k] = name if k in ("custom.PERMX_INCLUDE", "custom.PORO_INCLUDE", "custom.FAULT_INCLUDE") else rel(f)
            found[k] = f"{name} ({section or 'deck'}, starts with {kw})"
    # Written in the deck itself rather than in an include: the readers only look for the keyword
    # blocks (WOPR in SUMMARY_DATA; WELSPECS, WCONINJE, WCONHIST in COMPLETIONS_DATA), so the deck serves.
    text = "\n".join(lines)
    if "custom.SUMMARY_DATA" not in vals and any(r for r in _records(text, "WOPR")):
        vals["custom.SUMMARY_DATA"], found["custom.SUMMARY_DATA"] = rel(d), f"{d.name} (its own SUMMARY section)"
    if "custom.COMPLETIONS_DATA" not in vals and _records(text, "WELSPECS"):
        vals["custom.COMPLETIONS_DATA"], found["custom.COMPLETIONS_DATA"] = rel(d), f"{d.name} (its own SCHEDULE section)"
    for k in ("custom.PERMX_INCLUDE", "custom.PORO_INCLUDE", "custom.FAULT_INCLUDE", "custom.FAULT_INCLUDEE",
              "custom.FAULT_DATA", "custom.COMPLETIONS_DATA", "custom.SUMMARY_DATA"):
        if k not in vals:
            missing.append(k.split(".", 1)[1])
    dirs = {k: str((src / v).resolve().parent) for k, v in vals.items() if "/" in v or k == "custom.file_location"}
    return {"values": vals, "found": found, "missing": missing, "dirs": dirs}


def _records(text: str, kw: str) -> list[list[str]]:
    """The records (lines up to the closing /) of every occurrence of keyword ``kw``."""
    out, on = [], False
    for ln in text.splitlines():
        t = ln.split("--", 1)[0].strip()
        if not t:
            continue
        if not on:
            on = t.split()[0].upper() == kw
            continue
        if t.startswith("/"):
            on = False
            continue
        out.append(t.rstrip("/").replace("'", " ").split())
    return out


def summary_info(cfg_path: Path, summary: str, completions: str) -> dict:
    """The current SUMMARY_DATA text and the wells of the completion schedule, for the summary editor."""
    src = cfg_path.resolve().parents[1]
    s, c = (src / summary).resolve(), (src / completions).resolve()
    # a summary written inline in the deck: show only its SUMMARY section
    text = (_section_text(s) if s.suffix.upper() == ".DATA" else s.read_text(errors="replace")) if s.is_file() else ""
    sched = c.read_text(errors="replace") if c.is_file() else ""
    wells = list(dict.fromkeys(r[0] for r in _records(sched, "WELSPECS") if r))
    inj = {r[0]: (r[1].upper() if len(r) > 1 else "") for r in _records(sched, "WCONINJE") if r}
    return {"text": text, "path": summary, "folder": str(s.parent),
            "producers": [w for w in wells if w not in inj],
            "water_injectors": [w for w in wells if inj.get(w, "").startswith("WAT")],
            "gas_injectors": [w for w in wells if inj.get(w, "").startswith("GAS")]}


_SECTIONS = ("RUNSPEC", "GRID", "EDIT", "PROPS", "REGIONS", "SOLUTION", "SUMMARY", "SCHEDULE")


def _summary_span(lines: list[str]):
    """(first, last) line index of the body of the deck's SUMMARY section, or None."""
    start = None
    for i, ln in enumerate(lines):
        t = ln.split("--", 1)[0].strip()
        w = t.split()[0].upper() if t else ""
        if start is None and w == "SUMMARY":
            start = i + 1
        elif start is not None and w in _SECTIONS:
            return start, i
    return (start, len(lines)) if start is not None else None


def _section_text(deck: Path) -> str:
    """The SUMMARY section body of a deck, for the editor when the summary is written inline."""
    lines = deck.read_text(errors="replace").splitlines()
    sp = _summary_span(lines)
    return "\n".join(lines[sp[0]:sp[1]]).strip() + "\n" if sp else ""


def write_summary(cfg_path: Path, folder: str, name: str, text: str, deck: str, old: str) -> dict:
    """Write a new summary include next to the deck, and a copy of the deck that INCLUDEs it.

    The runs only write what the deck INCLUDEs, so a new summary file needs a deck naming it. Neither
    the old summary nor the old deck is overwritten: the labelled data and the trained model were
    built with them. In the copy, the SUMMARY-section INCLUDE of the old summary file is renamed; a
    SUMMARY section written inline is replaced by one INCLUDE of the new file. Returns the paths of
    both, from surrogate/src."""
    src = cfg_path.resolve().parents[1]
    name = Path(name).name
    if not re.fullmatch(r"[A-Za-z0-9_.-]+\.inc", name, re.I):
        raise ValueError("use a plain file name ending in .inc (letters, digits, _ . -)")
    dk = Path(deck) if Path(deck).is_absolute() else (src / deck).resolve()
    if not dk.is_file():
        raise ValueError(f"no deck at {dk}: set DECK first")
    f = dk.parent / name  # beside the deck, where the deck's INCLUDE finds it
    new_deck = dk.with_name(f"{dk.stem}_{Path(name).stem}{dk.suffix}")
    for x in (f, new_deck):
        if x.exists():
            raise ValueError(f"{x.name} already exists; choose another summary name (existing files are never overwritten)")
    lines = dk.read_text(errors="replace").splitlines()
    sp = _summary_span(lines)
    if sp is None:
        raise ValueError(f"{dk.name} has no SUMMARY section")
    a, b = sp
    oldname = Path(old).name.lower() if old else ""
    hit = None
    for i in range(a, b):
        t = lines[i].split("--", 1)[0].strip()
        if t.upper().startswith("INCLUDE"):
            k = next((j for j in range(i + 1, b) if lines[j].split("--", 1)[0].strip()), None)
            if k is not None and lines[k].split("--", 1)[0].strip().strip("'\" /").lower() == oldname:
                hit = k
                break
    if hit is not None:  # the old summary is an include: name the new one instead
        # only the name changes; quotes, spacing and any closing / stay as the deck wrote them
        ln = lines[hit]
        nm = ln.split("--", 1)[0].strip().strip("'\" /")
        lines[hit] = ln.replace(nm, name, 1)
        how = f"its SUMMARY INCLUDE of {Path(old).name} now names {name}"
    else:  # written inline (or the include was not found): the section becomes one INCLUDE of the new file
        lines[a:b] = ["", "INCLUDE", f" '{name}' /", ""]
        how = f"its SUMMARY section is now INCLUDE '{name}'"
    f.write_text(text.rstrip() + "\n", encoding="utf-8", newline="\n")
    new_deck.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    rel = lambda p: os.path.relpath(p, src).replace("\\", "/") if p.drive.lower() == src.drive.lower() else str(p)
    return {"path": rel(f), "deck": rel(new_deck), "folder": str(dk.parent), "how": f"{new_deck.name}: {how}"}


def schema(path: Path) -> list[dict]:
    """Flat list of {path, key, value, control, help, section} for every leaf."""
    data = _yaml().load(path.read_text(encoding="utf-8"))
    lead, inline = _leading_comments(path), _inline_comments(path)
    out = []

    def walk(node, prefix, section):
        for k, v in node.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            if hasattr(v, "items"):
                walk(v, p, p)
                continue
            # ruamel files the comment above the *next* key under this one, so the help is
            # taken from the text: the comment block above the key and a same-line comment.
            help_ = (lead.get(p, "") + " " + inline.get(p, "")).strip()
            # divider comments (── Title ──, ====) are layout in the file, not help
            help_ = re.sub(r"\s+", " ", re.sub(r"[─━=]{2,}", " ", help_)).strip()
            help_ = HELP_BY_PATH.get(p, help_)
            val = [list(r) if isinstance(r, list) else r for r in v] if isinstance(v, list) else v
            ctl = _control(str(k), v, p)
            if ctl["kind"] == "text":
                ctl = _file_control(path, p, v) or ctl
            out.append({"path": p, "key": str(k), "value": val, "control": ctl,
                        "help": help_, "section": section or "(top level)"})

    walk(data, "", "")
    return out


def save(path: Path, updates: dict[str, Any]) -> int:
    """Apply {dotted.path: value} and write back with comments preserved."""
    y = _yaml()
    data = y.load(path.read_text(encoding="utf-8"))
    n = 0
    for p, v in updates.items():
        node, keys = data, p.split(".")
        for k in keys[:-1]:
            node = node[k]
        old = node.get(keys[-1])
        if isinstance(old, bool):
            v = bool(v)
        elif isinstance(old, int) and not isinstance(old, bool):
            v = int(v)
        elif isinstance(old, float):
            v = float(v)
        node[keys[-1]] = v
        n += 1
    buf = io.StringIO()
    y.dump(data, buf)
    path.write_text(buf.getvalue(), encoding="utf-8")
    return n
