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
import re
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML

# Choice sets the comments describe in prose; key name -> options.
CHOICES = {
    "fno_type": ["FNO", "PINO"],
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
    "optimiser": ["GA", "PSO", "EnOpt", "GA+EnOpt"],
    "dt_model": ["none", "QuantileGBM", "FNO1d"],
    "prior_model": ["none", "Extrapolate", "PODRidge", "FNO3d"],
    "binary": ["nvrs_cuda", "nvrs_cuda_tc", "nvrs_cuda_fp64"],
    "jacobian": ["ANALYTIC", "TENSORCORE"],
    "tc_precision": ["TF32", "FP32"],
    "numerical_solver": ["nvrs", "flow"],
    "mode": ["twin", "check"],
}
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


def _control(key: str, v: Any) -> dict:
    if key in CHOICES:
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


def schema(path: Path) -> list[dict]:
    """Flat list of {path, key, value, control, help, section} for every leaf."""
    data = _yaml().load(path.read_text(encoding="utf-8"))
    lead = _leading_comments(path)
    out = []

    def walk(node, prefix, section):
        for k, v in node.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            if hasattr(v, "items"):
                walk(v, p, p)
                continue
            help_ = (lead.get(p, "") + " " + _comment_for(node, k)).strip()
            val = [list(r) if isinstance(r, list) else r for r in v] if isinstance(v, list) else v
            out.append({"path": p, "key": str(k), "value": val, "control": _control(str(k), v),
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
