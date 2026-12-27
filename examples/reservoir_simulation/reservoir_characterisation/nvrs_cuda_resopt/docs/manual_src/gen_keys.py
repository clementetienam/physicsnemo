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
#
# Builds the key-reference tables of the resopt manual from the decks themselves, so that the
# manual quotes every key, its default and its help text exactly as the YAML files carry them.
#
#   python docs/manual_src/gen_keys.py          # writes docs/manual_src/keys_*.tex
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

DECKS = {
    "resopt": ROOT / "config" / "resopt.yaml",
    "small3p": ROOT / "config" / "small3p.yaml",
    "surrogate": ROOT / "surrogate" / "src" / "conf" / "DECK_CONFIG.yaml",
}

# keys whose comments in the deck are working notes: the text the manual prints instead
TEXT = {
    ("surrogate", "competition"): "Yes: aREKI and the other entrants run from the same prior and data; the best member and the ensemble "
        "mean are run once each in NVRS-CUDA and the better one is written as CHAMPION_RESERVOIR_MODEL. No: the method "
        "named in assimilation runs alone",
    ("surrogate", "competition_settings"): "entrants: aREKI, all (adds ESMDA, EnRML, IES2) or a list. max_iter: iterations. champion_rule: "
        "rmse+ssim, or rmse for a field case with no true rock. noise_relative and noise_floor: measurement error. "
        "model_error, model_error_bias, model_error_scale, areki_model_error_scale: the surrogate's own error. "
        "local_update, local_half_width: each well acts on the columns near it. smc_temps, smc_moves, mcmc_steps: samplers",
    ("surrogate", "iteration_count"): "largest number of outer iterations (aREKI cap, ES-MDA steps)",
    ("surrogate", "near_well_weight"): "weight of the near-well loss: 1 - R2 of pressure and saturations on the cells around the wells",
    ("surrogate", "near_well_max_frac"): "cap on the near-well loss as a multiple of the field loss; 0 = no cap",
    ("surrogate", "front_grad_weight"): "weight of the loss on saturation differences between neighbour cells at the fronts; 0 = off",
    ("surrogate", "sources"): "share of the well-model training rows from simulator states and from predicted states; 0 skips a source",
    ("resopt", "assimilation"): "Inversion method: aREKI (default), ESMDA, EnRML, IES2, RML, ADJOINT or DDPM-DSI",
    ("small3p", "method", "auto"): "auto (by forward model: nvrs -> ADJOINT alone, surrogate -> HYBRID), IES2 (iES version 2, Luo 2015; the "
        "default ensemble method), aREKI, ESMDA, EnRML, RML, ADJOINT (deterministic, grid), PCN, SMC, or HYBRID (IES2 -> pCN -> "
        "SMC -> ADJOINT, each stage started from the previous stage's MAP)",
    ("small3p", "verify_with_nvrs"): "After a match on the surrogate, run the whole matched ensemble with NVRS. No: only the MAP, "
        "the best member and the P10, P50 and P90 members",
    ("small3p", "early_stopping"): "Early stopping: stop once the best model's selection score has improved by less than min_delta "
        "(relative) over the last patience epochs",
}

_TEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
        "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
        "<": r"\textless{}", ">": r"\textgreater{}"}


def tex(s):
    s = s.replace("\u2014", ", ").replace("\u2013", "-").replace("\u2026", "...")
    s = s.replace("\u2248", "approx. ").replace("\u00d7", "x").replace("\u2192", "->")
    s = re.sub(r"\s+---\s+|\s+--\s+", ", ", s)
    s = s.encode("ascii", "ignore").decode()
    return "".join(_TEX.get(c, c) for c in s)


def parse(path):
    """Return [(section, key, value, help)] for keys at indent 0 and 2, help from the comments."""
    rows, pending, stack = [], [], []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        s = line.strip()
        if not s:
            pending = []
            continue
        if s.startswith("#"):
            txt = s.lstrip("#").strip()
            if txt and not set(txt) <= set("=-"):
                pending.append(txt)
            continue
        m = re.match(r"^( *)([A-Za-z_][A-Za-z0-9_]*):\s*(.*)$", line)
        if not m:
            pending = []
            continue
        ind, key, rest = len(m.group(1)), m.group(2), m.group(3)
        val, inline = rest, ""
        if "#" in rest:
            val, inline = rest.split("#", 1)
        val = val.strip().strip('"')
        help_ = " ".join(pending + ([inline.strip()] if inline.strip() else []))
        pending = []
        stack = [x for x in stack if x[0] < ind]
        section = stack[-1][1] if stack else ""
        if ind == 0:
            section = key
        if val == "":
            stack.append((ind, key if ind == 0 else (section + "." + key if section else key)))
            if ind == 0:
                continue
        if ind > 4:
            continue
        rows.append((section, key, val, help_))
    return rows


def _text(name, key, val, hlp):
    """The help text to print: the entry of TEXT for the key (and value, when it names one), else the comment."""
    hlp = TEXT.get((name, key, val), TEXT.get((name, key), hlp))
    for a, b in (("ESMDA, EKI, aREKI", "ESMDA, aREKI"), ("for EKI / aREKI", "for aREKI"),
                 ("(the user's setting for N = 20)", "(for N = 20)")):
        hlp = hlp.replace(a, b)
    return hlp


def table(rows, caption, label):
    out = [r"\begin{small}", r"\begin{longtable}{@{}p{0.25\textwidth}p{0.17\textwidth}p{0.52\textwidth}@{}}",
           rf"\caption{{{caption}}}\label{{{label}}}\\\toprule",
           r"Key & Default & Meaning\\\midrule\endfirsthead",
           r"\toprule Key & Default & Meaning\\\midrule\endhead",
           r"\bottomrule\endfoot"]
    last = None
    for sec, key, val, hlp in rows:
        if sec != last:
            out.append(rf"\multicolumn{{3}}{{@{{}}l}}{{\textbf{{\texttt{{{tex(sec)}}}}}}}\\[1pt]")
            last = sec
        v = tex(val) if val else "(section)"
        if len(v) > 40:
            v = v[:37] + "..."
        # let long values and keys break after a slash or an underscore
        brk = lambda t: t.replace("/", "/\\allowbreak{}").replace(r"\_", r"\_\allowbreak{}")
        out.append(rf"\texttt{{{brk(tex(key))}}} & \texttt{{{brk(v)}}} & {tex(hlp)}\\")
    out += [r"\end{longtable}", r"\end{small}"]
    return "\n".join(out) + "\n"


def main():
    caps = {
        "resopt": ("Keys of the workflow deck \\texttt{config/resopt.yaml}.", "tab:keys-resopt"),
        "small3p": ("Keys of the field-study deck \\texttt{config/small3p.yaml}.", "tab:keys-small3p"),
        "surrogate": ("Keys of the Norne surrogate deck \\texttt{surrogate/src/conf/DECK\\_CONFIG.yaml}.",
                      "tab:keys-surrogate"),
    }
    for name, path in DECKS.items():
        rows = [(s, k, v, _text(name, k, v, h)) for s, k, v, h in parse(path)]
        (HERE / f"keys_{name}.tex").write_text(table(rows, *caps[name]), encoding="utf-8")
        print(f"{name}: {len(rows)} keys -> keys_{name}.tex")


if __name__ == "__main__":
    main()
