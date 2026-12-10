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

"""HTML comparison of history-matching runs: HYBRID on the surrogate (each finished stage) against
ADJOINT on NVRS-CUDA, every number from NVRS runs of the results (result.json, posterior.npz of each
tag) and the progress of running stages from the study logs.

    python -m resopt.hm.compare_report [--config config/small3p.yaml] [--out <html>]
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
from pathlib import Path

import numpy as np
from resopt import permspace as ps  # m <-> k: ln k or k / maxK

from resopt.hm.adjoint_report import KINDS, UNITS, _png, parse_log

TAGS = [("hm_nvrs_ADJOINT_none", "ADJOINT on NVRS (smoothed gradient)"),
        ("hm_surrogate_HYBRID_vcae_1_IES2", "HYBRID 1: IES2 (surrogate)"),
        ("hm_surrogate_HYBRID_vcae_2_PCN", "HYBRID 2: pCN (surrogate)"),
        ("hm_surrogate_HYBRID_vcae_3_SMC", "HYBRID 3: SMC (surrogate)"),
        ("hm_surrogate_HYBRID_vcae_4_ADJOINT", "HYBRID 4: ADJOINT (surrogate, final)")]
COLORS = ["#c0392b", "#2471a3", "#7d3c98", "#b9770e", "#138d75"]


def parse_hybrid(log: Path) -> dict:
    out = {"ies2": [], "pcn": [], "smc": [], "adj": [], "lines": []}
    if not log.exists():
        return out
    for ln in log.read_text(errors="replace").splitlines():
        m = re.search(r"IES2\] iter (\d+): accepted, obj ([\d.eE+-]+) -> ([\d.eE+-]+)", ln)
        if m:
            out["ies2"].append((int(m.group(1)), float(m.group(3))))
        m = re.search(r"pCN step (\d+)/(\d+): acceptance ([\d.]+).*mean Phi ([\d.eE+-]+), min Phi ([\d.eE+-]+)", ln)
        if m:
            out["pcn"].append((int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5))))
        m = re.search(r"SMC.*?(step|stage) (\d+).*?Phi ([\d.eE+-]+)", ln)
        if m and "pCN" not in ln:
            out["smc"].append((int(m.group(2)), float(m.group(3))))
        if re.search(r"HYBRID|assimilated window NRMSE|MAP \(member", ln):
            out["lines"].append(ln.strip())
    return out


def build(cfg_path: str, out_html: str | None = None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from resopt.hm import observations as obs
    from resopt.study import Study, load_cfg

    st = Study(load_cfg(cfg_path), log=lambda *_: None)
    nx, ny, nz = st.dims
    lay = st.layout()
    d = np.array(st.state["d_obs"])
    h = st.c["history_matching"]
    Cd = obs.noise_variance(d, lay, {k: tuple(v) for k, v in (h.get("noise") or {}).items()})
    sd = np.sqrt(Cd)
    nt = len(lay.times)
    truth = ps.to_m(np.load(st.case.field.parent / "truth_perm.npy").ravel())
    M0 = np.load(st.out / "prior.npz")["logk"].astype(float)
    logs = st.out.parent
    hyb = parse_hybrid(logs / "stage8_hm_hybrid_surrogate.log")
    adj = parse_log(logs / "stage7_hm_adjoint_nvrs.log")

    runs = []
    for (tag, label), col in zip(TAGS, COLORS):
        p = st.out / tag
        if not (p / "result.json").exists():
            continue
        r = json.loads((p / "result.json").read_text())
        z = np.load(p / "posterior.npz")
        k = int(r["map"]["member"])
        xm = z["logk"][k].astype(float)
        runs.append({"tag": tag, "label": label, "col": col, "r": r, "G": z["G"], "G0": z["G0"], "X": z["logk"],
                     "xmap": xm, "gmap": z["G"][k], "corr": float(np.corrcoef(xm, truth)[0, 1])})
    if not runs:
        raise SystemExit("no finished history-matching result")

    # ---- KPI table
    def fmt(v, n=3):
        if isinstance(v, dict):
            v = v.get("posterior")
        return "&ndash;" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{n}g}"
    rows = []
    for q in runs:
        r = q["r"]
        rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in [
            html.escape(q["label"]), r["forward"], len(q["X"]),
            fmt(r["map"]["assim_nrmse"]), fmt(r["map"]["heldback_nrmse"]),
            fmt(r["assim_nrmse"]["posterior"]), fmt(r["heldback_nrmse"]["posterior"]),
            fmt(r.get("heldback_p10p90_coverage"), 2), fmt(r["map"]["logk_rmse_vs_truth"]),
            fmt(q["corr"], 2), fmt(r.get("surrogate_vs_nvrs_nrmse")), f"{r['wall_s'] / 60:.0f}"]) + "</tr>")
    kpi = ("<table><tr><th>method</th><th>forward model</th><th>members</th><th>MAP NRMSE matched</th>"
           "<th>MAP NRMSE held back</th><th>ensemble NRMSE matched</th><th>ensemble NRMSE held back</th>"
           "<th>P10&ndash;P90 coverage held back</th><th>MAP ln k RMSE to truth</th><th>MAP ln k corr. to truth</th>"
           "<th>surrogate vs NVRS NRMSE</th><th>wall (min)</th></tr>" + "".join(rows) + "</table>"
           f"<p class='note'>Every NRMSE is the normalised data error of NVRS-CUDA runs of the result (by the "
           f"observation sd), all quantities including injector WBHP. Prior: matched {fmt(runs[0]['r']['assim_nrmse']['prior'])}, "
           f"held back {fmt(runs[0]['r']['heldback_nrmse']['prior'])}, ln k RMSE {fmt(runs[0]['r']['logk_rmse_vs_truth']['prior'])}, "
           f"corr. {np.corrcoef(M0.mean(0), truth)[0, 1]:.2f}. 'surrogate vs NVRS' is the surrogate's own prediction "
           f"error against NVRS on the same fields.</p>")

    # ---- progress
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
    if adj["evals"]:
        e = np.array([v[1] for v in adj["evals"]])
        ax[0].semilogy(np.arange(1, len(e) + 1), e, ".-", color=COLORS[0], label="F per evaluation")
        ax[0].semilogy(np.arange(1, len(e) + 1), np.minimum.accumulate(e), "-", color="k", lw=1, label="best")
        ax[0].axhline(int(adj.get("n_d", 0)) or 160, ls="--", color="grey", lw=1, label="target")
    ax[0].set_title("ADJOINT on NVRS: producer misfit F")
    ax[0].set_xlabel("NVRS adjoint run")
    ax[0].legend(fontsize=8)
    if hyb["ies2"]:
        i, o = zip(*hyb["ies2"])
        ax[1].semilogy(i, o, "o-", color=COLORS[1])
    ax[1].set_title("HYBRID 1 IES2: ensemble objective (surrogate)")
    ax[1].set_xlabel("iteration")
    if hyb["pcn"]:
        s = np.array(hyb["pcn"])
        ax[2].plot(s[:, 0], s[:, 3], "-", color=COLORS[2], label="mean Phi")
        ax[2].plot(s[:, 0], np.minimum.accumulate(s[:, 4]), "--", color=COLORS[2], label="best Phi")
        ax[2].set_title(f"HYBRID 2 pCN: data misfit Phi (surrogate), step {int(s[-1, 0])}/{int(s[-1, 1])}")
        ax[2].legend(fontsize=8)
    ax[2].set_xlabel("pCN step")
    prog = _png(fig)

    # ---- ln k maps
    layers = [0, 3, 6, 9] if nz >= 10 else list(range(nz))
    fields = [("truth", truth), ("prior mean", M0.mean(0))] + [(q["label"].split(" (")[0].replace("HYBRID ", "H") + " MAP", q["xmap"]) for q in runs]
    vmin, vmax = np.percentile(truth, [1, 99])
    fig, ax = plt.subplots(len(layers), len(fields), figsize=(2.6 * len(fields), 2.3 * len(layers)), squeeze=False)
    for j, (nm, f) in enumerate(fields):
        F3 = f.reshape(nz, ny, nx)
        for i, L in enumerate(layers):
            im = ax[i, j].imshow(F3[L], origin="lower", cmap="jet", vmin=vmin, vmax=vmax)
            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title(nm, fontsize=8)
            if j == 0:
                ax[i, j].set_ylabel(f"layer {L + 1}")
    fig.colorbar(im, ax=ax, shrink=0.6, label="ln k (mD)")
    maps = _png(fig)

    # ---- well data
    show = [(q, w) for q, w in lay.rows if q in ("WOPR", "WWCT", "WGOR", "WBHP")]
    ncol = 4
    nrow = int(np.ceil(len(show) / ncol))
    fig, ax = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 2.8 * nrow), squeeze=False)
    t = lay.times
    for n, (qn, w) in enumerate(show):
        a = ax[n // ncol, n % ncol]
        r = lay.rows.index((qn, w))
        s = slice(r * nt, (r + 1) * nt)
        G0 = runs[0]["G0"][:, s]
        a.fill_between(t, np.percentile(G0, 10, 0), np.percentile(G0, 90, 0), color="0.85", label="prior P10-P90")
        for q in runs:
            a.plot(t, q["gmap"][s], "-", color=q["col"], lw=1.3, label=q["label"].split(" (")[0])
        a.errorbar(t, d[s], yerr=sd[s], fmt="k.", ms=3, lw=0.6, label="observed")
        a.axvline(st.t_assim, color="grey", ls=":", lw=1)
        a.set_title(f"{qn} {w} ({UNITS.get(qn, '')})", fontsize=9)
    for n in range(len(show), nrow * ncol):
        ax[n // ncol, n % ncol].axis("off")
    ax[0, 0].legend(fontsize=7)
    wells = _png(fig)

    status = "<br>".join(html.escape(ln) for ln in hyb["lines"][-8:])
    running = [lab for tg, lab in TAGS if not (st.out / tg / "result.json").exists()]
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>HYBRID vs ADJOINT</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;margin:24px;color:#222;background:#fff}}
table{{border-collapse:collapse;font-size:13px}}td,th{{border:1px solid #ccc;padding:4px 8px;text-align:right}}
td:first-child,th:first-child{{text-align:left}}th{{background:#f2f2f2}}.note{{color:#555;font-size:13px;max-width:1100px}}
img{{max-width:100%}}h2{{margin-top:28px}}</style></head><body>
<h1>SMALL3P history matching: HYBRID on the surrogate vs ADJOINT on NVRS-CUDA</h1>
<p class="note">Truth: decks/SMALL3P/truth_perm.npy. Matched window t &le; {st.t_assim:g} d, held-back history to
{st.t_hist:g} d. Not finished yet: {html.escape(', '.join(running)) or 'none'}.</p>
<h2>Summary</h2>{kpi}
<h2>Progress</h2><img src="data:image/png;base64,{prog}">
<p class="note">{status}</p>
<h2>ln k: truth, prior mean and each MAP</h2><img src="data:image/png;base64,{maps}">
<h2>Well data: observed, prior P10&ndash;P90, each MAP (NVRS runs)</h2>
<p class="note">Dotted line: end of the matched window.</p><img src="data:image/png;base64,{wells}">
</body></html>"""
    out = Path(out_html) if out_html else st.out / "hm_hybrid_vs_adjoint.html"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(page, encoding="utf-8")
    os.replace(tmp, out)
    print(out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/small3p.yaml")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    build(a.config, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
