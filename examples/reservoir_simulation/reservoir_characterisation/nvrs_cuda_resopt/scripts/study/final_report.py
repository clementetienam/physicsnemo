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
# Final.html: the SMALL3P_MPS study end to end, the converged runs only:
#   1. forward surrogate: true rock, MLflow training, surrogate vs NVRS-CUDA states (maps, GIFs),
#      well models and rate proxies against NVRS-CUDA;
#   2. history matching: the 7 ensemble methods (VCAE and direct, Norne's data setup, 1000 members,
#      cap 20) on Norne's forward (states surrogate + learned well model, CMP_FWD), the calibrated
#      ensemble by Norne's keep-or-discard rule, each run's best member run in NVRS-CUDA, fields,
#      production curves (Norne's plot_rsm) and the best member against the observed data;
#   3. well placement and control optimisation on the winner: scenarios, sweeps, 3-D placement,
#      GIF movies, and the NVRS-CUDA forecasts of the confirmed plans.
# Writes runs/study/SMALL3P_MPS/final_report/Final.html (figures beside it).
#   python scripts/study/final_report.py
import html
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
STUDY = ROOT / "runs" / "study"  # hm_compare.py's tables, figures and log
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from resopt.hm import nvrs_hm_report as R  # noqa: E402
from resopt.study import Study, load_cfg  # noqa: E402
from resopt.study_report import optimisation_section, plot_ensembles  # noqa: E402

CFG = "config/small3p_mps.yaml"
FWD = os.environ.get("CMP_FWD", "states_lstm")
NMEM = int(os.environ.get("CMP_N", "500"))
SUFFIX = f"_N{NMEM}_{FWD}"
TABLE = STUDY / "compare_direct" / f"table_{FWD}.json"
LOG = STUDY / "rerun_states.log"
METHODS = ("EKI", "EnRML", "IES2", "aREKI", "ESMDA", "EnKF")


def fig_tag(png, cap):
    return f'<figure><img src="{png}"/><figcaption>{html.escape(cap)}</figcaption></figure>'


def b64_tag(path, cap):
    import base64
    return (f'<figure><img src="data:image/png;base64,{base64.b64encode(Path(path).read_bytes()).decode()}"/>'
            f"<figcaption>{html.escape(cap)}</figcaption></figure>")


def kept_ensembles():
    """{tag: 'k of n'} from the log: Norne's keep-or-discard rule picks the calibrated ensemble."""
    out, tag = {}, None
    if not LOG.exists():
        return out
    for line in LOG.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.search(r"compare: (hm_surrogate_\S+) start", line)
        if m:
            tag = m.group(1)
        m = re.search(r"calibrated ensemble \(Norne's rule\): ensemble (\d+) of 0\.\.(\d+)", line)
        if m and tag:
            out[tag] = f"{m.group(1)} of {m.group(2)}" + (" (prior)" if m.group(1) == "0" else "")
    return out


def rsm(path):
    import csv
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    head = rows[0]
    A = np.array([[float(v) for v in r] for r in rows[1:] if r], float)
    A = A[A[:, 0] > 0]  # the t = 0 row is the initialisation, not a report step
    return {h.split("(")[0]: A[:, i] for i, h in enumerate(head)}


def series(S, q, w):
    """One (quantity, well) series from an RSM_FVM table, in the observed data's units."""
    if q == "WGOR":
        o = S[f"{w}-WOPR"]
        return np.where(o > 0, S[f"{w}-WGPR"] / np.maximum(o, 1e-12), 0.0)
    if q == "WBHP" and f"{w}-WBHP" not in S:
        return S[f"{w}-IBHP"]
    if q == "WWCT":
        return S[f"{w}-WWCT"] / 100.0  # RSM_FVM in %, the data as a fraction
    return S[f"{w}-{q}"]


def best_vs_nvrs(st, tag, out):
    """Observed data, the true NVRS run, and the best member on the surrogate and in NVRS-CUDA."""
    from resopt.hm import observations as obs
    z = np.load(st.out / tag / "posterior.npz")
    lay = st.layout()
    d = np.array(st.state["d_obs"], float)
    t = np.asarray(lay.times, float)
    nt = len(t)
    G = np.asarray(z["G"], float)
    bi = int(z["best_idx"])
    g = G[bi]
    if G.shape[1] != d.size:  # a rate-only forward matched the producer rows only
        keep = np.concatenate([np.full(nt, q in obs.PRODUCER_QUANTITIES) for q, _ in lay.rows])
        full = np.full(d.size, np.nan)
        full[keep] = g
        g = full
    f_ = st.out / tag / "nvrs_best" / "M0000" / "OUTPUT" / "RSM_FVM.csv"
    S = rsm(f_) if f_.exists() else None
    tr = st.out / "truth" / "M0000" / "OUTPUT" / "RSM_FVM.csv"
    T = rsm(tr) if tr.exists() else None
    qs = list(dict.fromkeys(r[0] for r in lay.rows))
    wells = sorted({r[1] for r in lay.rows if r[0] != "WBHP"})
    fig, axs = plt.subplots(len(qs), len(wells), figsize=(3.3 * len(wells), 2.4 * len(qs)), squeeze=False)
    for a, q in enumerate(qs):
        ws = wells if q != "WBHP" else [r[1] for r in lay.rows if r[0] == "WBHP"]
        for b, w in enumerate(ws):
            k = next(i for i, r in enumerate(lay.rows) if tuple(r) == (q, w))
            ax = axs[a, b]
            if T is not None:
                ax.plot(T["Time"], series(T, q, w), color="0.6", lw=1, label="truth (NVRS)")
            ax.plot(t, d[k * nt:(k + 1) * nt], "ko", ms=2.5, label="observed")
            ax.plot(t, g[k * nt:(k + 1) * nt], color="#2563eb", lw=1.4, label=f"best member {bi}, surrogate")
            if S is not None:
                ax.plot(S["Time"], series(S, q, w), color="#d62728", lw=1.4, label=f"best member {bi}, NVRS-CUDA")
            ax.set_title(f"{w} {q}", fontsize=8)
            ax.tick_params(labelsize=7)
        for b in range(len(ws), len(wells)):
            axs[a, b].axis("off")
    axs[0, 0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "best_vs_nvrs.png", dpi=90)
    plt.close(fig)
    return "best_vs_nvrs.png"


def hm_sections(st, out):
    T = json.load(open(TABLE)) if TABLE.exists() else {}
    keep = kept_ensembles()
    done = [m for m in METHODS if f"{m} direct" in T or f"{m} vcae" in T]

    def score(m):
        return min(T.get(f"{m} {p}", {}).get("nvrs_best_nrmse", np.inf) for p in ("direct", "vcae"))
    done.sort(key=score)
    winner = None
    if done:
        m0 = done[0]
        p0 = min(("direct", "vcae"), key=lambda p: T.get(f"{m0} {p}", {}).get("nvrs_best_nrmse", np.inf))
        winner = f"hm_surrogate_{m0}_{p0}{SUFFIX}"
    f = lambda x: "" if x is None else (f"{x:,.1f}" if abs(x) >= 10 else f"{x:.2f}")  # noqa: E731
    rows = []
    for i, m in enumerate(done):
        cells = [m]
        for p in ("direct", "vcae"):
            r = T.get(f"{m} {p}", {})
            tag = f"hm_surrogate_{m}_{p}{SUFFIX}"
            cells += [f(r.get("nvrs_best_nrmse")), f(r.get("surrogate_best_nrmse")), f(r.get("surrogate_ensemble_nrmse")),
                      f"{f(r.get('logk_rmse_best'))} / {f(r.get('logk_rmse_mean'))}", keep.get(tag, "")]
        rows.append(f"<tr{' class=best' if i == 0 else ''}>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    head = ("<tr><th rowspan=2>method</th><th colspan=5>direct (ln k, porosity)</th><th colspan=5>VCAE</th></tr><tr>"
            + "<th>NVRS best member</th><th>surrogate best member</th><th>surrogate ensemble</th>"
              "<th>ln k RMSE best / mean</th><th>calibrated ensemble</th>" * 2 + "</tr>")
    parts = ["<h2>History matching: 7 ensemble methods</h2>",
             f"<p class=note>Forward: Norne's way, the autoregressive states surrogate (pressure, saturation) with the "
             f"learned <b>{FWD}</b> well model on the states, the whole ensemble gathered and run on the GPU each "
             f"iteration. {NMEM} members, at most 20 iterations, no localisation, no inflation. Norne's data setup: keep "
             "data &gt; 1e-4, rowwise scaling into [1, 10), C<sub>D</sub> = 0.05 &times; scaled datum, perturbations "
             "seeded 12345; aREKI with Norne's &alpha;. Calibrated ensemble by Norne's keep-or-discard rule (an "
             "iteration's ensemble is kept only when its mean-prediction RMSE improves). Each run's best-fitting "
             "member is run in NVRS-CUDA. NRMSE = rms of (simulated &minus; observed)/&sigma;. Ranked by the NVRS "
             "best-member NRMSE.</p>",
             f"<table><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table>" if rows else
             "<p class=note>No finished run yet.</p>"]
    if winner:
        parts.append(f"<p>Winner: <b>{html.escape(winner)}</b>; the optimisation runs on its calibrated ensemble.</p>")
    figs = [b64_tag(STUDY / "compare_direct" / f"fields_{m}_{FWD}.png", f"{m}: ln k and porosity, truth, VCAE and direct")
            for m in done if (STUDY / "compare_direct" / f"fields_{m}_{FWD}.png").exists()]
    if figs:
        parts += ["<h3>Fields</h3>"] + figs
    parts += ["<h2>History matching: production curves</h2>",
              "<p class=note>Per run: the observed data (black), the true NVRS-CUDA run (grey), the best member on the "
              "surrogate (blue) and the same member run in NVRS-CUDA (red). Then Norne's plot_rsm of the prior and "
              "calibrated ensembles against the truth. Direct runs open; VCAE runs folded.</p>"]
    for m in done:
        for p in ("direct", "vcae"):
            tag = f"hm_surrogate_{m}_{p}{SUFFIX}"
            if not (st.out / tag / "posterior.npz").exists():
                continue
            sub = out / tag
            sub.mkdir(exist_ok=True)
            r = T.get(f"{m} {p}", {})
            body = [fig_tag(f"{tag}/" + best_vs_nvrs(st, tag, sub),
                            f"{m} {p}: best member, NVRS NRMSE {f(r.get('nvrs_best_nrmse'))}")]
            for png, cap in plot_ensembles(st, tag, sub):
                if Path(png).exists():
                    body.append(fig_tag(f"{tag}/{Path(png).name}", f"{m} {p}: {cap}"))
            plt.close("all")
            title = (f"{m}, {p}: NVRS best-member NRMSE {f(r.get('nvrs_best_nrmse'))}; calibrated ensemble "
                     f"{keep.get(tag, '?')}")
            if p == "direct":
                parts += [f"<h3>{html.escape(title)}</h3>"] + body
            else:
                parts.append(f"<details><summary>{html.escape(title)}</summary>{''.join(body)}</details>")
    return parts, winner


def forecast_curves(st, out, Rj):
    """Field oil rate, water rate and water cut of the plans confirmed in NVRS-CUDA, mean over the
    matched members (run dirs plan-major, as study_optimise._nvrs_profiles runs them)."""
    cdir = st.out / "optimise" / "confirm"
    if not cdir.exists():
        return []
    o = st.c["optimisation"]
    K = int(o.get("realisations", 5))
    top = sorted((k for k in Rj if k != "sweeps"), key=lambda k: -Rj[k]["npv"])[: int(o.get("confirm_top", 3))]
    if "base" not in top:
        top.append("base")
    runs = sorted(p for p in cdir.iterdir() if (p / "OUTPUT" / "RSM_FVM.csv").exists())
    if len(runs) < len(top) * K:
        return [f"<p class=note>NVRS-CUDA forecasts: {len(runs)} of {len(top) * K} runs found.</p>"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for a, k in enumerate(top):
        Ss = [rsm(runs[a * K + j] / "OUTPUT" / "RSM_FVM.csv") for j in range(K)]
        n = min(len(S["Time"]) for S in Ss)
        tt = Ss[0]["Time"][:n]
        oil = np.mean([sum(v[:n] for c, v in S.items() if c.endswith("-WOPR")) for S in Ss], 0)
        wat = np.mean([sum(v[:n] for c, v in S.items() if c.endswith("-WWPR")) for S in Ss], 0)
        for ax, y in zip(axs, (oil, wat, wat / np.maximum(oil + wat, 1e-9))):
            ax.plot(tt, y, lw=1.5, label=k)
    for ax, nm in zip(axs, ("field oil rate, stb/d", "field water rate, stb/d", "field water cut")):
        ax.axvline(st.t_hist, color="k", ls="--", lw=0.8)
        ax.set_xlabel("days")
        ax.set_ylabel(nm)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "forecast_nvrs.png", dpi=100)
    plt.close(fig)
    return [fig_tag("forecast_nvrs.png", f"Confirmed plans in NVRS-CUDA, mean of {K} matched members; dashed line: "
                    f"end of history ({st.t_hist:g} d)")]


def main():
    st = Study(load_cfg(CFG))
    st.log = lambda *a, **k: None
    out = st.out / "final_report"
    out.mkdir(parents=True, exist_ok=True)
    parts = ["<h1>SMALL3P_MPS: forward surrogate, history matching, well placement and optimisation</h1>",
             f"<p class=note>Generated {time.strftime('%Y-%m-%d %H:%M')}. History 0&ndash;{st.t_hist:g} d (all of it "
             f"assimilated); the optimisation plans {st.t_hist:g}&ndash;{st.t_fore:g} d.</p>",
             "<p class=note><a href='#fwd'>1. Forward surrogate</a> &middot; <a href='#hm'>2. History matching</a> "
             "&middot; <a href='#opt'>3. Well placement and optimisation</a></p>"]

    # 1. forward surrogate --------------------------------------------------------------------
    parts.append("<h1 id=fwd>1. Forward surrogate</h1>")
    try:
        fig = R.truth_3d_figure(st)
        fig.savefig(out / "truth_rock_3d.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        parts += ["<h2>The true rock in 3-D</h2>", fig_tag("truth_rock_3d.png", "True ln k and porosity, wells as lines")]
    except Exception as e:  # noqa: BLE001
        parts.append(f"<p class=note>true rock: failed: {html.escape(repr(e))}</p>")
    for fn in (R.mlflow_section, R.surrogate_vs_nvrs, R.well_rate_match):
        try:
            parts += fn(st, out)
        except Exception as e:  # noqa: BLE001
            parts.append(f"<p class=note>{fn.__name__}: failed: {html.escape(repr(e))}</p>")
        plt.close("all")
    try:
        parts += R.rate_proxy_section(st)
    except Exception as e:  # noqa: BLE001
        parts.append(f"<p class=note>rate proxies: failed: {html.escape(repr(e))}</p>")

    # 2. history matching ---------------------------------------------------------------------
    parts.append("<h1 id=hm>2. History matching</h1>")
    hp, winner = hm_sections(st, out)
    parts += hp

    # 3. optimisation -----------------------------------------------------------------------
    parts.append("<h1 id=opt>3. Well placement and optimisation</h1>")
    opt = st.state.get("optimise")
    rj = st.out / "optimise" / "results.json"
    o = st.c["optimisation"]
    run_ = o.get("hm_run")
    if opt and rj.exists() and Path(opt["file"]).resolve() == rj.resolve() and run_ in st.state.get("hm", {}):
        hm = st.state["hm"]
        st.state = {**st.state, "hm": {run_: hm[run_]}}  # in memory only: the media draw this run's rock
        parts.append(f"<p class=note>On the calibrated ensemble of [{html.escape(run_)}] ({o.get('realisations', 5)} "
                     "matched members: the best fit first, then by misfit); forward "
                     f"{html.escape(str(o.get('forward')))} {html.escape(str(o.get('rate_proxy_model', '')))}; GA places "
                     "the new wells, EnOpt tunes the rates; the top plans are confirmed in NVRS-CUDA.</p>")
        parts += optimisation_section(st, out)
        parts += R.optimisation_media(st, out)
        parts += ["<h2>Forecast production of the confirmed plans (NVRS-CUDA)</h2>"]
        parts += forecast_curves(st, out, json.loads(rj.read_text()))
        plt.close("all")
    else:
        parts.append(f"<p class=note>Not run yet on the winner ({html.escape(str(winner))}).</p>")

    page = (f"<!doctype html><html><head><meta charset=utf-8><title>SMALL3P_MPS final report</title><style>{R.CSS}"
            "h1{margin-top:40px}tr.best td{background:#e6f4e6;font-weight:bold}</style></head><body>"
            + "\n".join(parts) + "</body></html>")
    tmp = out / "Final.html.tmp"
    tmp.write_text(page, encoding="utf-8")
    os.replace(tmp, out / "Final.html")
    print(f"wrote {out / 'Final.html'}")


if __name__ == "__main__":
    main()
