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

"""Study report: one self-contained HTML page (figures embedded), CSV tables, and an Excel
workbook with native charts when openpyxl is installed.

Contents: history-match scores per method; per-well data fans (prior, posterior, truth) with
the assimilation and held-back windows marked; permeability maps (truth, prior mean,
posterior mean); optimisation scenarios (NPV and water cut, 0..N new wells, NVRS check);
new-well NPV maps over IJK; NPV over the rate grid.
"""

from __future__ import annotations

import base64
import csv
import html
import io
import json
from pathlib import Path

import numpy as np
from resopt import permspace as ps  # m <-> k: ln k or k / maxK


def _fig_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _img(b64, cap):
    return f'<figure><img src="data:image/png;base64,{b64}"/><figcaption>{html.escape(cap)}</figcaption></figure>'


def _table(head, rows):
    h = "".join(f"<th>{html.escape(str(x))}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def _csv(path, head, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)


def _f(x, n=2):
    return "-" if x is None else (f"{x:.{n}f}" if isinstance(x, (int, float)) else str(x))


# Ensemble plots: Norne's own plot_variable / plot_rsm_inner
# (norne/src/inverse/inversion_operation_gather.py) - initial and history-matched
# ensembles in Norne's ensemble colour, truth in red, one panel per well.
NORNE_GATHER = (Path(__file__).resolve().parents[2] / "norne" / "src" / "inverse"
                / "inversion_operation_gather.py")
QUANTITY_LABELS = {
    "WOPR": (r"$Q_{oil}\ (stb/day)$", r"Oil Production Rate — $Q_{oil}$"),
    "WWPR": (r"$Q_{water}\ (stb/day)$", r"Water Production Rate — $Q_{water}$"),
    "WGPR": (r"$Q_{gas}\ (Mscf/day)$", r"Gas Production Rate — $Q_{gas}$"),
    "WWCT": ("water cut (-)", "Water Cut"),
    "WGOR": ("GOR (Mscf/stb)", "Gas-Oil Ratio"),
    "WBHP": ("BHP (psia)", "Injector Bottom-Hole Pressure"),
}


def norne_plotting():
    """plot_variable, plot_rsm_inner and initialize_arrays taken verbatim from Norne's
    inversion_operation_gather.py (the module itself pulls hydra, so only these three
    functions are compiled, with the module's matplotlib/numpy imports)."""
    import ast
    import matplotlib
    matplotlib.use("Agg")
    src = NORNE_GATHER.read_text(encoding="utf-8")
    tree = ast.parse(src)
    keep = {"plot_variable", "plot_rsm_inner", "initialize_arrays"}
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in keep]
    if {n.name for n in body} != keep:
        raise RuntimeError(f"Norne plotting functions not found in {NORNE_GATHER}")
    ns = {}
    header = ("from collections import OrderedDict", "import numpy as np", "import matplotlib.pyplot as plt",
              "import matplotlib.gridspec as gridspec", "from matplotlib.ticker import MaxNLocator")
    exec(chr(10).join(header), ns)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(NORNE_GATHER), "exec"), ns)
    return ns


def plot_ensembles(st, tag, out) -> list:
    """Per quantity, Norne's plot_rsm figure for the initial ensemble and for the final
    (history-matched) ensemble, each against the truth; the dashed line is the end of
    the assimilated window.  The posterior should keep the truth inside a narrower
    spread.  Returns [(png path, caption)]."""
    nf = norne_plotting()
    z = np.load(st.out / tag / "posterior.npz")
    lay = st.layout()
    d = np.array(st.state["d_obs"], float)
    t = np.asarray(lay.times, float)
    nt = len(t)
    if np.asarray(z["G"]).shape[1] != d.size:  # a rate-only surrogate matched the producer rows only
        from resopt.hm import observations as obs
        keep = np.concatenate([np.full(nt, q in obs.PRODUCER_QUANTITIES) for q, _ in lay.rows])
        lay, d = obs.rate_rows(lay), d[keep]
    made = []
    for q in dict.fromkeys(r[0] for r in lay.rows):
        idx = [k for k, r in enumerate(lay.rows) if r[0] == q]
        ylabel, sup = QUANTITY_LABELS.get(q, (q, q))
        true_mat = np.stack([d[k * nt:(k + 1) * nt] for k in idx], 1)
        for kind, G in (("PRIOR_ENSEMBLE", z["G0"]), ("POSTERIOR_ENSEMBLE", z["G"])):
            G = np.asarray(G, float)
            pred = [np.stack([G[j, k * nt:(k + 1) * nt] for k in idx], 1) for j in range(G.shape[0])]
            stem = out / kind
            nf["plot_rsm_inner"](t, pred, true_mat, G.shape[0], [lay.rows[k][1] for k in idx],
                                 [ylabel] * len(idx), str(stem), f"{q}_{tag}",
                                 suptitle="",  # Norne puts it at y=1.01 over the well titles; the HTML caption carries it
                                 vline_x=st.t_assim)
            made.append((Path(f"{stem}_{q}_{tag}.png"),
                         f"{sup}: {'initial' if kind.startswith('PRIOR') else 'history-matched'} ensemble vs truth"))
    return made


def optimisation_section(st, out, sheets=None) -> list:
    """HTML parts for the forecast optimisation (optimise/results.json): scenarios table, NPV and
    water cut by scenario, the new-well and rate sweeps; CSVs written to ``out``.  Shared by the
    study report and the history-matching report (resopt.hm.nvrs_hm_report)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = st.state
    parts = []
    sheets = {} if sheets is None else sheets
    # --- optimisation -------------------------------------------------------------------
    opt = s.get("optimise")
    if opt and Path(opt["file"]).exists():
        R = json.loads(Path(opt["file"]).read_text())
        sc = [k for k in R if k != "sweeps"]
        head = ["scenario", "new wells", "NPV surrogate M$", "NPV NVRS M$", f"water cut at {st.t_fore:g} d (surrogate)",
                "water cut (NVRS)", "injector rates", "producer liquid rates", "new wells (name, I, J, kind, rate)"]
        rows = []
        for k in sc:
            r = R[k]
            p = r["plan"]
            rows.append([k, len(p["new"]), _f(r["npv"] / 1e6, 1), _f(r.get("npv_nvrs", None) and r["npv_nvrs"] / 1e6, 1),
                         _f(r["wct_end"]), _f(r.get("wct_end_nvrs")),
                         "; ".join(f"{n} {v:.0f}" for n, v in p["inj"].items()),
                         "; ".join(f"{n} {v:.0f}" for n, v in p["lrat"].items()),
                         "; ".join(f"{n} ({i},{j}) {kd} {p['new_rate'][n]:.0f}" for n, i, j, kd in p["new"])])
        _csv(out / "optimisation.csv", head, rows)
        sheets["Scenarios"] = (head, rows, ("bar", 2, "NPV by scenario (M$)"))
        b = R[opt["best"]]
        verdict = (f"Best: <b>{opt['best']}</b>, NPV {b['npv'] / 1e6:.1f} M$ against {R['base']['npv'] / 1e6:.1f} M$ "
                   f"carrying on as now ({(b['npv'] - R['base']['npv']) / 1e6:+.1f} M$); field water cut at "
                   f"{st.t_fore:g} days {b['wct_end']:.2f} against {R['base']['wct_end']:.2f}.")
        parts += ["<h2>Forecast optimisation</h2>", f"<p>{verdict}</p>", _table(head, rows)]
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
        ax[0].bar(sc, [R[k]["npv"] / 1e6 for k in sc], color="#76b900", label="surrogate")
        nv = [R[k].get("npv_nvrs") for k in sc]
        ax[0].plot([i for i, v in enumerate(nv) if v], [v / 1e6 for v in nv if v], "kD", label="NVRS check")
        ax[0].set_ylabel("NPV, M$")
        ax[0].legend(fontsize=7)
        ax[1].bar(sc, [R[k]["wct_end"] for k in sc], color="#4a90d9")
        ax[1].set_ylabel(f"field water cut at {st.t_fore:g} d")
        parts.append(_img(_fig_b64(fig), "NPV and final water cut by scenario"))
        hrows = []
        for k in sc:
            for h in R[k].get("history", []):
                hrows.append([k, h["gen"], h["best"] / 1e6, h["mean"] / 1e6])
        if hrows:
            _csv(out / "optimiser_convergence.csv", ["scenario", "generation", "best NPV M$", "mean NPV M$"], hrows)
        sw = R.get("sweeps")
        if sw:
            I, J = sw["I"], sw["J"]
            fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
            for a_, key, nm in ((0, "npv_new_prod", "new producer"), (1, "npv_new_inj", "new injector")):
                G = np.array(sw[key]) / 1e6
                im = axs[a_].pcolormesh(np.array(I), np.array(J), G.T, cmap="RdYlGn", shading="nearest")
                for n, i, j, kd in st.syn.WELLS:
                    axs[a_].plot(i, j, "k^" if kd == "INJ" else "ko", ms=6)
                    axs[a_].annotate(n, (i, j), fontsize=7, xytext=(3, 3), textcoords="offset points")
                axs[a_].set_title(f"NPV (M$) with one {nm} at (I, J)", fontsize=9)
                axs[a_].set_xlabel("I")
                axs[a_].set_ylabel("J")
                fig.colorbar(im, ax=axs[a_])
                rows_ = [[i, j, G[a, b_]] for a, i in enumerate(I) for b_, j in enumerate(J)]
                _csv(out / f"sweep_{key}.csv", ["I", "J", "NPV M$"], rows_)
                sheets[f"NPV {nm}"] = (["J \\ I"] + I, [[j] + [round(float(G[a, b_]), 2) for a in range(len(I))]
                                                       for b_, j in enumerate(J)], None)
            Rr = np.array(sw["npv_rates"]) / 1e6
            im = axs[2].pcolormesh(sw["prod_rates"], sw["inj_rates"], Rr, cmap="RdYlGn", shading="nearest")
            axs[2].set_xlabel("producer liquid rate, stb/d (each)")
            axs[2].set_ylabel("injection rate, stb/d")
            axs[2].set_title("NPV (M$) over the rates", fontsize=9)
            fig.colorbar(im, ax=axs[2])
            parts.append(_img(_fig_b64(fig), "Where a new well pays, and the rates"))
            _csv(out / "sweep_rates.csv", ["injection rate", "producer liquid rate", "NPV M$", "water cut end"],
                 [[qi, ql, Rr[a, b_], sw["wct_rates"][a][b_]] for a, qi in enumerate(sw["inj_rates"])
                  for b_, ql in enumerate(sw["prod_rates"])])
            sheets["NPV vs rates"] = (["inj \\ prod"] + [round(x) for x in sw["prod_rates"]],
                                      [[round(qi)] + [round(float(v), 2) for v in Rr[a]] for a, qi in enumerate(sw["inj_rates"])],
                                      None)
            nw = [(R[k]["plan"] and len(R[k]["plan"]["new"]), R[k]["npv"] / 1e6) for k in sc if k.startswith("new_")]
            sheets["NPV vs well count"] = (["new wells", "NPV M$"], [list(x) for x in nw], ("line", 1, "NPV vs new wells"))

    return parts


def stage_report(st):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = st.out / "report"
    out.mkdir(parents=True, exist_ok=True)
    s = st.state
    parts = [f"<h1>{html.escape(st.case.name)} end-to-end study</h1>",
             f"<p>History 0&ndash;{st.t_hist:g} days; the history match sees 0&ndash;{st.t_assim:g} and is checked on "
             f"{st.t_assim:g}&ndash;{st.t_hist:g}; the optimisation plans {st.t_hist:g}&ndash;{st.t_fore:g}.</p>"]
    sheets = {}

    # --- surrogate training curves (log axes: the losses span decades) -------------------
    for label, which in (("surrogate (passive stage)", "passive"), ("surrogate (active learning)", "active")):
        try:
            p = st.surrogate_path(which)
            if not p.exists():
                continue
            import torch
            hist = torch.load(p, map_location="cpu", weights_only=False).get("history") or []
        except Exception:  # noqa: BLE001
            continue
        if not hist:
            continue
        ep = [h["epoch"] + 1 for h in hist]
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
        for k, nm in (("total", "training loss"), ("pressure", "pressure"), ("water", "water"), ("oil", "oil"),
                      ("gas", "gas"), ("semi", "semigroup"), ("phys", "physics"), ("well", "Peaceman error")):
            y = [h.get(k) for h in hist]
            if any(v is not None and v > 0 for v in y):
                axs[0].semilogy(ep, [v if (v is not None and v > 0) else np.nan for v in y], lw=1.2, label=nm)
        axs[0].set_title(f"{label}: training losses")
        for k, nm in (("train_rmse_rollout", "training runs"), ("val_rmse_in_horizon", "validation"),
                      ("val_rmse_dt_half", "validation at dt/2"), ("selection_score", "selection score")):
            y = [h.get(k) for h in hist]
            if any(v is not None and v > 0 for v in y):
                axs[1].semilogy(ep, [v if (v is not None and v > 0) else np.nan for v in y], lw=1.2, label=nm)
        axs[1].set_title(f"{label}: rollout RMSE")
        for a_ in axs:
            a_.set_xlabel("epoch")
            a_.grid(True, which="both", alpha=0.3)
            a_.legend(fontsize=7)
        parts.append(f"<h2>{html.escape(label)}</h2>")
        parts.append(_img(_fig_b64(fig), f"{label}: losses and rollout errors per epoch (log scale)"))

    # --- history matching ---------------------------------------------------------------
    hm = s.get("hm", {})
    if hm:
        head = ["run", "method", "forward", "parameterisation", "members", "assim NRMSE prior", "assim NRMSE post",
                "held-back NRMSE prior", "held-back NRMSE post", "held-back P10-P90 coverage", "ln k RMSE prior",
                "ln k RMSE post", "surrogate vs NVRS NRMSE", "wall s"]
        rows = []
        for tag, r in hm.items():
            pe = r.get("logk_rmse_vs_truth") or {}
            rows.append([tag, r["method"], r["forward"], r["parameterisation"], r["members"],
                         _f(r["assim_nrmse"]["prior"]), _f(r["assim_nrmse"]["posterior"]),
                         _f(r["heldback_nrmse"]["prior"]), _f(r["heldback_nrmse"]["posterior"]),
                         _f(r["heldback_p10p90_coverage"]["posterior"]), _f(pe.get("prior")), _f(pe.get("posterior")),
                         _f(r.get("surrogate_vs_nvrs_nrmse")), r["wall_s"]])
        _csv(out / "history_match.csv", head, rows)
        sheets["History match"] = (head, rows, None)
        parts += ["<h2>History matching</h2>",
                  "<p>NRMSE: root-mean-square of (simulated &minus; observed)/&sigma; over the window "
                  "(1 = matched to the noise level). Held-back = the history the match did not see.</p>",
                  _table(head, rows)]
        # every method on one semi-log chart: misfit per iteration, and the permeability error
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
        for tag, r in hm.items():
            mh = [x for x in r.get("misfit_history", []) if x and x > 0]
            if mh:
                axs[0].semilogy(range(len(mh)), mh, "o-", ms=3, label=f"{r['method']} ({r['forward']}, {r['parameterisation']})")
        axs[0].set_xlabel("iteration")
        axs[0].set_ylabel("mean data misfit (log scale)")
        axs[0].set_title("History-match convergence")
        axs[0].grid(True, which="both", alpha=0.3)
        axs[0].legend(fontsize=7)
        lab = [f"{r['method']}\n{r['forward']}" for r in hm.values()]
        pe = [(r.get("logk_rmse_vs_truth") or {}) for r in hm.values()]
        x = np.arange(len(lab))
        axs[1].bar(x - 0.2, [p.get("prior") or np.nan for p in pe], 0.4, label="prior", color="#9aa0a6")
        axs[1].bar(x + 0.2, [p.get("posterior") or np.nan for p in pe], 0.4, label="posterior", color="#2563eb")
        axs[1].set_xticks(x)
        axs[1].set_xticklabels(lab, fontsize=7)
        axs[1].set_ylabel("ln k RMSE vs truth (lower is better)")
        axs[1].set_title("Recovered permeability")
        axs[1].legend(fontsize=7)
        parts.append(_img(_fig_b64(fig), "History matching, every method: data misfit per iteration (log scale) and "
                                         "the permeability error against the truth"))
        lay = st.layout()
        d = np.array(s["d_obs"])
        nt = len(lay.times)
        for tag in hm:
            f = st.out / tag / "posterior.npz"
            if not f.exists():
                continue
            for png, cap in plot_ensembles(st, tag, out):
                parts.append(_img(base64.b64encode(png.read_bytes()).decode(), f"[{tag}] {cap}"))
            truth = st.case.field.parent / "truth_perm.npy"
            prior = st.out / "prior.npz"
            if truth.exists() and prior.exists():
                nx, ny, nz = st.dims
                tk = ps.to_m(np.load(truth)).reshape(nz, ny, nx)
                m0 = np.load(prior)["logk"].astype(float).mean(0).reshape(nz, ny, nx)
                mp = np.load(f)["logk"].astype(float).mean(0).reshape(nz, ny, nx)
                ks = [0, nz // 2, nz - 1]
                fig, axs = plt.subplots(3, len(ks), figsize=(3.2 * len(ks), 9))
                lo, hi = np.percentile(tk, [2, 98])
                for c, kk in enumerate(ks):
                    for r_, (A_, nm) in enumerate(((tk, "truth"), (m0, "prior mean"), (mp, "posterior mean"))):
                        im = axs[r_, c].imshow(A_[kk], origin="lower", cmap="viridis", vmin=lo, vmax=hi)
                        axs[r_, c].set_title(f"{nm}, layer {kk + 1}", fontsize=8)
                        axs[r_, c].axis("off")
                fig.colorbar(im, ax=axs, shrink=0.6, label="ln k (mD)")
                parts.append(_img(_fig_b64(fig), f"{tag}: ln permeability"))

    parts += optimisation_section(st, out, sheets)

    css = ("body{font-family:system-ui,sans-serif;margin:16px auto;max-width:1400px;padding:0 16px;color:#111;background:#fff}"
           "h1,h2{color:#3a6b00}table{border-collapse:collapse;font-size:12px;margin:8px 0;display:block;overflow-x:auto}"
           "td,th{border:1px solid #ccc;padding:3px 6px}th{background:#f0f6e6}img{max-width:100%}"
           "figure{margin:12px 0}figcaption{font-size:12px;color:#555}"
           "@media (prefers-color-scheme:dark){body{background:#111;color:#ddd}th{background:#243015}td,th{border-color:#444}}")
    page = f"<!doctype html><html><head><meta charset='utf-8'><title>{st.case.name} study</title><style>{css}</style></head><body>{''.join(parts)}</body></html>"
    (out / "index.html").write_text(page, encoding="utf-8")
    st.log(f"report: {out / 'index.html'} and CSVs in {out}")
    _xlsx(out / "study.xlsx", sheets, st.log)
    return out


def _xlsx(path, sheets, log):
    try:
        from openpyxl import Workbook
        from openpyxl.chart import BarChart, LineChart, Reference
        from openpyxl.formatting.rule import ColorScaleRule
    except ImportError:
        log("  (openpyxl not installed: no Excel workbook; the CSVs hold the same tables)")
        return
    wb = Workbook()
    wb.remove(wb.active)
    for name, (head, rows, chart) in sheets.items():
        ws = wb.create_sheet(name[:31])
        ws.append(list(head))
        for r in rows:
            ws.append([_num(x) for x in r])
        n = len(rows) + 1
        if chart:
            kind, col, title = chart
            ch = BarChart() if kind == "bar" else LineChart()
            ch.title = title
            ch.add_data(Reference(ws, min_col=col + 1, min_row=1, max_row=n), titles_from_data=True)
            ch.set_categories(Reference(ws, min_col=1, min_row=2, max_row=n))
            ws.add_chart(ch, "M2")
        elif name.startswith("NPV"):
            from openpyxl.utils import get_column_letter
            rng = f"B2:{get_column_letter(len(head))}{n}"
            ws.conditional_formatting.add(rng, ColorScaleRule(start_type="min", start_color="F8696B", mid_type="percentile",
                                                              mid_value=50, mid_color="FFEB84", end_type="max", end_color="63BE7B"))
    wb.save(path)
    log(f"  Excel workbook: {path}")


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return x
