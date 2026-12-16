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
"""Compare the NVRS-CUDA adjoint match with the aREKI matches, all simulated by NVRS-CUDA (2026-12-16).

Models, each one NVRS-CUDA run over all 247 report steps:
  * adjoint      the best model of runs/norne_wf/adjoint_hm.py (newest folder);
  * start        its starting model (prior mean);
  * aREKI best   the champion of the HM competition (COMPETITION/NVRS/aREKI);
  * aREKI mean   the mean model (COMPETITION/NVRS/aREKI_mean).
Truth: the NVRS-CUDA run of the true Norne model.  One page, report.html, in the adjoint run's
folder: R2 and RMSE per quantity (assimilation and forecast), and WOPR, WWPR, WGPR of every
producer through time.

    python runs/norne_wf/adjoint_hm_compare.py [--folder runs/norne_wf/adjoint_hm/<stamp>]
"""
import argparse
import base64
import io
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import adjoint_hm as H  # noqa: E402

QS = ("WOPR", "WWPR", "WGPR")
UNIT = {"WOPR": "sm3/day", "WWPR": "sm3/day", "WGPR": "sm3/day"}
COL = {"prior mean": "#7f7f7f", "aREKI best": "#2ca02c", "prior + adjoint": "#1f77b4", "champion + adjoint": "#ff7f0e",
       "prior + PCA adjoint": "#9467bd", "champion + PCA adjoint": "#8c564b",
       "aREKI mean": "#bcbd22", "prior + DCT adjoint": "#17becf", "champion + DCT adjoint": "#e377c2", "aREKI mean + DCT adjoint": "#000000",
       "aREKI mean + PCA adjoint": "#7f3f00"}


def summary(run_dir, names):
    here = os.getcwd()
    os.chdir(run_dir)
    vec = H.EclBinaryParser("FULLNORNE").read_vectors()
    os.chdir(here)
    t = vec["TIME"]
    t = np.asarray(t.iloc[H.find_first_numeric_row(t):].to_numpy(float)).ravel()
    out = {}
    for q in QS:
        out[q] = H.well_table(vec, q, names)
    return t, out


def r2(y, d):
    y, d = np.ravel(y), np.ravel(d)
    ss = np.sum((d - d.mean()) ** 2)
    return float(1 - np.sum((y - d) ** 2) / ss) if ss > 0 else float("nan")


def png(fig):
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=90, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(b.getvalue()).decode()


def bars(ax, labels, vals, title, fmt):
    x = np.arange(len(labels))
    b = ax.bar(x, vals, color=[COL[m] for m in labels])
    for r_, v in zip(b, vals):
        ax.text(r_.get_x() + r_.get_width() / 2, r_.get_height(), fmt.format(v), ha="center", va="bottom", fontsize=8)
    # ax.set_xticks(x, [m.replace(" (", "\n(") for m in labels], fontsize=7)
    # (2026-12-16, user: labels overlapped) one wrapped label per bar, turned 35 degrees
    import textwrap
    ax.set_xticks(x, ["\n".join(textwrap.wrap(m, 14)) for m in labels], fontsize=7, rotation=35, ha="right",
                  rotation_mode="anchor")
    ax.set_title(title, fontsize=9)


def newest(start, param="cells"):
    """the newest finished adjoint match from this start (start.txt) and parameterisation (param.txt, cells if absent)"""
    def par(d):
        return (d / "param.txt").read_text().strip() if (d / "param.txt").exists() else "cells"
    c = [p.parent for p in (R / "runs/norne_wf/adjoint_hm").glob("2*/adjoint_hm_best.npz")
         if (p.parent / "start.txt").exists() and (p.parent / "start.txt").read_text().strip() == start
         and par(p.parent) == param]
    return sorted(c)[-1] if c else None


def full3d(case, v):
    a = np.full(H.NX * H.NY * H.NZ, np.nan)
    a[case.act] = v
    return a.reshape(H.NZ, H.NY, H.NX).transpose(2, 1, 0)   # (nx, ny, nz)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="", help="folder for report.html (default: the newest adjoint match)")
    ap.add_argument("--assim", type=int, default=200)
    ap.add_argument("--gpu", default="1")
    a = ap.parse_args()
    fp, fc = newest("prior"), newest("champion")
    # (2026-12-16) the PCA (reduced-space) matches beside the per-cell ones
    RUNS = [("prior + adjoint", fp), ("champion + adjoint", fc),
            ("prior + PCA adjoint", newest("prior", "pca")), ("champion + PCA adjoint", newest("champion", "pca")),
            ("prior + DCT adjoint", newest("prior", "dct")), ("champion + DCT adjoint", newest("champion", "dct")),
            ("aREKI mean + PCA adjoint", newest("mean", "pca")), ("aREKI mean + DCT adjoint", newest("mean", "dct"))]
    have = [fd for _, fd in RUNS if fd is not None]
    if not have:
        print("no finished adjoint match yet")
        return 0
    fp = fp or have[0]
    folder = Path(a.out) if a.out else have[-1]
    case = H.Case(folder, 247, a.gpu, "deck")
    names = case.producers
    tend = float(case.t[-1])
    na = case.na
    wobs = folder / "obs.wobs"
    if not wobs.exists():
        case.write_wellobs(wobs, (1, 1, 1, 1, 1))  # forward runs only: the file is not read

    def run_full(where, tag, k, p, f):
        d = where / tag / "out"
        if not (d / "FULLNORNE.UNSMRY").exists():
            print(f"NVRS-CUDA run of {where.name}/{tag}, {tend:.0f} days ...", flush=True)
            d, _, dt = case.run(tag, k, p, f, wobs, adjoint=False, tend=tend) if where == folder else \
                H.Case.run(case_at(where), tag, k, p, f, wobs, adjoint=False, tend=tend)
            print(f"  {dt:.0f} s", flush=True)
        return d

    def case_at(where):
        c = H.Case.__new__(H.Case)
        c.__dict__.update(case.__dict__)
        c.work = where
        return c

    # rock of every model: (k mD, phi, fault multipliers) on the active cells
    rock, models = {}, {}
    any_best = np.load(fp / "adjoint_hm_best.npz")
    x0 = any_best["x0"]
    rock["prior mean"] = (x0[:na] * case.maxK, x0[na:2 * na], np.exp(x0[2 * na:]))
    models["prior mean"] = run_full(fp, "prior_full", *rock["prior mean"])
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import hm_to_deck
    kc, pc, fcm, _ = hm_to_deck.load_model("BEST", None)  # 12-16: the best member (its NVRS run below); CHAMPION may be the mean
    kc, pc = (np.asarray(v, float).reshape(-1, order="F") for v in (kc, pc))
    kc = kc * case.maxK if kc.max() <= 1.0 + 1e-6 else kc
    rock["aREKI best"] = (kc[case.act], pc[case.act], np.ravel(fcm))
    models["aREKI best"] = R / "surrogate/RESULTS/HM_RESULTS/COMPETITION/NVRS/aREKI"
    # (2026-12-16) the aREKI mean as a baseline, its own NVRS-CUDA run
    km, pm, fm, _ = hm_to_deck.load_model("MEAN", None)
    km, pm = (np.asarray(v, float).reshape(-1, order="F") for v in (km, pm))
    km = km * case.maxK if km.max() <= 1.0 + 1e-6 else km
    rock["aREKI mean"] = (km[case.act], pm[case.act], np.ravel(fm))
    models["aREKI mean"] = run_full(fp, "areki_mean_full", *rock["aREKI mean"])
    for lab, fd in RUNS:
        if fd is None:
            continue
        b = np.load(fd / "adjoint_hm_best.npz")
        rock[lab] = (b["PERM"][case.act], b["PORO"][case.act], b["FAULT"])
        models[lab] = run_full(fd, "adjoint_full", *rock[lab])
    t, truth = summary(R / "surrogate/TRUE_MODEL_NVRS", names)
    sims = {m: summary(d, names)[1] for m, d in models.items()}
    n = min([len(t)] + [s["WOPR"].shape[0] for s in sims.values()])
    ia = slice(0, min(a.assim, n))
    ifc = slice(min(a.assim, n), n)
    rows, met = [], {}
    for m, s in sims.items():
        met[m] = {}
        for q in QS:
            for win, sl in (("assim", ia), ("forecast", ifc)):
                y, d = s[q][sl], truth[q][sl]
                met[m][(q, win)] = (r2(y, d), float(np.sqrt(np.mean((y - d) ** 2))))
        for win, sl in (("assim", ia), ("forecast", ifc)):
            # pooled: every quantity scaled by its truth spread, then one R2
            ys = np.concatenate([s[q][sl].ravel() / (truth[q][ia].std() or 1) for q in QS])
            ds = np.concatenate([truth[q][sl].ravel() / (truth[q][ia].std() or 1) for q in QS])
            met[m][("pooled", win)] = (r2(ys, ds), float(np.sqrt(np.mean((ys - ds) ** 2))))
    labels = list(models)
    figs = []
    for win in ("assim", "forecast"):
        # fig, axs = plt.subplots(2, 4, figsize=(15, 6))
        fig, axs = plt.subplots(2, 4, figsize=(16, 8.5), layout="constrained")
        for c, q in enumerate(QS + ("pooled",)):
            bars(axs[0, c], labels, [met[m][(q, win)][0] for m in labels], f"{q} R2 ({'history' if win == 'assim' else 'forecast'})", "{:.3f}")
            bars(axs[1, c], labels, [met[m][(q, win)][1] for m in labels],
                 f"{q} RMSE" + (f" ({UNIT[q]})" if q in UNIT else " (scaled)"), "{:.3g}")
        # fig.tight_layout()  (constrained layout above)
        figs.append((win, png(fig)))
    wells = []
    for q in QS:
        fig, axs = plt.subplots(4, 6, figsize=(18, 10))
        for iw, w in enumerate(names):
            ax = axs.flat[iw]
            for m in labels:
                ax.plot(t[:n], sims[m][q][:n, iw], color=COL[m], lw=1.1, label=m)
            ax.plot(t[:n], truth[q][:n, iw], color="red", lw=0.6)
            ax.plot(t[:n], truth[q][:n, iw], "o", color="red", ms=1.6, label="true data")
            ax.axvline(t[ia.stop - 1], color="k", ls="--", lw=0.8)
            ax.set_title(w, fontsize=8)
            ax.tick_params(labelsize=6)
        for ax in axs.flat[len(names):]:
            ax.axis("off")
        axs.flat[0].legend(fontsize=6, loc="upper right")
        fig.suptitle(f"{q} ({UNIT[q]}), NVRS-CUDA runs; dashed line: end of the assimilated history (step {ia.stop})", fontsize=10)
        fig.tight_layout()
        wells.append((q, png(fig)))
    hrows = ""
    for lab, fd in RUNS:
        if fd is None or not (fd / "history.json").exists():
            continue
        for h in json.load(open(fd / "history.json")):
            hrows += (f"<tr><td>{lab}</td><td>{h['tag']}</td><td>{h.get('F', float('nan')):.6g}</td>"
                      f"<td>{h.get('reg', float('nan')):.5g}</td><td>{h['J']:.6g}</td><td>{h.get('time', 0):.0f}</td></tr>")
    # rock fields against the true model: 3-D corner-point panels (jet), shared colour range
    sys.path.insert(0, str(Path(__file__).resolve().parent / "viz"))
    import norne3d
    tk = case._read_prop(case.sd / "permx.dat", "PERMX")[case.act]
    tp = case._read_prop(case.sd / "porosity.dat", "PORO")[case.act]
    frows, fimg = "", []
    for m, (k, p_, f) in rock.items():
        lk, lt = np.log10(np.maximum(k, 1e-3)), np.log10(np.maximum(tk, 1e-3))
        frows += (f"<tr><td>{m}</td><td>{np.sqrt(np.mean((lk - lt) ** 2)):.3f}</td><td><b>{np.corrcoef(lk, lt)[0, 1]:.3f}</b></td>"
                  f"<td>{np.sqrt(np.mean((p_ - tp) ** 2)):.4f}</td><td><b>{np.corrcoef(p_, tp)[0, 1]:.3f}</b></td></tr>")
    for name, true_v, idx, tr, unit in (("permeability", tk, 0, lambda v: v, "mD"),
                                        ("porosity", tp, 1, lambda v: v, "porosity")):
        fields = [("true model", "jet", full3d(case, tr(true_v)))] + \
                 [(m, "jet", full3d(case, tr(rock[m][idx]))) for m in rock]
        pth = folder / f"field_{name}.png"
        norne3d.rock_grid(str(pth), f"{'PERM (mD)' if idx == 0 else 'PORO (porosity)'}: prior mean, true, champion and the adjoint matches",
                          fields, ncols=3, unit=unit)
        fimg.append((name, base64.b64encode(pth.read_bytes()).decode()))
        pth.unlink()
    trows = ""
    for m in labels:
        cells = "".join(f"<td><b>{met[m][(q, w)][0]:.3f}</b> / {met[m][(q, w)][1]:.3g}</td>" for w in ("assim", "forecast") for q in QS + ("pooled",))
        trows += f"<tr><td>{m}</td>{cells}</tr>"
    head = "".join(f"<th>{q} {'history' if w == 'assim' else 'forecast'}</th>" for w in ("assim", "forecast") for q in QS + ("pooled",))
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Adjoint HM vs champion</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;margin:16px;color:#222}}table{{border-collapse:collapse;font-size:12px}}
td,th{{border:1px solid #ccc;padding:3px 7px;text-align:right}}td:first-child,th:first-child{{text-align:left}}img{{max-width:100%}}h2{{font-size:16px;margin-top:22px}}</style></head><body>
<h1 style="font-size:19px">Norne history matching: prior, champion, and the NVRS-CUDA adjoint matches from each</h1>
<p>Every curve is an NVRS-CUDA run over all {n} report steps. The adjoint matches estimate permeability (k/maxK) and porosity in {na} cells and {len(case.fnames)} fault multipliers by gradient descent on NVRS-CUDA adjoint gradients (residual-normalised step, Armijo and strong Wolfe tests, forward-only retries), at most 10 iterations and 30 minutes each, on the data aREKI uses (values at or below 1e-4 dropped, variance 0.25 x the datum scaled into [1, 10)): one from the prior mean, one from the champion of the HM competition (aREKI best, matched with the surrogate inside its loop). Both keep the same prior term, centred on the prior mean. The champion's saved model has 8,719 active cells at 0 mD, spread over every layer (its own NVRS-CUDA run uses them so); the adjoint matches use aREKI's bounds (k from minK to maxK, 1e-3 mD standing for 0; porosity 0.05 to 0.5), so those cells start at 1e-3 mD. Permeability is drawn in mD on a linear scale, as on the History matching tab. The prior is the 109 labelled members other than member 0, which is the true model. The PCA adjoint matches use the same runs and gradients, but update only the coefficients of the prior ensemble's principal components (k/maxK and porosity jointly, 99 % of the prior variance, about 104 numbers) and the 53 fault multipliers, by L-BFGS with a trust radius in prior standard deviations, so every step changes the whole field the way the prior members vary. Truth: the NVRS-CUDA run of the true model (red). History: steps 1 to {ia.stop}; forecast: steps {ia.stop + 1} to {n}.</p>
<h2>R2 (bold) and RMSE</h2><table><tr><th>model</th>{head}</tr>{trows}</table>
<h2>History (assimilated steps)</h2><img src="data:image/png;base64,{figs[0][1]}">
<h2>Forecast</h2><img src="data:image/png;base64,{figs[1][1]}">
{''.join(f'<h2>{q} per producer</h2><img src="data:image/png;base64,{b}">' for q, b in wells)}
<h2>Rock against the true model</h2><table><tr><th>model</th><th>RMSE log10 k</th><th>correlation log10 k</th><th>RMSE porosity</th><th>correlation porosity</th></tr>{frows}</table>
{''.join(f'<h2>{nm.capitalize()} field</h2><img src="data:image/png;base64,{b}">' for nm, b in fimg)}
<h2>Adjoint iterations</h2><table><tr><th>match</th><th>run</th><th>data misfit</th><th>prior term</th><th>J</th><th>s</th></tr>{hrows}</table>
</body></html>"""
    (folder / "report.html").write_text(html, encoding="utf-8", newline="\n")
    json.dump({m: {f"{q}_{w}": v for (q, w), v in d.items()} for m, d in met.items()}, open(folder / "compare.json", "w"), indent=1)
    print(f"written {folder / 'report.html'}")
    for m in labels:
        print(f"  {m:24s} pooled R2 history {met[m][('pooled', 'assim')][0]:.3f}  forecast {met[m][('pooled', 'forecast')][0]:.3f}")


if __name__ == "__main__":
    main()
