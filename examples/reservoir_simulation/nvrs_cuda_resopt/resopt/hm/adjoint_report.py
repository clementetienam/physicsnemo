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

"""HTML report of an ADJOINT history match on NVRS-CUDA (deterministic, per-cell ln k, the
gradient from NVRS's discrete adjoint), while it runs or after it finishes.

Reads the study's run directory (every NVRS forward + adjoint evaluation A0001, A0002, ...
under <study>/<tag>/adjoint) and its log, and writes one self-contained page: progress, the
misfit per evaluation, ln k maps (truth, start, best so far, change, the first gradient) and
the well data of the start and the best evaluation against the observations.

    python -m resopt.hm.adjoint_report --config config/small3p.yaml \\
        --tag hm_nvrs_ADJOINT_none --log runs/study/stage7_hm_adjoint_nvrs.log
"""

from __future__ import annotations

import argparse
import base64
import io
import re
import time
from pathlib import Path

import numpy as np
from resopt import permspace as ps  # m <-> k: ln k or k / maxK

KINDS = ("WOPR", "WWPR", "WGPR", "WWCT", "WGOR")
UNITS = {"WOPR": "stb/d", "WWPR": "stb/d", "WGPR": "Mscf/d", "WWCT": "-", "WGOR": "Mscf/stb", "WBHP": "psi"}


def _read_inc(path: Path, kw: str) -> np.ndarray:
    t = Path(path).read_text()
    m = re.search(rf"^\s*{kw}\s*\n(.*?)/", t, re.S | re.M)
    v = []
    for tok in m.group(1).split():
        if "*" in tok:
            n, x = tok.split("*")
            v += [float(x)] * int(n)
        else:
            v.append(float(tok))
    return np.array(v)


def _png(fig) -> str:
    import matplotlib.pyplot as plt
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(b.getvalue()).decode()


def parse_log(log: Path) -> dict:
    """Evaluations (F, |g|, seconds), the TV header and the stage lines from the study log."""
    out = {"evals": [], "stages": [], "header": "", "done": "", "fail": []}
    if not log or not Path(log).exists():
        return out
    for ln in Path(log).read_text(errors="replace").splitlines():
        m = re.search(r"NVRS adjoint eval (\d+): F ([\d.eE+-]+) \|g\| ([\d.eE+-]+) \((\d+)s\)", ln)
        if m:
            out["evals"].append((int(m.group(1)), float(m.group(2)), float(m.group(3)), int(m.group(4))))
        elif "ADJOINT (deterministic" in ln:
            out["header"] = ln.strip()
        elif re.search(r"stage \d+: lambda|bisection \d+: lambda", ln):
            out["stages"].append(ln.strip())
        elif "discrepancy principle" in ln or "ADJOINT (NVRS):" in ln:
            out["done"] += ln.strip() + " "
        elif "failed" in ln.lower() and "NVRS adjoint run" in ln:
            out["fail"].append(ln.strip())
    return out


def build(cfg_path: str, tag: str, log: str | None, out_html: str | None = None, subdir: str = "adjoint_smooth") -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from resopt.hm import observations as obs
    from resopt.hm.nvrs_adjoint import chain_to_lnk, read_cell_gradient
    from resopt.study import Study, load_cfg

    st = Study(load_cfg(cfg_path), log=lambda *_: None)
    work = st.out / tag / subdir
    nx, ny, nz = st.dims
    lay = st.layout()
    d = np.array(st.state["d_obs"])
    h = st.c["history_matching"]
    Cd = obs.noise_variance(d, lay, {k: tuple(v) for k, v in (h.get("noise") or {}).items()})
    sd = np.sqrt(Cd)
    nt = len(lay.times)
    tt = np.tile(lay.times, len(lay.rows))
    A = tt <= st.t_assim
    prodm = A & np.concatenate([np.full(nt, q in KINDS) for q, _ in lay.rows])
    L = parse_log(Path(log) if log else None)

    # every finished evaluation: its field and its misfit from its own summary
    runs = []
    for dd in sorted(work.glob("A[0-9][0-9][0-9][0-9]")):
        o = dd / "OUTPUT"
        if not (o / "adjoint_gradient.txt").exists():
            continue
        try:
            y = obs.data(o, lay)
        except FileNotFoundError:
            continue
        r = (y - d)[prodm] / sd[prodm]
        runs.append({"name": dd.name, "dir": dd, "y": y, "F": 0.5 * float(r @ r),
                     "x": ps.to_m(_read_inc(dd / "MEMBER.INC", "PERMX"))})
    if not runs:
        raise SystemExit(f"no finished evaluation under {work}")
    start, best = runs[0], min(runs, key=lambda q: q["F"])
    truth = ps.to_m(np.load(st.case.field.parent / "truth_perm.npy").ravel())
    rm = lambda x: float(np.sqrt(np.mean((x - truth) ** 2)))  # noqa: E731
    cc = lambda x: float(np.corrcoef(x, truth)[0, 1])  # noqa: E731
    target = float(h.get("adjoint", {}).get("tau", 1.0)) * int(prodm.sum()) / 2

    # the first gradient, in ln k
    g0 = None
    try:
        F0, pairs, gT, gWI, gPV = read_cell_gradient(start["dir"] / "OUTPUT", int(np.prod(st.dims)))
        a, b = st.state["poro_fit"]
        raw = a + b * start["x"]
        phi = st.poro_of(start["x"])
        dpv = np.where((raw > 0.02) & (raw < 0.35), b / np.maximum(phi, 1e-6), 0.0)
        g0 = chain_to_lnk(ps.to_k(start["x"]), pairs, gT, gWI, gPV, 0.0) * ps.dlnk_dm(start["x"]) + gPV * dpv
    except Exception:  # noqa: BLE001 -- the report goes on without the gradient map
        pass

    imgs = {}
    # misfit per evaluation
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ev = L["evals"] or [(i + 1, q["F"], np.nan, 0) for i, q in enumerate(runs)]
    ax.semilogy([e[0] for e in ev], [e[1] for e in ev], "o-", color="#1f77b4", label="data misfit F (NVRS adjoint run)")
    ax.axhline(target, color="#2ca02c", ls="--", label=f"discrepancy target {target:.0f} (n_d / 2)")
    ax.set_xlabel("NVRS forward + adjoint evaluation")
    ax.set_ylabel("F = 1/2 sum ((y - d)/sigma)^2")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    imgs["misfit"] = _png(fig)

    # ln k maps
    layers = [0, nz // 3, 2 * nz // 3, nz - 1]
    rows = [("truth", truth, "viridis"), ("start (prior mean)", start["x"], "viridis"),
            (f"best so far ({best['name']})", best["x"], "viridis"),
            ("change: best - start", best["x"] - start["x"], "RdBu_r")]
    if g0 is not None:
        rows.append(("descent direction at the start: -dF/dln k", -g0, "RdBu_r"))
    vmin, vmax = np.percentile(np.concatenate([truth, start["x"], best["x"]]), [1, 99])
    fig, axs = plt.subplots(len(rows), len(layers), figsize=(3.0 * len(layers), 2.8 * len(rows)))
    wells = [(w[1], w[2], w[0]) for w in st.syn.WELLS]
    for i, (lab, f, cm) in enumerate(rows):
        F3 = f.reshape(nz, ny, nx)
        if cm == "RdBu_r":
            s = float(np.percentile(np.abs(f), 99.9)) or 1.0  # the updates sit in few cells (the wells)
            lo, hi = -s, s
        else:
            lo, hi = vmin, vmax
        for j, k in enumerate(layers):
            ax = axs[i, j]
            im = ax.imshow(F3[k], origin="lower", cmap=cm, vmin=lo, vmax=hi)
            for wi, wj, wn in wells:
                ax.plot(wi - 1, wj - 1, "^", color="white" if wn.startswith("P") else "red", ms=5, mec="k", mew=0.6)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(f"layer {k + 1}", fontsize=10)
            if j == 0:
                ax.set_ylabel(lab, fontsize=9)
        fig.colorbar(im, ax=axs[i, :].tolist(), shrink=0.85, pad=0.01)
    imgs["maps"] = _png(fig)

    # well data
    qrows = [(q, w) for q, w in lay.rows]
    prods = [w for w in lay.producers]
    S_truth = None
    try:
        S_truth = obs.data(Path(st.state["truth"]), lay)
    except Exception:  # noqa: BLE001
        pass
    kinds = [k for k in KINDS if any(q == k for q, _ in qrows)]
    fig, axs = plt.subplots(len(kinds), len(prods), figsize=(3.2 * len(prods), 2.3 * len(kinds)), squeeze=False)
    tA = lay.times <= st.t_assim
    for i, q in enumerate(kinds):
        for j, w in enumerate(prods):
            ax = axs[i, j]
            if (q, w) not in qrows:
                ax.axis("off")
                continue
            r = qrows.index((q, w))
            sl = slice(r * nt, (r + 1) * nt)
            ax.errorbar(lay.times, d[sl], yerr=sd[sl], fmt="o", ms=2.5, color="k", ecolor="0.6", lw=0.8,
                        label="observed (+-sigma)")
            ax.plot(lay.times[tA], start["y"][sl][tA], "-", color="#ff7f0e", label="start (prior mean)")
            ax.plot(lay.times[tA], best["y"][sl][tA], "-", color="#1f77b4", lw=1.8, label=f"best ({best['name']})")
            ax.axvspan(st.t_assim, lay.times.max(), color="0.9", zorder=-1)
            if i == 0:
                ax.set_title(w, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{q} [{UNITS[q]}]", fontsize=9)
            if i == len(kinds) - 1:
                ax.set_xlabel("days")
            ax.tick_params(labelsize=7)
    axs[0, 0].legend(fontsize=7, loc="best")
    imgs["wells"] = _png(fig)

    # per quantity misfit, start vs best
    qtab = []
    for q in kinds:
        m = prodm & np.concatenate([np.full(nt, qq == q) for qq, _ in lay.rows])
        f = lambda y: 0.5 * float((((y - d) / sd)[m]) @ (((y - d) / sd)[m]))  # noqa: E731
        qtab.append((q, int(m.sum()), f(start["y"]), f(best["y"])))

    ev_rows = "".join(f"<tr><td>{e[0]}</td><td>{e[1]:.6g}</td><td>{e[2]:.4g}</td><td>{e[3]}</td></tr>" for e in L["evals"])
    st_rows = "".join(f"<li><code>{s}</code></li>" for s in L["stages"]) or "<li>stage 1 still running</li>"
    q_rows = "".join(f"<tr><td>{q}</td><td>{n}</td><td>{a:.5g}</td><td>{b:.5g}</td><td>{(1 - b / a) * 100:.1f} %</td></tr>"
                     for q, n, a, b in qtab if a > 0)
    status = (f"Finished. {L['done']}" if L["done"] else
              f"Running: {len(L['evals'])} NVRS forward + adjoint evaluations so far "
              f"({sum(e[3] for e in L['evals']) / 60:.0f} min of NVRS).")
    fails = "".join(f"<li>{f}</li>" for f in L["fail"])
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>NVRS Adjoint History Match</title>
<style>
:root{{--bg:#fff;--fg:#1c1c1c;--mute:#666;--line:#ddd;--hi:#e8f5e9;--card:#f6f7f8}}
@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]){{--bg:#16181a;--fg:#e6e6e6;--mute:#9a9a9a;--line:#333;--hi:#1d3323;--card:#202326}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1400px;padding:16px}}
h1{{font-size:1.6em;margin:.2em 0}} h2{{margin-top:1.6em;border-bottom:1px solid var(--line);padding-bottom:.2em}}
.mute{{color:var(--mute)}} code{{font-size:12px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:12px 0}}
.kpi{{background:var(--card);border-radius:8px;padding:10px 12px}} .kpi b{{display:block;font-size:1.5em}}
table{{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px}}
th,td{{border-bottom:1px solid var(--line);padding:5px 10px;text-align:right}} th:first-child,td:first-child{{text-align:left}}
.wrap{{overflow-x:auto}} img{{max-width:100%;height:auto;background:#fff;border-radius:6px}}
</style></head><body>
<h1>ADJOINT history matching on NVRS-CUDA: SMALL3P</h1>
<p class="mute">Deterministic: one estimate of ln k in each of the {nx * ny * nz:,} cells (no latent space, no ensemble),
min J + &lambda; TV(ln k) by L-BFGS-B. J = &frac12; &Sigma; ((y &minus; d)/&sigma;)&sup2; over {int(prodm.sum())} producer data
(WOPR WWPR WGPR WWCT WGOR, P1-P4, t &le; {st.t_assim:g} d); its gradient from NVRS's discrete adjoint (one forward + one
backward run per evaluation, checked against finite differences of full runs to ~1 %). Injector WBHP is not in J.
&lambda; by Morozov's discrepancy principle: stop at J &le; n_d/2. Generated {time.strftime('%Y-%m-%d %H:%M')}.</p>
<p><b>{status}</b></p>{f'<ul>{fails}</ul>' if fails else ''}
<div class="kpis">
<div class="kpi">data misfit F, start<b>{start['F']:.5g}</b></div>
<div class="kpi">best so far ({best['name']})<b>{best['F']:.5g}</b></div>
<div class="kpi">target (n_d/2)<b>{target:.0f}</b></div>
<div class="kpi">ln k RMSE to truth<b>{rm(start['x']):.3f} &rarr; {rm(best['x']):.3f}</b></div>
<div class="kpi">correlation with truth<b>{cc(start['x']):.3f} &rarr; {cc(best['x']):.3f}</b></div>
</div>
<p class="mute">{L['header']}</p>
<ul>{st_rows}</ul>
<h2>Misfit per evaluation</h2>
<img alt="data misfit per NVRS evaluation" src="data:image/png;base64,{imgs['misfit']}">
<h2>Permeability: ln k</h2>
<p class="mute">Four layers. Rows: the truth, the start (prior mean), the best evaluation so far, the change, and the descent
direction from the first adjoint run. White triangles producers, red the injector.</p>
<img alt="ln k maps" src="data:image/png;base64,{imgs['maps']}">
<h2>Well data</h2>
<p class="mute">The adjoint runs stop at day {st.t_assim:g} (the assimilated window); the grey band is the history held back
for the forecast check, scored after the match from a full NVRS run of the result.</p>
<img alt="well data fits" src="data:image/png;base64,{imgs['wells']}">
<h2>Misfit by quantity</h2>
<div class="wrap"><table><thead><tr><th>Quantity</th><th>Data</th><th>F start</th><th>F best</th><th>Reduction</th></tr></thead>
<tbody>{q_rows}</tbody></table></div>
<h2>Evaluations</h2>
<div class="wrap"><table><thead><tr><th>Eval</th><th>F</th><th>|grad|</th><th>Seconds</th></tr></thead>
<tbody>{ev_rows}</tbody></table></div>
</body></html>"""
    p = Path(out_html) if out_html else st.out / tag / f"{subdir}_report.html"
    tmp = p.with_suffix(".html.tmp")
    tmp.write_text(html, encoding="utf-8")
    import os
    os.replace(tmp, p)
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/small3p.yaml")
    ap.add_argument("--tag", default="hm_nvrs_ADJOINT_none")
    ap.add_argument("--log", default="runs/study/stage7_hm_adjoint_nvrs.log")
    ap.add_argument("--out", default=None)
    ap.add_argument("--subdir", default="adjoint_smooth", help="adjoint_smooth (smoothed gradient) or adjoint (bare)")
    a = ap.parse_args(argv)
    print(build(a.config, a.tag, a.log, a.out, a.subdir))


if __name__ == "__main__":
    main()
