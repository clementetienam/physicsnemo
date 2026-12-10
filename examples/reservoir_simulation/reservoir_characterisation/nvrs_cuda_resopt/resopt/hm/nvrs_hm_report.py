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

"""History-matching report over every run of a study (``<study>/hm_*``): a ranked table, the
misfit histories, ln k and porosity maps (truth, prior mean, each posterior), Norne's production
plots (initial and history-matched ensembles against the truth) and links to every file of every
run (results, ensembles, histories, logs, earlier HTML reports).  Runs still in progress are
listed.  Writes <study>/hm_report/index.html with the figures embedded and saved as PNG.

    python -m resopt.hm.nvrs_hm_report config/small3p.yaml
"""

from __future__ import annotations

import html
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from resopt import permspace as ps  # m <-> k: ln k or k / maxK

from resopt.study_report import _f, _fig_b64, _img, _table, optimisation_section, plot_ensembles

CSS = """body{font-family:Helvetica,Arial,sans-serif;margin:24px;max-width:1500px;color:#222}
h1{font-size:24px}h2{font-size:19px;margin-top:34px;border-bottom:1px solid #ccc}h3{font-size:15px}
table{border-collapse:collapse;font-size:12px;margin:8px 0}th,td{border:1px solid #bbb;padding:3px 7px;text-align:right}
th{background:#eee}td:first-child,th:first-child{text-align:left}tr.best td{background:#e6f4e6;font-weight:bold}
figure{margin:10px 0}figure img{max-width:100%}figcaption{font-size:12px;color:#555}
ul.files{font-size:12px;columns:2}code{font-size:12px}.note{font-size:13px;color:#444}"""


def _rel(p: Path, base: Path) -> str:
    return Path(os.path.relpath(p, base)).as_posix()


def _short(tag):
    """A column title that fits a 2.3-inch panel: the method of a run tag on line 1, the rest on
    line 2 (hm_surrogate_ELS-IES_level_set_tuned -> ELS-IES / level set tuned)."""
    t = str(tag).replace("hm_", "")
    for f in ("surrogate_", "nvrs_"):
        if t.startswith(f):
            t = t[len(f):]
    meth, _, rest = t.partition("_")
    return f"{meth}\n{rest.replace('_', ' ')}" if rest else meth


def _family(tag):
    """Runs that differ only in the assimilation method share a family (one overview figure)."""
    import re
    t = re.sub(r"(aREKI|EKI|ESMDA|EnKF|EnRML|IES2|IES|TORCH)", "*", str(tag).replace("hm_", ""), count=1)
    return t


def _best_idx(st, x, h):
    """The member with the lowest assimilated-window misfit (older runs did not store it)."""
    from resopt.hm import observations as obs
    z = np.load(x["dir"] / "posterior.npz")
    if "best_idx" in z.files:
        return int(z["best_idx"])
    lay = st.layout()
    d = np.array(st.state["d_obs"], float)
    G = np.asarray(z["G"], float)[:len(x["K"])]
    if G.shape[1] != d.size:
        keep = np.concatenate([np.full(len(lay.times), q in obs.PRODUCER_QUANTITIES) for q, _ in lay.rows])
        lay, d = obs.rate_rows(lay), d[keep]
    Cd = obs.noise_variance(d, lay, {k: tuple(v) for k, v in (h.get("noise") or {}).items()}, h.get("data_scaling"))
    A = np.tile(lay.times, len(lay.rows)) <= st.t_assim
    return int(np.argmin(np.sum((G[:, A] - d[A]) ** 2 / Cd[A], axis=1)))


def _maps(fields, titles, dims, layers, cmap, vmin, vmax, label):
    import matplotlib.pyplot as plt
    nx, ny, nz = dims
    fig, axs = plt.subplots(len(layers), len(fields), figsize=(2.3 * len(fields), 2.3 * len(layers) + 0.6),
                            squeeze=False)
    for c, (F, t) in enumerate(zip(fields, titles)):
        V = np.asarray(F, float).reshape(nz, ny, nx)
        for r, k in enumerate(layers):
            ax = axs[r, c]
            im = ax.imshow(V[k], origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(_short(t), fontsize=8)
            if c == 0:
                ax.set_ylabel(f"layer {k + 1}", fontsize=8)
    fig.colorbar(im, ax=axs, shrink=0.6, label=label)
    return fig


def _field_rows(nv, su, times, layers, label, cmap, dcmap, vmin, vmax):
    """Rows = (time, layer); columns = NVRS-CUDA, surrogate, surrogate - NVRS.  nv, su: (T, Z, X, Y).
    vmin = vmax = None: a colour range per row (pressure: it falls ~1400 psi in the first report
    step and then moves by tens of psi, so one range over all times hides every later map)."""
    import matplotlib.pyplot as plt
    rows = [(i, t, k) for i, t in times for k in layers]
    per_row = vmin is None and vmax is None
    fig, axs = plt.subplots(len(rows), 3, figsize=(8.4 if not per_row else 9.6, 2.5 * len(rows) + 0.5),
                            squeeze=False)
    dmax = max(float(np.nanmax(np.abs(su[[i for i, _ in times]] - nv[[i for i, _ in times]]))), 1e-9)
    for r, (i, t, k) in enumerate(rows):
        lo_r, hi_r, dm_r = vmin, vmax, dmax
        if per_row:
            ab = np.concatenate([nv[i, k][np.isfinite(nv[i, k])], su[i, k][np.isfinite(su[i, k])]])
            lo_r, hi_r = float(np.percentile(ab, 1)), float(np.percentile(ab, 99))
            hi_r = max(hi_r, lo_r + 1e-6)
            dm_r = max(float(np.nanmax(np.abs(su[i, k] - nv[i, k]))), 1e-9)
        for c, (V, ttl, cm, lo, hi) in enumerate([(nv[i, k], "NVRS-CUDA", cmap, lo_r, hi_r),
                                                   (su[i, k], "surrogate", cmap, lo_r, hi_r),
                                                   (su[i, k] - nv[i, k], "surrogate - NVRS", dcmap, -dm_r, dm_r)]):
            ax = axs[r, c]
            im = ax.imshow(V.T, origin="lower", cmap=cm, vmin=lo, vmax=hi)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(ttl, fontsize=9)
            if c == 0:
                ax.set_ylabel(f"t = {t:.0f} d, layer {k + 1}", fontsize=8)
            if per_row and c != 0:
                fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
            elif not per_row and r == len(rows) - 1:
                fig.colorbar(im, ax=axs[:, c], shrink=0.5, location="bottom", pad=0.02,
                             label=label if c < 2 else f"{label} difference")
    return fig


def _box3d(ax, V, cmap, norm, wells, title, ex=2.5):
    """A (Z, Y, X) field on the outer faces of the grid (top layer, front j = 0 and side i = nx - 1
    sections), vertical exaggeration ex, wells as black sticks out of the top (Norne's
    Plot_PhysicsNeMo view, drawn as faces so a frame renders in seconds)."""
    from matplotlib import cm
    nz, ny, nx = V.shape
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    X, Y = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1))
    ax.plot_surface(X, Y, np.full(X.shape, nz * ex), facecolors=sm.to_rgba(V[0]), shade=False,
                    rstride=1, cstride=1, linewidth=0)
    Xf, Zf = np.meshgrid(np.arange(nx + 1), (nz - np.arange(nz + 1)) * ex)
    ax.plot_surface(Xf, np.zeros(Xf.shape), Zf, facecolors=sm.to_rgba(V[:, 0, :]), shade=False,
                    rstride=1, cstride=1, linewidth=0)
    Yf, Zs = np.meshgrid(np.arange(ny + 1), (nz - np.arange(nz + 1)) * ex)
    ax.plot_surface(np.full(Yf.shape, float(nx)), Yf, Zs, facecolors=sm.to_rgba(V[:, :, nx - 1]), shade=False,
                    rstride=1, cstride=1, linewidth=0)
    for name, i, j in wells:
        ax.plot([i + 0.5, i + 0.5], [j + 0.5, j + 0.5], [0, nz * ex + 8], color="k", lw=1.8)
        ax.text(i + 0.5, j + 0.5, nz * ex + 9, name, fontsize=7, weight="bold")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.view_init(elev=28, azim=-58)
    ax.set_box_aspect((nx, ny, nz * ex))
    sm.set_array(V.ravel())
    return sm


def evolution_gif(nv, su, act, times, wells, path, dpi=60):
    """Norne's Evolution.gif: one frame per report time, rows pressure, Sw, So, Sg, columns NVRS,
    surrogate and surrogate - NVRS, in 3-D with the wells sticking out.  nv, su (T, 3, Z, X, Y)
    physical (pressure psia), act (Z, X, Y) active cells; wells [(name, i, j)]."""
    import io as _io

    import matplotlib.pyplot as plt
    from matplotlib import colors
    from PIL import Image

    def q(A, k):  # (T, Z, X, Y) of quantity k: pressure, Sw, So, Sg
        if k == 2:
            return 1.0 - A[:, 1] - A[:, 2]
        return A[:, {0: 0, 1: 1, 3: 2}[k]]
    labs = [("pressure (psia)", "jet"), ("Sw", "jet"), ("So", "jet"), ("Sg", "jet")]
    frames = []
    for k_t, (it, tt) in enumerate(times):
        fig = plt.figure(figsize=(14, 16))
        for r, (lab, cmap) in enumerate(labs):
            a, b = q(nv, r), q(su, r)
            aa = a[1:][:, act]
            lo, hi = float(np.percentile(aa, 1)), float(np.percentile(aa, 99))
            if r > 0:
                lo, hi = 0.0, max(hi, 1e-3)
            d = b - a
            dm = float(max(np.percentile(np.abs(d[1:][:, act]), 99), 1e-6))
            if r == 0:  # pressure: this frame's own range (it drops ~1400 psi in the first step)
                ab = np.concatenate([a[it][act], b[it][act]])
                lo, hi = float(np.percentile(ab, 1)), float(np.percentile(ab, 99))
                hi = max(hi, lo + 1e-6)
                dm = float(max(np.percentile(np.abs(d[it][act]), 99), 1e-6))
            for c, (V, title, cm_, nm) in enumerate((
                    (a[it], f"{lab} NVRS-CUDA", cmap, colors.Normalize(lo, hi)),
                    (b[it], f"{lab} surrogate", cmap, colors.Normalize(lo, hi)),
                    (d[it], f"{lab} surrogate - NVRS", "jet", colors.Normalize(-dm, dm)))):
                ax = fig.add_subplot(4, 3, 3 * r + c + 1, projection="3d")
                W = np.where(act, V, np.nan).transpose(0, 2, 1)        # (Z, Y, X)
                W = np.nan_to_num(W, nan=float(nm.vmin))
                sm = _box3d(ax, W, cm_, nm, wells, title)
                fig.colorbar(sm, ax=ax, shrink=0.5, pad=0.0)
        fig.suptitle(f"Timestep -- {tt:g} days", fontsize=15)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        buf = _io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi)
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
    frames[0].save(path, format="GIF", append_images=frames[1:], save_all=True, duration=600, loop=0)
    return path


def surrogate_vs_nvrs(st, out, n_times=3):
    """Pressure, Sw and Sg maps: NVRS-CUDA (column 1), the trained surrogate rolled out from the
    same rock and controls (column 2) and the difference (column 3), for one validation run (the
    surrogate never trained on it) and one training run of the prior."""
    import torch
    from resopt.generic_ar.dataset import load_run
    from resopt.generic_ar.infer import load, rollout
    from resopt.hm.param import _device
    model = st.surrogate_path()
    if not model.exists():
        return ["<h2>Surrogate vs NVRS-CUDA: pressure and saturation</h2><p class=note>No trained surrogate yet.</p>"]
    dev = torch.device(str(_device()))
    net, head, s, dt_max = load(model, dev)
    ck = torch.load(model, map_location="cpu", weights_only=False)
    best_ep = ck.get("best_epoch", "?")
    del ck
    outs = [Path(o) for o in st.state["prior_outputs"] if o]
    nval = max(1, int(round(0.15 * len(outs))))  # train.py --val-frac 0.15: the last runs validate
    picks = [(outs[-1], "validation run (not trained on)"), (outs[0], "training run")]
    nz = st.dims[2]
    layers = sorted({0, nz - 1})
    parts = ["<h2>Surrogate vs NVRS-CUDA: pressure and saturation</h2>",
             f"<p class=note>Surrogate <code>{html.escape(str(model))}</code>, best model of epoch {best_ep} "
             f"(split networks: one FNO for pressure, one for Sw and Sg; rolled out autoregressively from t = 0 "
             f"over the NVRS report times). Column 1 NVRS-CUDA, column 2 surrogate, column 3 surrogate &minus; NVRS. "
             f"Validation runs are the last {nval} of the {len(outs)} prior runs.</p>"]
    tab = []
    for run_dir, what in picks:
        run = load_run(run_dir, run_dir.parent / "FIELD.DATA")
        S, _ = rollout(net, head, s, dt_max, run, run.t, dev)
        nv = np.asarray(run.state, float)
        S = np.asarray(S, float)
        act = run.static[-1] > 0
        idx = np.unique(np.linspace(1, len(run.t) - 1, n_times).round().astype(int))
        times = [(int(i), float(run.t[i])) for i in idx]
        name = run_dir.parent.name
        parts.append(f"<h3>{html.escape(name)}: {what}</h3>")
        try:  # Norne's Evolution.gif: every report time, 3-D, wells sticking out
            wl = [(w_, int(c_[0][1]), int(c_[0][2])) for w_, c_ in run.wells]
            gp = evolution_gif(nv, S, act, [(i_, float(run.t[i_])) for i_ in range(1, len(run.t))], wl,
                               out / f"evolution_{name}.gif")
            parts.append(f'<figure><img src="{gp.name}"/><figcaption>{html.escape(name)} ({what}): every report '
                         "time; rows pressure, Sw, So, Sg; columns NVRS-CUDA, surrogate, surrogate - NVRS; "
                         "wells as sticks</figcaption></figure>")
        except Exception as e:  # noqa: BLE001
            parts.append(f"<p class=note>evolution GIF failed: {html.escape(repr(e))}</p>")
        for q, (lab, cm, lo, hi) in enumerate([("pressure (psia)", "jet", None, None),
                                               ("Sw", "jet", 0.0, 1.0), ("Sg", "jet", 0.0, None)]):
            a_, b_ = nv[:, q], S[:, q]
            if q > 0 and hi is None:
                hi = float(max(np.percentile(a_[1:][:, act], 99), 1e-3))
            fig = _field_rows(np.where(act, a_, np.nan), np.where(act, b_, np.nan), times, layers, lab, cm,
                              "jet", lo, hi)
            parts.append(_img(_fig_b64(fig), f"{name} ({what}): {lab}"))
            import matplotlib.pyplot as plt
            plt.close(fig)
            e = b_[1:][:, act] - a_[1:][:, act]
            tab.append([name, what, lab.split(" ")[0], _f(float(np.sqrt(np.mean(e ** 2))), 4),
                        _f(float(np.max(np.abs(e))), 4),
                        _f(float(np.sqrt(np.mean(e[-1] ** 2))), 4)])
    parts.insert(2, _table(["run", "", "quantity", "RMSE (all times)", "max |error|", "RMSE (last time)"], tab))
    return parts


def well_rate_match(st, out, n_runs=4):
    """Oil, water, gas rate and BHP per well: NVRS-CUDA (the truth for the run) against the
    surrogate's learned well models (1D FNO, LSTM and CCR), each fed by the surrogate's own
    rolled-out states, on the last n_runs prior runs
    (validation runs, never trained on)."""
    import matplotlib.pyplot as plt
    import torch
    from resopt.generic_ar.dataset import load_run
    from resopt.generic_ar.infer import load, rollout
    from resopt.generic_ar.model import build_head
    from resopt.hm.param import _device
    title = "<h2>Surrogate well models vs NVRS-CUDA: well rates and BHP</h2>"
    model = st.surrogate_path()
    if not model.exists():
        return [title + "<p class=note>No trained surrogate yet.</p>"]
    dev = torch.device(str(_device()))
    net, head, s, dt_max = load(model, dev)
    ck = torch.load(model, map_location="cpu", weights_only=False)
    wm = ck.get("well_models") or {}
    best = wm.get("best", "fno1d")
    heads = {best: head}
    if "head_fno1d" in ck and best != "fno1d":
        heads["fno1d"] = build_head(dict(ck, head=ck["head_fno1d"], head_arch=ck["head_arch_fno1d"]), dev).eval()
    if "head_lstm" in ck and best != "lstm":
        heads["lstm"] = build_head(dict(ck, head=ck["head_lstm"], head_arch=ck["head_arch_lstm"]), dev).eval()
    if ck.get("head_ccr") is not None and best != "ccr":
        heads["ccr"] = build_head(dict(ck, head=ck["head_ccr"], head_arch=ck["head_arch_ccr"]), dev).eval()
    for h_ in heads.values():
        if getattr(h_, "pm", None) is None:
            h_.pm = head.pm
    del ck

    # the analytical Peaceman estimate is no longer shown (user, 2026-12-04): learned models only
    order = [k for k in ("fno1d", "lstm", "ccr") if k in heads]
    style = {"fno1d": ("tab:blue", "-", "1D FNO"), "lstm": ("tab:red", "-", "LSTM"), "ccr": ("tab:purple", "-", "CCR")}
    outs = [Path(o) for o in st.state["prior_outputs"] if o]
    picks = outs[-n_runs:]
    parts = [title, "<p class=note>Each well model is fed the surrogate's own rolled-out pressure and "
             f"saturations (from t = 0, no NVRS states). Best model of the training comparison: <b>{html.escape(best)}</b>. "
             "Black: NVRS-CUDA; blue: 1D FNO; red: LSTM; purple: CCR. Runs: the last validation runs (never trained on).</p>"]
    if wm:
        parts.append(_table(["well model", "validation MSE (scaled)", "rel. error oil", "water", "gas", "BHP"],
                            [[k, _f(v["mse"], 4)] + [_f(v["rel_err"][q], 3) for q in ("oil", "water", "gas", "bhp")]
                             for k, v in wm.items() if k != "best"]))
    qn = ["oil (stb/d)", "water (stb/d)", "gas (Mscf/d)", "BHP (psia)"]
    acc = {k: np.zeros((2, 4)) for k in order}
    for rd in picks:
        run = load_run(rd, rd.parent / "FIELD.DATA")
        if not run.wells:
            continue
        R = {}
        for k in order:
            _, R[k] = rollout(net, heads[k], s, dt_max, run, run.t, dev)   # (T-1, W, 4)
        t = np.asarray(run.t[1:], float)
        wells = [w for w, _ in run.wells]
        fig, axs = plt.subplots(len(wells), 4, figsize=(16, 2.6 * len(wells) + 0.6), squeeze=False)
        for wi, w in enumerate(wells):
            tr = np.c_[np.asarray(run.rates[w], float)[:len(t)], np.asarray(run.bhp[w], float)[:len(t)]]
            for qi in range(4):
                ax = axs[wi, qi]
                ax.plot(t, tr[:, qi], "k-", lw=2.2, label="NVRS-CUDA")
                for k in order:
                    c_, ls_, lab_ = style[k]
                    ax.plot(t, R[k][:len(t), wi, qi], color=c_, ls=ls_, lw=1.5, label=lab_)
                    on = np.abs(tr[:, qi]) > 0
                    acc[k][0, qi] += np.abs(R[k][:len(t), wi, qi] - tr[:, qi])[on].sum()
                    acc[k][1, qi] += np.abs(tr[:, qi])[on].sum()
                ax.set_title(f"{w}: {qn[qi]}", fontsize=9)
                ax.grid(alpha=0.3)
                if wi == len(wells) - 1:
                    ax.set_xlabel("days")
        axs[0, 0].legend(fontsize=7)
        fig.suptitle(f"{rd.parent.name} (validation run): well rates and BHP", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.98])
        parts.append(_img(_fig_b64(fig), f"{rd.parent.name}: NVRS-CUDA vs 1D FNO, LSTM and CCR, per well"))
        plt.close(fig)
    parts.insert(3 if wm else 2, "<h3>Relative error over these runs (sum |model - NVRS| / sum |NVRS|)</h3>" + _table(
        ["well model", "oil", "water", "gas", "BHP"],
        [[style[k][2]] + [_f(float(acc[k][0, q] / max(acc[k][1, q], 1e-9)), 3) for q in range(4)] for k in order]))
    return parts


def rate_proxy_section(st):
    """The rock-and-controls rate proxies (resopt.generic_ar.rate_proxy: LSTM, 1D FNO, CCR,
    XGBoost) against NVRS-CUDA and the surrogate route on the held-out runs."""
    import base64
    title = "<h2>Rate proxies: perm / poro + controls to WOPR, WWPR, WGPR, WWCT (no states)</h2>"
    d = st.out / "rate_proxy"
    if not (d / "metrics.json").exists():
        return [title + "<p class=note>Not trained yet (python -m resopt.generic_ar.rate_proxy).</p>"]
    m = json.loads((d / "metrics.json").read_text())
    q = list(next(iter(m["relative_error"].values())))
    names = {"lstm": "proxy LSTM", "fno1d": "proxy 1D FNO", "ccr": "proxy CCR", "xgboost": "proxy XGBoost",
             "lstm_ar": "proxy LSTM (autoregressive)", "ccr_ar": "proxy CCR (autoregressive)",
             "surrogate": "surrogate states + well model"}
    parts = [title, f"<p class=note>Trained on {m['n_train_runs']} NVRS-CUDA runs ({m['n_early_stop_runs']} more for early "
             f"stopping); tested on the surrogate's held-out runs {', '.join(m['test_runs'])}. Inputs: the rock around each "
             "producer (log k, porosity at the completions and in windows, along the lines to the injectors) and the "
             "control schedule. Water cut scored where the liquid rate is at least 20 stb/d.</p>",
             "<h3>Relative error (sum |model - NVRS| / sum |NVRS|)</h3>",
             _table(["model"] + q, [[names.get(k, k)] + [_f(v[x], 3) for x in q] for k, v in m["relative_error"].items()]),
             "<h3>Mean absolute error (per open well and step)</h3>",
             _table(["model"] + q, [[names.get(k, k)] + [_f(v[x], 3) for x in q] for k, v in m["mean_abs_error"].items()])]
    for fn in m["figures"]:
        b = base64.b64encode((d / fn).read_bytes()).decode()
        parts.append(_img(b, f"{fn[:-4]}: NVRS-CUDA vs the rate proxies and the surrogate route, per producer"))
    return parts


def _gif(frames, path, ms):
    frames[0].save(path, format="GIF", append_images=frames[1:], save_all=True, duration=ms, loop=0)
    return path


def _frame(fig, dpi):
    import io as _io

    import matplotlib.pyplot as plt
    from PIL import Image
    buf = _io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("P", palette=Image.ADAPTIVE)


def optimisation_media(st, out, dpi=70):
    """3-D views of the optimisation (optimise/results.json, posterior of the last history match):
    the final well placement on the matched rock, a rotating view of it, GIFs of how the best plan's
    wells moved per GA generation / EnOpt iteration, the NPV-rise movie and the NPV sweeps as 3-D
    surfaces.  Files go to ``out/optimisation``; returns HTML parts."""
    import matplotlib.pyplot as plt
    from matplotlib import colors
    opt = st.state.get("optimise")
    if not opt or not Path(opt["file"]).exists():
        return []
    R = json.loads(Path(opt["file"]).read_text())
    hm = st.state.get("hm", {})
    tag = list(hm)[-1] if hm else "prior"
    nx, ny, nz = st.dims
    f_ = st.out / tag / "posterior.npz"
    L = np.load(f_ if f_.exists() else st.out / "prior.npz")["logk"].astype(float)
    V = L.mean(0).reshape(nz, ny, nx)
    norm = colors.Normalize(float(np.percentile(V, 1)), float(np.percentile(V, 99)))
    old = [(n, int(i), int(j)) for n, i, j, _ in st.syn.WELLS]
    d = out / "optimisation"
    d.mkdir(exist_ok=True)
    ex = 2.5
    parts = ["<h2>Optimisation in 3-D</h2>",
             f"<p class=note>Rock: posterior mean ln k of [{html.escape(tag)}] ({L.shape[0]} realisations) on the outer "
             "faces of the grid. Existing wells black, new wells red (producers) and blue (injectors). Movies are "
             "animated GIFs (no ffmpeg on this machine).</p>"]

    def draw(ax, plan, title, azim=-58):
        sm = _box3d(ax, V, "jet", norm, old, title, ex)
        for n, i, j, kd in plan.get("new", []):
            c = "red" if kd == "PROD" else "blue"
            ax.plot([i + 0.5, i + 0.5], [j + 0.5, j + 0.5], [0, nz * ex + 12], color=c, lw=3)
            ax.text(i + 0.5, j + 0.5, nz * ex + 13, n, fontsize=8, color=c, weight="bold")
        ax.view_init(elev=28, azim=azim)
        return sm

    best = opt["best"]
    b = R[best]
    # final placement, static and rotating
    fig = plt.figure(figsize=(9, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    sm = draw(ax, b["plan"], f"best plan {best}: NPV {b['npv'] / 1e6:.1f} M$")
    fig.colorbar(sm, ax=ax, shrink=0.55, label="posterior mean ln k")
    fig.savefig(d / "final_placement_3d.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    parts.append(f'<figure><img src="optimisation/final_placement_3d.png"/><figcaption>Final well placement '
                 f'({html.escape(best)}) on the matched rock</figcaption></figure>')
    frames = []
    for az in np.linspace(-58, 302, 25)[:-1]:
        fig = plt.figure(figsize=(7, 5.5))
        draw(fig.add_subplot(111, projection="3d"), b["plan"], f"best plan {best}", azim=float(az))
        frames.append(_frame(fig, dpi))
    _gif(frames, d / "final_placement_rotate.gif", 150)
    parts.append('<figure><img src="optimisation/final_placement_rotate.gif"/><figcaption>Rotating 3-D view of '
                 'the final placement</figcaption></figure>')
    # placement evolution per scenario
    sc = [k for k in R if k.startswith("new_") and R[k].get("trace")]
    for k in sc:
        tr = R[k]["trace"]
        steps = np.arange(len(tr))
        npvs = np.array([t["npv"] for t in tr]) / 1e6
        frames = []
        for a, t in enumerate(tr):
            fig = plt.figure(figsize=(13, 5.2))
            ax = fig.add_subplot(1, 2, 1, projection="3d")
            draw(ax, t["plan"], f"{k}: {t['stage']} {'gen' if t['stage'] == 'GA' else 'iter'} {t['step']}")
            ax2 = fig.add_subplot(1, 2, 2)
            ax2.plot(steps[: a + 1], npvs[: a + 1], "-o", color="#76b900", ms=3)
            ax2.axhline(R["base"]["npv"] / 1e6, color="k", ls="--", lw=1, label="carry on as now")
            ax2.set_xlim(-0.5, len(tr) - 0.5)
            ax2.set_ylim(min(npvs.min(), R["base"]["npv"] / 1e6) * 0.98, npvs.max() * 1.02)
            ax2.set_xlabel("GA generation, then EnOpt iteration")
            ax2.set_ylabel("best NPV, M$")
            ax2.legend(fontsize=8, loc="lower right")
            ax2.set_title(f"NPV {npvs[a]:.1f} M$", fontsize=10)
            fig.tight_layout()
            frames.append(_frame(fig, dpi))
        frames += [frames[-1]] * 4
        _gif(frames, d / f"placement_evolution_{k}.gif", 350)
        parts.append(f'<figure><img src="optimisation/placement_evolution_{k}.gif"/><figcaption>{html.escape(k)}: '
                     'well placement and controls of the best plan per GA generation / EnOpt iteration</figcaption></figure>')
    # NPV-rise movie over all scenarios
    if sc:
        seq = [(k, t) for k in sc for t in R[k]["trace"]]
        ymin = min(R["base"]["npv"], min(t["npv"] for _, t in seq)) / 1e6 * 0.98
        ymax = max(t["npv"] for _, t in seq) / 1e6 * 1.02
        cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        frames = []
        for a in range(len(seq)):
            fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [2.2, 1]})
            run_best = {}
            for c_, k in enumerate(sc):
                pts = [(i_, t["npv"] / 1e6) for i_, (kk, t) in enumerate(seq[: a + 1]) if kk == k]
                if pts:
                    x_, y_ = zip(*pts)
                    ax[0].plot(x_, y_, "-o", ms=3, color=cols[c_ % len(cols)], label=k)
                    run_best[k] = max(y_)
            ax[0].axhline(R["base"]["npv"] / 1e6, color="k", ls="--", lw=1, label="carry on as now")
            ax[0].set_xlim(-0.5, len(seq) - 0.5)
            ax[0].set_ylim(ymin, ymax)
            ax[0].set_xlabel("optimisation step (all scenarios in turn)")
            ax[0].set_ylabel("best NPV, M$")
            ax[0].legend(fontsize=8, loc="lower right")
            ax[1].bar(list(run_best), list(run_best.values()), color=[cols[sc.index(k) % len(cols)] for k in run_best])
            ax[1].axhline(R["base"]["npv"] / 1e6, color="k", ls="--", lw=1)
            ax[1].set_ylim(ymin, ymax)
            ax[1].set_title("best so far, M$", fontsize=10)
            fig.suptitle(f"NPV rise: {seq[a][0]} {seq[a][1]['stage']} {seq[a][1]['step']}, "
                         f"{seq[a][1]['npv'] / 1e6:.1f} M$", fontsize=11)
            fig.tight_layout()
            frames.append(_frame(fig, dpi))
        frames += [frames[-1]] * 5
        _gif(frames, d / "npv_rise.gif", 250)
        parts.append('<figure><img src="optimisation/npv_rise.gif"/><figcaption>NPV rise over the optimisation, '
                     'every scenario</figcaption></figure>')
    # NPV sweeps as 3-D surfaces
    sw = R.get("sweeps")
    if sw and "npv_new_prod" in sw:
        I, J = np.meshgrid(np.array(sw["I"]), np.array(sw["J"]), indexing="ij")
        fig = plt.figure(figsize=(13, 5.5))
        for c, (key, nm) in enumerate((("npv_new_prod", "new producer"), ("npv_new_inj", "new injector"))):
            G = np.array(sw[key]) / 1e6
            ax = fig.add_subplot(1, 2, c + 1, projection="3d")
            ax.plot_surface(I, J, G, cmap="RdYlGn", linewidth=0, antialiased=True)
            ax.set_xlabel("I"); ax.set_ylabel("J"); ax.set_zlabel("NPV, M$")
            ax.set_title(f"NPV with one {nm} at (I, J)", fontsize=10)
            ax.view_init(elev=32, azim=-50)
        fig.tight_layout()
        fig.savefig(d / "npv_sweeps_3d.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        parts.append('<figure><img src="optimisation/npv_sweeps_3d.png"/><figcaption>NPV surfaces over a new '
                     'well\'s location</figcaption></figure>')
    return parts


def _deck_array(text, key):
    """A keyword's values from an ECLIPSE include (n*v repeats expanded)."""
    import re
    m = re.search(rf"^{key}\s*\n(.*?)/", text, flags=re.M | re.S)
    if not m:
        return None
    v = []
    for line in m.group(1).splitlines():
        for tok in line.split("--")[0].split():
            n, _, x = tok.rpartition("*")
            v += [float(x)] * (int(n) if n else 1)
    return np.array(v)


def truth_3d_figure(st):
    """The true rock in 3-D: ln k and porosity on the outer faces of the grid (top layer, front and
    side sections, vertical exaggeration), wells as vertical lines."""
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors
    deck = Path(st.state.get("truth_deck") or "") if st.state.get("truth_deck") else None
    rock = None
    for cand in ([deck.parent / "ROCK.INC"] if deck else []) + [Path("decks") / st.case.name / "ROCK.INC"]:
        if cand.exists():
            rock = cand
            break
    if rock is None:
        raise FileNotFoundError("no ROCK.INC for the truth")
    txt = rock.read_text(errors="replace")
    nx, ny, nz = st.dims
    K = _deck_array(txt, "PERMX").reshape(nz, ny, nx)
    P = _deck_array(txt, "PORO").reshape(nz, ny, nx)
    wells = []
    fd = Path("runs/study") / st.case.name / "truth" / "M0000" / "FIELD.DATA"
    if fd.exists():
        import re
        sec = re.search(r"^WELSPECS\s*\n(.*?)^/", fd.read_text(errors="replace"), flags=re.M | re.S)
        if sec:
            for ln in sec.group(1).splitlines():
                tk = ln.replace("'", " ").split()
                if len(tk) >= 4:
                    wells.append((tk[0], int(tk[2]) - 1, int(tk[3]) - 1))
    fig = plt.figure(figsize=(15, 6.5))
    for c, (V, lab, cmap, lg) in enumerate(((K, "permeability (mD, log scale)", "jet", True),
                                            (P, "porosity", "jet", False))):
        ax = fig.add_subplot(1, 2, c + 1, projection="3d")
        norm = colors.LogNorm(V.min(), V.max()) if lg else colors.Normalize(V.min(), V.max())
        sm = cm.ScalarMappable(norm=norm, cmap=cmap)
        ex = 2.5  # vertical exaggeration (cells are 100 x 100 x 20 ft)
        X, Y = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1))
        # top face (layer 1)
        ax.plot_surface(X, Y, np.full_like(X, nz * ex, dtype=float), facecolors=sm.to_rgba(V[0]),
                        shade=False, rstride=1, cstride=1, linewidth=0)
        # front face (j = 0) and side face (i = nx - 1), layers top to bottom
        Xf, Zf = np.meshgrid(np.arange(nx + 1), (nz - np.arange(nz + 1)) * ex)
        ax.plot_surface(Xf, np.zeros_like(Xf, dtype=float), Zf, facecolors=sm.to_rgba(V[:, 0, :]),
                        shade=False, rstride=1, cstride=1, linewidth=0)
        Yf, Zs = np.meshgrid(np.arange(ny + 1), (nz - np.arange(nz + 1)) * ex)
        ax.plot_surface(np.full_like(Yf, nx, dtype=float), Yf, Zs, facecolors=sm.to_rgba(V[:, :, nx - 1]),
                        shade=False, rstride=1, cstride=1, linewidth=0)
        for name, i, j in wells:
            ax.plot([i + 0.5, i + 0.5], [j + 0.5, j + 0.5], [0, nz * ex + 6], color="k", lw=2)
            ax.text(i + 0.5, j + 0.5, nz * ex + 7, name, fontsize=8)
        ax.set_xlabel("I"); ax.set_ylabel("J"); ax.set_zticks([])
        ax.set_title(f"true {lab}", fontsize=10)
        ax.view_init(elev=28, azim=-58)
        ax.set_box_aspect((nx, ny, nz * ex))
        sm.set_array(V.ravel())
        fig.colorbar(sm, ax=ax, shrink=0.55, pad=0.02, label=lab)
    fig.tight_layout()
    return fig


def mlflow_section(st, out):
    """The surrogate's MLflow training record (<surrogate dir>/mlflow.db, PhysicsNeMo LaunchLogger):
    every logged metric per epoch, one panel per logger namespace (pressure, water, oil, gas,
    physics, semigroup, near-well, each well model, validation), losses and their learned weights
    lambda, log scale.  Figures embedded and saved as PNG beside the report."""
    import sqlite3

    import matplotlib.pyplot as plt
    db = st.surrogate_path().parent / "mlflow.db"
    if not db.exists():
        return ["<h2>Surrogate training (MLflow)</h2><p class=note>no mlflow.db beside the surrogate</p>"]
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        # every MLflow run of the training (a resumed training opens a new run), in start order, so
        # the curves continue across the resume; a later run overrides an epoch an earlier one logged
        rows = con.execute("select m.key, m.step, m.value from metrics m join runs r on m.run_uuid = r.run_uuid "
                           "order by r.start_time, m.step").fetchall()
    finally:
        con.close()
    series = {}
    for k, s_, v in rows:
        if "Time" in k or "decreased" in k or "increased" in k:
            continue
        series.setdefault(k, {})[int(s_)] = float(v)
    groups = {}
    for k in series:
        groups.setdefault(k.split("/")[0], []).append(k)
    order = ["train", "validation", "pressure", "water", "oil", "gas", "near_well", "physics", "semigroup",
             "initial_state", "well_fno1d", "well_lstm", "well_raw", "peaceman"]
    names = [g for g in order if g in groups] + sorted(g for g in groups if g not in order)
    parts = ["<h2>Surrogate training (MLflow)</h2>",
             f"<p class=note>From <code>{html.escape(str(db))}</code> (view with <code>mlflow ui "
             f"--backend-store-uri sqlite:///{html.escape(db.as_posix())}</code>): every logged metric per epoch; "
             "solid lines are losses and RMSEs, dashed lines the learned loss weights (lambda).</p>"]
    if not names:
        return parts + ["<p class=note>no metrics logged yet</p>"]
    nc = 3
    nr = (len(names) + nc - 1) // nc
    fig, axs = plt.subplots(nr, nc, figsize=(5.2 * nc, 3.3 * nr), squeeze=False)
    for i, g in enumerate(names):
        ax = axs[i // nc, i % nc]
        for k in sorted(groups[g]):
            d = series[k]
            x = np.array(sorted(d))
            y = np.array([d[j] for j in x])
            ok = np.isfinite(y) & (y > 0)
            if not ok.any():
                continue
            lab = k.split("/", 1)[1]
            ax.plot(x[ok], y[ok], "--" if "weight" in lab else "-", lw=1, label=lab)
        ax.set_yscale("log")
        ax.set_title(g, fontsize=10)
        ax.set_xlabel("epoch", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6)
        ax.grid(alpha=0.3)
    for j in range(len(names), nr * nc):
        axs[j // nc, j % nc].axis("off")
    fig.tight_layout()
    fig.savefig(out / "mlflow_training.png", dpi=110, bbox_inches="tight")
    parts.append(_img(_fig_b64(fig), "Surrogate training per epoch from MLflow: losses, learned weights, validation"))
    plt.close(fig)
    wm = st.surrogate_path().with_suffix(".well_models.json")
    if wm.exists():
        r = json.loads(wm.read_text())
        tab = [[k, f"{v['mse']:.4e}", *[f"{e:.3f}" for e in v["rel_err"].values()]]
               for k, v in r.items() if k != "best"]
        parts += ["<h3>Well models on the validation runs (surrogate states)</h3>",
                  _table(["model", "MSE (scaled)", "oil rel. err", "water rel. err", "gas rel. err", "BHP rel. err"], tab),
                  f"<p class=note>kept as the surrogate's well model: <b>{html.escape(str(r.get('best')))}</b>; "
                  "raw = NVRS-CUDA's analytical well report on the surrogate states, nothing learned.</p>"]
    return parts


def build(cfg_path="config/small3p.yaml"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from resopt.study import Study, load_cfg
    st = Study(load_cfg(cfg_path))
    st.log = lambda *a, **k: None
    out = st.out / "hm_report"
    out.mkdir(parents=True, exist_ok=True)
    dims = st.dims
    nz = dims[2]
    layers = sorted({0, nz // 2, nz - 1})
    truth_p = st.case.field.parent / "truth_perm.npy"
    tk = ps.to_m(np.load(truth_p)).ravel() if truth_p.exists() else None
    tp = None
    rock = st.case.field.parent / "ROCK.INC"
    if rock.exists():
        from resopt.hm.adjoint_report import _read_inc
        tp = np.asarray(_read_inc(rock, "PORO"), float).ravel()
    M0 = np.load(st.out / "prior.npz")["logk"].astype(float)
    P0 = np.array([st.poro_of(m) for m in M0])

    done, running = [], []
    for d in sorted(st.out.glob("hm_*")):
        if not d.is_dir() or d.name == "hm_report":
            continue
        (done if (d / "result.json").exists() and (d / "posterior.npz").exists() else running).append(d)

    runs = []
    for d in done:
        r = json.loads((d / "result.json").read_text())
        z = np.load(d / "posterior.npz")
        K = np.asarray(z["logk"], float)
        P = np.load(d / "porosity.npy").astype(float) if (d / "porosity.npy").exists() else np.array([st.poro_of(k) for k in K])
        P = P.reshape(len(K), -1) if P.ndim > 1 or P.size == K.size else P[None]
        pr = float(np.sqrt(np.mean((P.mean(0) - tp) ** 2))) if tp is not None else None
        runs.append(dict(tag=d.name, dir=d, r=r, K=K, P=P, poro_rmse=pr))
    runs.sort(key=lambda x: (x["r"]["heldback_nrmse"]["posterior"]))

    parts = [f"<h1>{html.escape(st.case.name)}: history matching on NVRS-CUDA, every method</h1>",
             f"<p class=note>Generated {time.strftime('%Y-%m-%d %H:%M')}. History 0&ndash;{st.t_hist:g} d; the match sees "
             f"0&ndash;{st.t_assim:g} d and is checked on the held-back {st.t_assim:g}&ndash;{st.t_hist:g} d. Data scaled "
             f"as Norne (rowwise power-of-ten scaling, noise 0.25 of the scaled datum). Parameters estimated: ln k and "
             f"porosity. NRMSE = rms of (simulated &minus; observed)/&sigma; (1 = matched to the noise level). Runs are "
             f"ranked by the held-back NRMSE.</p>"]

    # ---- summary ------------------------------------------------------------------------
    head = ["run", "method", "parameterisation", "members", "assim NRMSE prior", "assim NRMSE post",
            "held-back NRMSE prior", "held-back NRMSE post", "held-back P10-P90 coverage",
            "ln k RMSE prior", "ln k RMSE post (mean)", "MAP ln k RMSE", "poro RMSE post (mean)", "wall s"]
    rows = []
    for x in runs:
        r = x["r"]
        pe = r.get("logk_rmse_vs_truth") or {}
        rows.append([x["tag"], r["method"], r["parameterisation"], r["members"], _f(r["assim_nrmse"]["prior"]),
                     _f(r["assim_nrmse"]["posterior"]), _f(r["heldback_nrmse"]["prior"]),
                     _f(r["heldback_nrmse"]["posterior"]), _f(r["heldback_p10p90_coverage"]["posterior"]),
                     _f(pe.get("prior"), 3), _f(pe.get("posterior"), 3),
                     _f((r.get("map") or {}).get("logk_rmse_vs_truth"), 3), _f(x["poro_rmse"], 4), r.get("wall_s")])
    tbl = _table(head, rows).replace("<tr><td>", "<tr class=best><td>", 1) if rows else "<p>No finished run yet.</p>"
    parts += ["<h2>Summary</h2>", tbl]
    with open(out / "summary.csv", "w", encoding="utf-8") as fh:
        fh.write(",".join(head) + "\n" + "\n".join(",".join(str(v) for v in r) for r in rows) + "\n")
    if running:
        parts.append("<p class=note><b>In progress or incomplete</b> (no result yet): "
                     + ", ".join(html.escape(d.name) for d in running) + "</p>")

    # ---- misfit histories ---------------------------------------------------------------
    if runs:
        fig, ax = plt.subplots(figsize=(9, 4.2))
        for x in runs:
            h = [v for v in x["r"].get("misfit_history", []) if v is not None and v < 1e6]
            if h:
                ax.semilogy(range(len(h)), h, marker="o", ms=3, lw=1.2, label=x["tag"].replace("hm_", ""))
        ax.set_xlabel("iteration / evaluation")
        ax.set_ylabel("data misfit (mean over the ensemble)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "misfit_histories.png", dpi=110)
        parts += ["<h2>Misfit histories</h2>", _img(_fig_b64(fig), "Data misfit per iteration (broken adjoint points left out)")]
        plt.close(fig)

    # ---- fields -------------------------------------------------------------------------
    if runs:
        h_ = st.c["history_matching"]
        lo, hi = np.percentile(np.concatenate([tk] if tk is not None else [M0.ravel()]), [1, 99])
        fams = {}
        for x in runs:
            fams.setdefault(_family(x["tag"]), []).append(x)
        parts += ["<h2>Permeability</h2>", "<p class=note>One figure per family of runs (same parameterisation "
                  "and settings, different assimilation method): truth, prior mean and the posterior mean of each. "
                  "A posterior mean averages the members' channels into blobs, so each run's MAP and best-fitting "
                  "member are shown below the family figure.</p>"]
        for fam, xs in fams.items():
            fk = ([tk] if tk is not None else []) + [M0.mean(0)] + [x["K"].mean(0) for x in xs]
            tt = (["truth"] if tk is not None else []) + ["prior mean"] + [x["tag"] for x in xs]
            fig = _maps(fk, tt, dims, layers, "jet", lo, hi, "ln k (mD)")
            parts.append(f"<h3>{html.escape(fam).replace('*', '&lt;method&gt;')}</h3>")
            parts.append(_img(_fig_b64(fig), f"ln k posterior means, {fam}"))
            plt.close(fig)
            for x in xs:
                mi = int(np.load(x["dir"] / "posterior.npz")["map_idx"])
                bi = _best_idx(st, x, h_)
                x["best_idx"] = bi
                fk = ([tk] if tk is not None else []) + [x["K"].mean(0), x["K"][mi], x["K"][bi]]
                tt = (["truth"] if tk is not None else []) + ["posterior mean", f"MAP (member {mi})",
                                                              f"best fit (member {bi})"]
                fig = _maps(fk, tt, dims, layers, "jet", lo, hi, "ln k (mD)")
                fp = ([tp] if tp is not None else []) + [x["P"].mean(0), x["P"][min(mi, len(x["P"]) - 1)],
                                                         x["P"][min(bi, len(x["P"]) - 1)]]
                fig2 = _maps(fp, tt, dims, layers, "jet", 0.02, 0.35, "porosity")
                r = x["r"]
                mp, bp_ = r.get("map") or {}, r.get("best") or {}
                cap = (f"{x['tag']}: MAP ln k RMSE {_f(mp.get('logk_rmse_vs_truth'), 3)}, held-back NRMSE "
                       f"{_f(mp.get('heldback_nrmse'))}; best-fit member ln k RMSE {_f(bp_.get('logk_rmse_vs_truth'), 3)}, "
                       f"held-back NRMSE {_f(bp_.get('heldback_nrmse'))}")
                parts.append(f"<details><summary>{html.escape(x['tag'])}: truth, posterior mean, MAP and best-fitting "
                             f"member</summary>" + _img(_fig_b64(fig), cap) + _img(_fig_b64(fig2), "porosity, same columns")
                             + "</details>")
                plt.close(fig)
                plt.close(fig2)

    # ---- localisation and inflation tuning -----------------------------------------------
    tuned = [x for x in runs if (x["dir"] / "tuning.json").exists()]
    if tuned:
        parts += ["<h2>Localisation and inflation, tuned</h2>",
                  "<p class=note>Not fixed: for every run below, each (localisation, inflation) pair matched the data "
                  "up to t<sub>split</sub> (the assimilated window less its last quarter) and its ensemble was scored by "
                  "the CRPS (continuous ranked probability score, in noise units: E|g&minus;d| &minus; &frac12;E|g&minus;g'|, "
                  "a proper score that penalises a collapsed ensemble away from the data as much as a wrong mean) on "
                  "t<sub>split</sub> &lt; t &le; t<sub>assim</sub>; the lowest CRPS then matched the whole window. The "
                  "held-back history plays no part in the choice. Level set: Norne's Gaspari-Cohn length to the wells "
                  "(0 = none) and the narrow-band half-width (cells; the level set moves only that close to its boundary); DCT / VCAE: the adaptive (correlation) localisation threshold &kappa; (0 = none); "
                  "inflation: RTPS factor (0 = none).</p>"]
        rows = []
        for x in tuned:
            T = json.loads((x["dir"] / "tuning.json").read_text())
            c = T["chosen"]
            rows.append([x["tag"], T["loc_name"], str(c["loc"]), f"{c['inflation'][0]} {c['inflation'][1]:g}",
                         _f(c["crps"], 4), _f(c["val_spread"], 3), len(T["grid"]),
                         _f(x["r"]["heldback_p10p90_coverage"]["posterior"]), _f(x["r"]["heldback_nrmse"]["posterior"])])
        parts.append(_table(["run", "localisation", "chosen", "inflation", "CRPS", "validation spread (sd)",
                             "pairs tried", "held-back P10-P90 coverage", "held-back NRMSE"], rows))
        for x in tuned:
            T = json.loads((x["dir"] / "tuning.json").read_text())
            g = [[str(r_["loc"]), f"{r_['inflation'][0]} {r_['inflation'][1]:g}", _f(r_["crps"], 4),
                  _f(r_["fit_nrmse"], 3), _f(r_["val_spread"], 3)] for r_ in T["grid"]]
            parts.append(f"<details><summary>{html.escape(x['tag'])}: every pair</summary>"
                         + _table(["localisation", "inflation", "CRPS", "fit NRMSE (mean)", "validation spread (sd)"], g)
                         + "</details>")

    # ---- refinement of the MAP and best members ------------------------------------------------
    refd = [x for x in runs if (x["dir"] / "refine.json").exists()]
    if refd:
        parts += ["<h2>Refinement of the MAP and best-fitting members</h2>",
                  "<p class=note>After each ensemble match its MAP member and its best-fitting member were taken "
                  "further by L-BFGS (central-difference gradient), a genetic algorithm, particle swarm, RML, "
                  "distributed Gauss-Newton (Gao et al. 2017), pCN-MCMC and tempered SMC, on the same surrogate and "
                  "posterior (&minus;log posterior = &frac12;|&xi;|&sup2; + &Phi;, &xi; the prior-ensemble subspace "
                  "coordinates). The searches move the 30 leading subspace directions; the samplers all of them. "
                  "Coverage: P10&ndash;P90 of the method's own sample on the held-back history (samplers, GA, PSO, "
                  "RML, DGN).</p>"]
        allrows = []
        for x in refd:
            R = json.loads((x["dir"] / "refine.json").read_text())["rows"]
            for r_ in R:
                allrows.append([x["tag"], r_["start"], r_["member"], r_["method"], _f(r_["neg_log_post"], 0),
                                _f(r_["assim_nrmse"]), _f(r_["heldback_nrmse"]), _f(r_["coverage"]),
                                _f(r_["logk_rmse_vs_truth"], 3), r_["n_forward"], r_["s"]])
        head = ["run", "start", "member", "method", "-log posterior", "assim NRMSE", "held-back NRMSE",
                "held-back P10-P90 coverage", "ln k RMSE vs truth", "forward runs", "s"]
        _csv_rows = [head] + allrows
        with open(out / "refinement.csv", "w", encoding="utf-8") as fh:
            fh.write(chr(10).join(",".join(str(v) for v in r_) for r_ in _csv_rows) + chr(10))
        # the best refined model of each run (lowest held-back NRMSE), then everything in a fold
        best_rows = []
        for x in refd:
            R = json.loads((x["dir"] / "refine.json").read_text())["rows"]
            b_ = min(R, key=lambda r_: r_["heldback_nrmse"])
            best_rows.append([x["tag"], f"{b_['start']} -> {b_['method']}", _f(b_["assim_nrmse"]),
                              _f(b_["heldback_nrmse"]), _f(b_["logk_rmse_vs_truth"], 3)])
        parts.append(_table(["run", "best refinement (held-back)", "assim NRMSE", "held-back NRMSE",
                             "ln k RMSE vs truth"], best_rows))
        parts.append("<details><summary>Every start and method</summary>" + _table(head, allrows) + "</details>")
        mid = [nz // 2]
        for x in refd:
            F_ = np.load(x["dir"] / "refine_fields.npz")
            figs = []
            for start in ("MAP", "best"):
                keys = [k for k in F_.files if k.startswith(start + "_")]
                if not keys:
                    continue
                fk = ([tk] if tk is not None else []) + [F_[k] for k in keys]
                tt = (["truth"] if tk is not None else []) + [k.replace(start + "_", start + " -> ") for k in keys]
                fig = _maps(fk, tt, dims, mid, "jet", lo, hi, "ln k (mD)")
                figs.append(_img(_fig_b64(fig), f"{x['tag']}: {start} member refined, layer {mid[0] + 1}"))
                plt.close(fig)
            parts.append(f"<details><summary>{html.escape(x['tag'])}: refined permeability</summary>" + "".join(figs)
                         + "</details>")

    # ---- the true rock in 3-D ------------------------------------------------------------------
    try:
        fig = truth_3d_figure(st)
        fig.savefig(out / "truth_rock_3d.png", dpi=110, bbox_inches="tight")
        parts += ["<h2>The true rock in 3-D</h2>",
                  _img(_fig_b64(fig), "True permeability (log scale) and porosity on the grid's outer faces "
                                      "(top layer, front and side sections; vertical exaggeration 2.5), wells as lines")]
    except Exception as e:  # noqa: BLE001
        parts.append(f"<h2>The true rock in 3-D</h2><p class=note>failed: {html.escape(repr(e))}</p>")
    # ---- the surrogate's MLflow training record -------------------------------------------------
    try:
        parts += mlflow_section(st, out)
    except Exception as e:  # noqa: BLE001
        parts.append(f"<h2>Surrogate training (MLflow)</h2><p class=note>failed: {html.escape(repr(e))}</p>")
    # ---- surrogate against NVRS: pressure and saturation maps -------------------------------
    try:
        parts += surrogate_vs_nvrs(st, out)
    except Exception as e:  # noqa: BLE001 -- the rest of the report still renders
        parts.append(f"<h2>Surrogate vs NVRS-CUDA: pressure and saturation</h2><p class=note>failed: "
                     f"{html.escape(repr(e))}</p>")
    plt.close("all")
    # ---- surrogate well models against NVRS: rates and BHP per well ---------------------------
    try:
        parts += well_rate_match(st, out)
    except Exception as e:  # noqa: BLE001
        parts.append(f"<h2>Surrogate well models vs NVRS-CUDA: well rates</h2><p class=note>failed: "
                     f"{html.escape(repr(e))}</p>")
    plt.close("all")
    try:
        parts += rate_proxy_section(st)
    except Exception as e:  # noqa: BLE001
        parts.append(f"<h2>Rate proxies</h2><p class=note>failed: {html.escape(repr(e))}</p>")

    # ---- production plots ---------------------------------------------------------------
    for x in runs:
        parts.append(f"<h2>{html.escape(x['tag'])}: production</h2>")
        try:
            sub = out / x["tag"]
            sub.mkdir(exist_ok=True)
            for png, cap in plot_ensembles(st, x["tag"], sub):
                if Path(png).exists():
                    parts.append(f'<figure><img src="{_rel(Path(png), out)}"/><figcaption>{html.escape(cap)}</figcaption></figure>')
        except Exception as e:  # noqa: BLE001 -- the rest of the report still renders
            parts.append(f"<p class=note>production plots failed: {html.escape(str(e))}</p>")
        plt.close("all")

    # ---- well placement and control optimisation (study_optimise, on the matched ensemble) ----
    try:
        op = optimisation_section(st, out)
        parts += op if op else ["<h2>Forecast optimisation</h2><p class=note>Not run yet: it follows the history "
                                "match (well placement and rates over the forecast, on the matched realisations).</p>"]
        if op:
            parts += optimisation_media(st, out)
    except Exception as e:  # noqa: BLE001 -- the rest of the report still renders
        parts.append(f"<h2>Forecast optimisation</h2><p class=note>failed: {html.escape(repr(e))}</p>")
    plt.close("all")

    # ---- files --------------------------------------------------------------------------
    parts.append("<h2>Files</h2>")
    for d in [x["dir"] for x in runs] + running:
        fl = [p for p in sorted(d.iterdir()) if p.is_file()]
        fl += [q for p in sorted(d.iterdir()) if p.is_dir() for q in sorted(p.glob("*.html"))]
        sub = [p for p in sorted(d.iterdir()) if p.is_dir()]
        items = "".join(f'<li><a href="{_rel(p, out)}">{html.escape(p.name)}</a> ({p.stat().st_size / 1e6:.2f} MB)</li>'
                        for p in fl)
        items += "".join(f'<li><a href="{_rel(p, out)}/">{html.escape(p.name)}/</a> (folder)</li>' for p in sub)
        parts.append(f"<h3>{html.escape(d.name)}</h3><ul class=files>{items}</ul>")
    logs = sorted(st.out.parent.glob("stage*.log")) + sorted(st.out.glob("*.html"))
    parts.append("<h3>Logs and other reports</h3><ul class=files>" + "".join(
        f'<li><a href="{_rel(p, out)}">{html.escape(p.name)}</a></li>' for p in logs) + "</ul>")
    parts.append(f'<p class=note>This page: <code>{html.escape(str(out / "index.html"))}</code>; '
                 f'<a href="summary.csv">summary.csv</a>.</p>')

    page = f"<!doctype html><html><head><meta charset=utf-8><title>History matching report</title><style>{CSS}</style></head><body>" \
           + "\n".join(parts) + "</body></html>"
    tmp = out / "index.html.tmp"
    tmp.write_text(page, encoding="utf-8")
    os.replace(tmp, out / "index.html")
    return out / "index.html"


if __name__ == "__main__":
    print(build(sys.argv[1] if len(sys.argv) > 1 else "config/small3p.yaml"))
