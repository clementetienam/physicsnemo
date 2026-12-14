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
"""One file with every history-matched model: RESULTS/HM_RESULTS/HM_MODELS.joblib.

    {"BEST":     {"PERM", "PORO", "FAULT", "PRESSURE", "SWAT", "SOIL", "SGAS", "WELLS"},
     "MEAN":     {...}, "P10": {...}, "P50": {...}, "P90": {...}, "PRIOR": {...},
     "CHAMPION": {...}   (the competition champion, when the competition ran),
     "meta":     {...}}

Read from what the history match already wrote (the Norne way): PERCENTILE/
Posterior_Ensembles_percentile.joblib holds P10, P50, P90, best, mean and the prior in that column order,
each with its surrogate states; CHAMPION_RESERVOIR_MODEL.pkl.gz holds the champion.
Shapes: PERM/PORO/FAULT (n_cells,) or (n_faults,); PRESSURE (bar) and saturations (T, nx, ny, nz);
WELLS (T, 3 N_pr) as WOPR | WWPR | WGPR.  Smaller on disk: rock and pressure float32, saturations float16
(steps of 5e-4), compress=3.  P10 should equal BEST and P50 is often close to MEAN: logged.
"""
from __future__ import annotations

import gzip
import os
import pickle

import joblib
import numpy as np

ORDER = ("P10", "P50", "P90", "BEST", "MEAN", "PRIOR")
STATE_KEYS = (("PRESSURE", "Pressures"), ("SWAT", "Water_saturation"), ("SOIL", "Oil_saturation"),
              ("SGAS", "Gas_saturation"))


def _rock(a, m):
    a = np.asarray(a)
    return np.asarray(a[:, m] if a.ndim == 2 else a, np.float32)


def _state(key, a):
    return np.asarray(a, np.float32 if key == "PRESSURE" else np.float16)


QN = ("WOPR", "WWPR", "WGPR")
PLOT_MODELS = ("BEST", "MEAN", "P10", "P50", "P90", "CHAMPION")


def _r2(p, y):
    return float(1.0 - np.sum((p - y) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12))


def score_and_plot(out, true_mat, times, well_names, hm_dir, log=print):
    """Production profiles of BEST, MEAN, P10, P50, P90 (and CHAMPION) against the true data, one 5 x 5
    figure per quantity for the producers; R2 per model and quantity; a bar chart of R2 and a histogram of
    the per-well R2 of each model.  The model with the highest mean R2 over WOPR, WWPR and WGPR is the
    best-matched model (meta "best_by_r2"), the one well placement starts from."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = [m for m in PLOT_MODELS if m in out and "WELLS" in out[m]]
    T, nq = true_mat.shape
    n_pr = nq // 3
    t = np.arange(T) if times is None else np.asarray(times, float).ravel()[:T]
    names = list(well_names) if well_names is not None else [f"P{i + 1}" for i in range(n_pr)]
    cols = {m: matplotlib.colormaps["jet"](v) for m, v in zip(models, np.linspace(0.05, 0.95, len(models)))}
    pdir = os.path.join(hm_dir, "HM_MODELS_PLOTS")
    os.makedirs(pdir, exist_ok=True)
    r2 = {m: {} for m in models}
    r2_well = {m: {} for m in models}
    rmse = {m: {} for m in models}       # sm3/day
    nrmse = {m: {} for m in models}      # RMSE / mean of the true rates
    for q, qn in enumerate(QN):
        Y = true_mat[:, q * n_pr:(q + 1) * n_pr]
        for m in models:
            P = np.asarray(out[m]["WELLS"], float)[:T, q * n_pr:(q + 1) * n_pr]
            r2[m][qn] = _r2(P, Y)
            rmse[m][qn] = float(np.sqrt(np.mean((P - Y) ** 2)))
            nrmse[m][qn] = rmse[m][qn] / max(float(np.mean(np.abs(Y))), 1e-12)
            r2_well[m][qn] = [_r2(P[:, w], Y[:, w]) if np.ptp(Y[:, w]) > 0 else np.nan for w in range(n_pr)]
        fig, axs = plt.subplots(5, 5, figsize=(22, 18))
        from inverse.inversion_operation_gather import _assim_day, _mark_assim
        _ad = _assim_day()
        for w, ax in enumerate(axs.ravel()):
            if w >= n_pr:
                ax.axis("off")
                continue
            # ax.plot(t, Y[:, w], "k-", lw=2.4, label="True")
            for m in models:
                P = np.asarray(out[m]["WELLS"], float)[:T, q * n_pr + w]
                ax.plot(t, P, "--", color=cols[m], lw=1.5, label=f"{m} (R2 {r2[m][qn]:.3f})")
            # the true data as on every HM plot: red dots on a thin red line, dashed line at the end of
            # the assimilated data (user rules, 2026-12-12 / 2026-12-14)
            ax.plot(t, Y[:, w], color="#d62728", lw=0.8, zorder=5)
            ax.scatter(t, Y[:, w], s=12, color="#d62728", edgecolors="none", label="True (NVRS-CUDA)", zorder=6)
            if _ad is not None:
                _mark_assim(ax, _ad, words=(w == 0))
            # ax.set_title(names[w], fontsize=10)
            ax.set_title(names[w], fontsize=10, pad=(20 if (w == 0 and _ad is not None) else 6))  # clear of the assimilated/predicted words
            ax.grid(alpha=0.3)
        h, lb = axs.ravel()[0].get_legend_handles_labels()
        fig.legend(h, lb, loc="lower right", bbox_to_anchor=(0.98, 0.04), fontsize=12)
        # fig.suptitle(f"{qn}: history-matched models against the true data (sm3/day)", fontsize=16)
        # the well rates are always on every report step (247 for Norne; user rule 2026-12-14): say so
        # loudly on the figure and in the log when they are not
        _nd = len([v for v in os.environ.get("NORNE_HM_DAYS", "").split(",") if v.strip()])
        _bad = os.environ.get("NORNE_HM_ALL_STEPS", "0") == "1" and _nd and T != _nd
        if _bad:
            log(f"HM_MODELS WARNING: {qn} rates at {T} steps, the all-steps HM has {_nd}")
        fig.suptitle(f"{qn}: history-matched models against the true data (sm3/day), {T} report steps"
                     + (f"  WARNING: expected {_nd}" if _bad else ""), fontsize=16, color="red" if _bad else "black")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(os.path.join(pdir, f"{qn}_models.png"), dpi=110)
        plt.close(fig)
    mean_r2 = {m: float(np.mean([r2[m][qn] for qn in QN])) for m in models}
    mean_nrmse = {m: float(np.mean([nrmse[m][qn] for qn in QN])) for m in models}
    # highest mean R2; a tie goes to the lower mean relative RMSE
    best = max(models, key=lambda m: (round(mean_r2[m], 6), -mean_nrmse[m]))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(18, 6))
    x = np.arange(len(QN) + 1)
    wd = 0.8 / len(models)
    for i, m in enumerate(models):
        a1.bar(x + i * wd, [r2[m][qn] for qn in QN] + [mean_r2[m]], wd, color=cols[m],
               label=m + ("  (best)" if m == best else ""),
               edgecolor="red" if m == best else "none", linewidth=3 if m == best else 0)
    a1.set_xticks(x + 0.4 - wd / 2, list(QN) + ["mean"])
    a1.set_ylabel("R2 against the true data")
    lo = min(0.0, min(min(r2[m].values()) for m in models)) - 0.05
    a1.set_ylim(lo, 1.45)
    a1.legend(loc="upper right", fontsize=9, ncol=2)
    a1.text(0.02, 0.97, f"Best model: {best}\nR2 = {100 * mean_r2[best]:.1f} %  (mean of WOPR, WWPR, WGPR)\n"
            + "RMSE  " + ",  ".join(f"{qn} {rmse[best][qn]:.4g}" for qn in QN) + "  sm3/day\n"
            + f"relative RMSE = {100 * mean_nrmse[best]:.1f} %",
            transform=a1.transAxes, va="top", ha="left", fontsize=10, color="red",
            bbox=dict(facecolor="white", edgecolor="red", linewidth=2.5, boxstyle="round,pad=0.4"))
    a1.grid(axis="y", alpha=0.3)
    for m in models:
        v = np.concatenate([np.asarray(r2_well[m][qn], float) for qn in QN])
        a2.hist(np.clip(v[np.isfinite(v)], -1, 1), bins=30, alpha=0.45, color=cols[m],
                label=m + ("  (best)" if m == best else ""),
                edgecolor="red" if m == best else None, linewidth=1.5 if m == best else 0)
    a2.set_xlabel("per-well R2 (WOPR, WWPR, WGPR; clipped at -1)")
    a2.set_ylabel("count")
    a2.legend(loc="upper left")
    fig.suptitle(f"Accuracy of the history-matched models; best: {best} (R2 {100 * mean_r2[best]:.1f} %, "
                 f"relative RMSE {100 * mean_nrmse[best]:.1f} %)")
    fig.tight_layout()
    fig.savefig(os.path.join(pdir, "R2_models.png"), dpi=110)
    plt.close(fig)
    log(f"HM_MODELS: R2 {', '.join(f'{m} {mean_r2[m]:.3f}' for m in models)}; best by R2: {best}; plots in {pdir}")
    return {"r2": r2, "r2_per_well": r2_well, "mean_r2": mean_r2, "rmse": rmse, "relative_rmse": nrmse,
            "mean_relative_rmse": mean_nrmse, "best_by_r2": best, "plots": pdir}


def build(hm_dir, log=print, true_mat=None, times=None, well_names=None):
    hm_dir = str(hm_dir)
    src = os.path.join(hm_dir, "PERCENTILE", "Posterior_Ensembles_percentile.joblib")
    if not os.path.exists(src):
        src = os.path.join(hm_dir, "Posterior_Ensembles_percentile.joblib")
    X = joblib.load(src)
    out = {}
    for m, name in enumerate(ORDER):
        d = {}
        for key, rk in (("PERM", "PERM_Reali"), ("PORO", "PORO_Reali"), ("FAULT", "FAULT_Reali")):
            if X.get(rk) is not None and m < np.asarray(X[rk]).shape[-1]:
                d[key] = _rock(X[rk], m)
        for key, sk in STATE_KEYS:
            if X.get(sk) is not None:
                d[key] = _state(key, np.asarray(X[sk])[m])
        if X.get("Simulated_data_plots") is not None:
            d["WELLS"] = np.asarray(np.asarray(X["Simulated_data_plots"])[m], np.float32)
        out[name] = d
    ch = os.path.join(hm_dir, "CHAMPION_RESERVOIR_MODEL", "CHAMPION_RESERVOIR_MODEL.pkl.gz")
    if os.path.exists(ch):
        with gzip.open(ch, "rb") as f:
            c = pickle.load(f)
        d = {k: _rock(c[k], 0) for k in ("PERM", "PORO", "FAULT") if k in c}
        for key, _ in STATE_KEYS:
            if key in c:
                d[key] = _state(key, np.asarray(c[key])[0])
        if "Simulated_data_plots" in c:
            d["WELLS"] = np.asarray(np.asarray(c["Simulated_data_plots"])[0], np.float32)
        out["CHAMPION"] = d
    out["meta"] = {"models": [k for k in out if k != "meta"], "source": src,
                   "units": {"PERM": "as the history match keeps it", "PRESSURE": "bar",
                             "WELLS": "WOPR | WWPR | WGPR, sm3/day"},
                   "layout": {"states": "(T, nx, ny, nz)", "WELLS": "(T, 3 N_pr)"}}
    for a, b in (("P10", "BEST"), ("P50", "MEAN")):
        if "PERM" in out[a] and "PERM" in out[b]:
            log(f"HM_MODELS: {a} vs {b} max |dPERM| = {float(np.max(np.abs(out[a]['PERM'] - out[b]['PERM']))):.4g}")
    if true_mat is not None:
        try:
            out["meta"].update(score_and_plot(out, np.asarray(true_mat, float), times, well_names, hm_dir, log))
        except Exception as ex:  # the file is still written; say why the plots are missing
            log(f"HM_MODELS: production plots not made: {type(ex).__name__}: {ex}")
    dst = os.path.join(hm_dir, "HM_MODELS.joblib")
    joblib.dump(out, dst, compress=3)
    log(f"HM_MODELS: {', '.join(out['meta']['models'])} -> {dst} ({os.path.getsize(dst) / 1e6:.1f} MB)")
    return dst
