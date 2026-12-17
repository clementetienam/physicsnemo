# SPDX-FileCopyrightText: Copyright (c) 2024 - 2027 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Author: Clement Etienam
#
"""(user 2026-12-17) WOPR, WWPR, WGPR of the true model against the NVRS-CUDA runs of three history-matched means
(aREKI + 0.05 C_m, aREKI without C_m, SMC + C_m): field total and the three largest producers, distinct colours and
line styles. Truth red dots + thin red line; dashed black line at the end of the assimilated steps (200).
Writes surrogate/docs_figs/dec2026/hm_mean_rates.png (+ .pdf) and prints the pooled R2 per run and quantity.
    python runs/norne_wf/hm_mean_rates.py
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = Path(__file__).resolve().parent
SUR = H.parents[1] / "surrogate"
RES = SUR / "RESULTS"
OUT = SUR / "docs_figs" / "dec2026"
WELLS = ["B-1BH", "B-1H", "B-2H", "B-3H", "B-4BH", "B-4DH", "B-4H", "D-1CH", "D-1H", "D-2H", "D-3AH", "D-3BH",
         "D-4AH", "D-4H", "E-1H", "E-2AH", "E-2H", "E-3AH", "E-3CH", "E-3H", "E-4AH", "K-3H"]
Q = {"WOPR": ("BBL/DAY", 1 / 6.289811, "oil rate (sm$^3$/day)"), "WWPR": ("BBL/DAY", 1 / 6.289811, "water rate (sm$^3$/day)"),
     "WGPR": ("MSCF/DAY", 1000 / 35.314667, "gas rate (sm$^3$/day)")}


def hm_dir(tag):
    if tag == "INSIDE":
        return RES / "HM_RESULTS_INSIDE"
    for base in ("HM_RESULTS", "HM_RESULTS_store_during_placement"):
        if (RES / base / tag).exists():
            return RES / base / tag
    raise FileNotFoundError(tag)


def load(csv):
    df = pd.read_csv(csv)
    df = df[df.iloc[:, 0] > 0].reset_index(drop=True)
    t = df.iloc[:, 0].to_numpy(float)
    return t, {q: np.stack([df[f"{w}-{q}({u})"].to_numpy(float) * c for w in WELLS], 1) for q, (u, c, _) in Q.items()}


t, TRUE = load(SUR / "TRUE_MODEL_NVRS" / "RSM_FVM.csv")
RUNS = [("aREKI + 0.05 $C_M$", hm_dir("AREKI_CMS") / "COMPETITION/NVRS/aREKI_mean/RSM_FVM.csv", "#1f5fbf", "-", 1.3),
        ("aREKI, no $C_M$", hm_dir("INSIDE") / "COMPETITION/NVRS/aREKI_mean/RSM_FVM.csv", "#ff7f0e", "--", 1.1),
        ("SMC + $C_M$", hm_dir("SMC_CM") / "COMPETITION/NVRS/SMC_mean/RSM_FVM.csv", "#2ca02c", "-.", 1.1)]
SIM = {}
for name, csv, *_ in RUNS:
    tt, d = load(csv)
    n = min(len(tt), len(t))
    SIM[name] = {q: v[:n] for q, v in d.items()}
n = min(min(len(v["WOPR"]) for v in SIM.values()), len(t))
t = t[:n]
TRUE = {q: v[:n] for q, v in TRUE.items()}
T_ASSIM = t[min(199, n - 1)]
top = list(np.argsort(-TRUE["WOPR"].sum(0))[:3])  # the three largest producers by true cumulative oil

r2 = lambda y, p: 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)  # noqa: E731
for name in SIM:
    print(name.replace("$", ""), {q: round(float(r2(TRUE[q].ravel(), SIM[name][q].ravel())), 3) for q in Q})

plt.rcParams.update({"font.size": 11})
fig, axs = plt.subplots(3, 4, figsize=(17, 11), sharex=True)
for r, (q, (_, _, ylab)) in enumerate(Q.items()):
    cols = [("field total", TRUE[q].sum(1), {k: v[q].sum(1) for k, v in SIM.items()})] + \
           [(WELLS[w], TRUE[q][:, w], {k: v[q][:, w] for k, v in SIM.items()}) for w in top]
    for c, (title, y, sims) in enumerate(cols):
        ax = axs[r, c]
        # (user 2026-12-17: red too thick) thin line, small sparse dots, under the model lines
        ax.plot(t, y, color="red", lw=0.4, alpha=0.7, zorder=2)
        ax.plot(t, y, "o", color="red", ms=1.6, markevery=3, alpha=0.8, zorder=2, label="true")
        for name, _, col, ls, lw in RUNS:
            ax.plot(t, sims[name], color=col, ls=ls, lw=lw, label=name, zorder=3)
        ax.axvline(T_ASSIM, color="k", ls="--", lw=1.0)
        ax.set_title(f"{q}, {title}", fontsize=12, fontweight="bold")
        ax.grid(alpha=0.3)
        if c == 0:
            ax.set_ylabel(ylab)
        if r == 2:
            ax.set_xlabel("time (days)")
h, l = axs[0, 0].get_legend_handles_labels()
leg = fig.legend(h, l, loc="upper center", ncol=4, fontsize=13, frameon=False, markerscale=3)
for ln in leg.get_lines():
    ln.set_linewidth(2.5)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(OUT / "hm_mean_rates.png", dpi=110)
fig.savefig(OUT / "hm_mean_rates.pdf")
print("wrote", OUT / "hm_mean_rates.png", "wells", [WELLS[w] for w in top])
