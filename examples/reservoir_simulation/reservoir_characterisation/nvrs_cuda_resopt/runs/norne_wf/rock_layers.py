# SPDX-FileCopyrightText: Copyright (c) 2024 - 2027 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Author: Clement Etienam
#
# (user 2026-12-17) How close the history-matched rock is to the true Norne rock, layer by layer: 2-D SSIM and R2
# of PERM and PORO in each of the 22 layers (active cells only), and the 53 fault multipliers against the true
# MULTFLT (R2 of log10, correlation, factor error). Mean models of aREKI + 0.05 C_m (the winner) and aREKI without
# C_m. GPU (SSIM). Writes runs/norne_wf/reports/rock_layers.json and rock_layers.png.
import gzip
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = Path(__file__).resolve().parent
SUR = H.parent.parent / "surrogate"
RES = SUR / "RESULTS"
NX, NY, NZ = 46, 112, 22


def hm_root():
    for d in ("HM_RESULTS_store_during_placement", "HM_RESULTS_kept_by_bayes", "HM_RESULTS"):
        if (RES / d / "AREKI_CMS" / "MEAN_RESERVOIR_MODEL").exists():
            return RES / d
    sys.exit("no AREKI_CMS results found")


ROOT = hm_root()
MODELS = {"aREKI + 0.05 C_m": ROOT / "AREKI_CMS", "aREKI without C_m": ROOT}


def read_dat(path):
    v = []
    for x in Path(path).read_text().split():
        try:
            v.append(float(x))
        except ValueError:
            pass
    return np.asarray(v, float)


def true_faults():
    vals = []
    for line in (SUR / "simulator_data" / "multflt.dat").read_text().splitlines():
        m = re.match(r"\s*(\S+)\s+([-+0-9.eE]+)\s*/", line)
        if m:
            vals.append((m.group(1), float(m.group(2))))
    return vals


def load(d):
    with gzip.open(d / "MEAN_RESERVOIR_MODEL" / "MEAN_RESERVOIR_MODEL.pkl.gz", "rb") as h:
        x = pickle.load(h)
    return {k: np.asarray(x[k], float).ravel() for k in ("PERM", "PORO", "FAULT")}


def grid(v):
    return np.asarray(v, float).reshape((NX, NY, NZ), order="F")


def ssim2d(z, t, act, lo, hi, win=7):
    """2-D SSIM of one layer on the GPU, both scaled by the truth's range, box window, mean over active cells."""
    sh = lambda v: torch.tensor((v - lo) / max(hi - lo, 1e-12), dtype=torch.float32, device="cuda")[None, None]  # noqa: E731
    a, b = sh(z), sh(t)
    p = win // 2
    mu_a, mu_b = F.avg_pool2d(a, win, 1, p), F.avg_pool2d(b, win, 1, p)
    va = F.avg_pool2d(a * a, win, 1, p) - mu_a ** 2
    vb = F.avg_pool2d(b * b, win, 1, p) - mu_b ** 2
    cab = F.avg_pool2d(a * b, win, 1, p) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * cab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    m = torch.tensor(act, device="cuda")[None, None]
    return float(s[m].mean())


def r2(z, t):
    return float(1.0 - np.sum((z - t) ** 2) / max(np.sum((t - t.mean()) ** 2), 1e-30))


def main():
    T = {"PERM": grid(read_dat(SUR / "simulator_data" / "permx.dat")), "PORO": grid(read_dat(SUR / "simulator_data" / "porosity.dat"))}
    act3 = T["PORO"] != 0
    tf = true_faults()
    out = {"root": str(ROOT), "layers": list(range(1, NZ + 1)), "models": {}}
    for name, d in MODELS.items():
        m = load(d)
        res = {}
        for k in ("PERM", "PORO"):
            z, t = grid(m[k]), T[k]
            lo, hi = t[act3].min(), t[act3].max()
            ss, rr, n = [], [], []
            for l in range(NZ):
                a = act3[:, :, l]
                n.append(int(a.sum()))
                if a.sum() < 10:
                    ss.append(None); rr.append(None); continue
                ss.append(ssim2d(z[:, :, l], t[:, :, l], a, lo, hi))
                rr.append(r2(z[:, :, l][a], t[:, :, l][a]))
            res[k] = {"ssim": ss, "r2": rr, "active": n}
        f_t = np.array([v for _, v in tf])
        f_m = m["FAULT"][: len(f_t)]
        lt, lm = np.log10(f_t), np.log10(np.maximum(f_m, 1e-6))
        res["FAULT"] = {"names": [n_ for n_, _ in tf], "true": f_t.tolist(), "matched": f_m.tolist(),
                        "r2_log10": r2(lm, lt), "corr_log10": float(np.corrcoef(lm, lt)[0, 1]),
                        "median_factor": float(np.median(10 ** np.abs(lm - lt))),
                        "within_factor_2": int(np.sum(np.abs(lm - lt) <= np.log10(2.0))),
                        "within_factor_10": int(np.sum(np.abs(lm - lt) <= 1.0)), "n": int(len(f_t)),
                        "true_above_1": int(np.sum(f_t > 1.0))}
        out["models"][name] = res
    rep = H / "reports"
    rep.mkdir(exist_ok=True)
    (rep / "rock_layers.json").write_text(json.dumps(out, indent=1))

    cols = {"aREKI + 0.05 C_m": "#1f5fbf", "aREKI without C_m": "#b0b0b0"}
    # fig, ax = plt.subplots(3, 1, figsize=(16, 15))
    # (user 2026-12-17: "forget about the faults, just 2 plots") PERM and PORO only
    fig, ax = plt.subplots(2, 1, figsize=(16, 10))
    L = np.arange(1, NZ + 1)
    w = 0.4
    for i, k in enumerate(("PERM", "PORO")):
        for j, (name, res) in enumerate(out["models"].items()):
            v = [np.nan if x is None else x for x in res[k]["ssim"]]
            b = ax[i].bar(L + (j - 0.5) * w, v, w, color=cols[name], label=name)
            for rect, x in zip(b, v):
                if np.isfinite(x):
                    ax[i].text(rect.get_x() + rect.get_width() / 2, x + 0.01, f"{x:.2f}", ha="center", va="bottom",
                               rotation=90, fontsize=8)
        ax[i].set_ylim(0, 1.15)
        ax[i].set_xticks(L)
        ax[i].set_xlabel("layer")
        ax[i].set_ylabel("SSIM against the truth")
        ax[i].set_title(f"{k}: SSIM per layer, ensemble mean against the true field (1 = identical)", fontweight="bold")
        ax[i].legend(loc="upper right")
        ax[i].grid(axis="y", alpha=0.3)
    # fr = out["models"]["aREKI + 0.05 C_m"]["FAULT"]
    # f0 = out["models"]["aREKI without C_m"]["FAULT"]
    # x = np.arange(fr["n"])
    # ax[2].scatter(x, fr["true"], color="red", s=30, label="true", zorder=3)
    # ax[2].scatter(x, fr["matched"], color=cols["aREKI + 0.05 C_m"], s=24, marker="s", label="aREKI + 0.05 C_m")
    # ax[2].scatter(x, f0["matched"], color="#808080", s=18, marker="^", label="aREKI without C_m")
    # ax[2].set_yscale("log")
    # ax[2].set_xticks(x)
    # ax[2].set_xticklabels(fr["names"], rotation=90, fontsize=7)
    # ax[2].set_ylabel("fault multiplier")
    # ax[2].set_title(f"Fault multipliers: true (red) and matched. aREKI + 0.05 C_m: corr(log10) {fr['corr_log10']:.2f}, "
    #                 f"{fr['within_factor_10']}/{fr['n']} within 10x; without C_m: corr {f0['corr_log10']:.2f}, "
    #                 f"{f0['within_factor_10']}/{f0['n']} within 10x", fontweight="bold", fontsize=11)
    # ax[2].legend(loc="lower right")
    # ax[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(rep / "rock_layers.png", dpi=110)
    for name, res in out["models"].items():
        print(name)
        for k in ("PERM", "PORO"):
            s_ = [x for x in res[k]["ssim"] if x is not None]
            r_ = [x for x in res[k]["r2"] if x is not None]
            print(f"  {k}: SSIM per layer min {min(s_):.3f} median {np.median(s_):.3f} max {max(s_):.3f}; "
                  f"R2 per layer median {np.median(r_):.3f}")
        f = res["FAULT"]
        print(f"  FAULT: corr(log10) {f['corr_log10']:.3f}, R2(log10) {f['r2_log10']:.3f}, median factor {f['median_factor']:.2f}, "
              f"within 2x {f['within_factor_2']}/{f['n']}, within 10x {f['within_factor_10']}/{f['n']}, true > 1: {f['true_above_1']}")


if __name__ == "__main__":
    main()
