"""Bayesian HM against aREKI (user 2026-12-17): the samplers run from the prior by bayes_hm.sh (SMC with pCN
moves, pCN-MCMC, random-walk MCMC; HM_RESULTS_{SMC,PCN,MCMC}) beside the aREKI history match on the same
forward (HM_RESULTS_INSIDE).  One HTML page, figures embedded: runs/norne_wf/reports/bayes.html, and the numbers
in surrogate/RESULTS/HM_BAYES/bayes.json.

Measures, over the 200 assimilated report steps unless said:
  data RMSE      ||g - d|| / n_d on the surrogate (best member, ensemble mean) and in NVRS-CUDA (one run each
                 of the best member and the mean), the HM's own unit
  R2             pooled over the 22 producers per rate, the posterior mean model's surrogate rates vs the truth
  coverage       fraction of nonzero true rates inside the posterior P10-P90 band (an 80 % band should hold
                 about 80 % of the data if the spread is right), history and forecast (steps 200-246) apart
  band width     mean P90 - P10 over the wells, relative to aREKI's
    python runs/norne_wf/bayes_hm_report.py        # WSL, physicsnemo venv
"""
import base64, io, json
from pathlib import Path
import numpy as np, pandas as pd, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = Path(__file__).resolve().parent
SUR = H.parents[1] / "surrogate"
RES = SUR / "RESULTS"
OUT = RES / "HM_BAYES"; OUT.mkdir(parents=True, exist_ok=True)
REP = H / "reports"; REP.mkdir(parents=True, exist_ok=True)
RUNS = [("aREKI", "INSIDE", "#2ca02c"), ("SMC", "SMC", "#1f5fbf"), ("SMC + model error", "SMC_ME", "#ff7f0e"),
        ("aREKI + model error", "AREKI_ME", "#e377c2"),
        ("SMC + C_m only", "SMC_CM", "#9467bd"),
        ("aREKI + C_m only", "AREKI_CM", "#8c564b"),
        ("SMC + C_m only, to t = 1", "SMC_CMT1", "#17becf"),
        ("aREKI + 0.05 C_m", "AREKI_CMS", "#bcbd22"),
        ("SMC + C_m, 25 temps, 5 bigger moves", "SMC_CMX", "#7f7f7f"),
        ("pCN", "PCN", "#9467bd"), ("MCMC", "MCMC", "#8c564b")]
def HD(tag):
    """(user 2026-12-17) a sampler's results in HM_RESULTS/<method>; aREKI in HM_RESULTS_INSIDE; older runs HM_RESULTS_<method>."""
    return RES / "HM_RESULTS" / tag if (RES / "HM_RESULTS" / tag / "HM_MODELS.joblib").exists() else RES / f"HM_RESULTS_{tag}"


RUNS = [r for r in RUNS if (HD(r[1]) / "HM_MODELS.joblib").exists()]
WELLS = ["B-1BH", "B-1H", "B-2H", "B-3H", "B-4BH", "B-4DH", "B-4H", "D-1CH", "D-1H", "D-2H", "D-3AH", "D-3BH",
         "D-4AH", "D-4H", "E-1H", "E-2AH", "E-2H", "E-3AH", "E-3CH", "E-3H", "E-4AH", "K-3H"]
Q = {"WOPR": ("BBL/DAY", 1 / 6.289811), "WWPR": ("BBL/DAY", 1 / 6.289811), "WGPR": ("MSCF/DAY", 1000 / 35.314667)}
df = pd.read_csv(SUR / "TRUE_MODEL_NVRS" / "RSM_FVM.csv"); df = df[df.iloc[:, 0] > 0].reset_index(drop=True)
t = df.iloc[:, 0].to_numpy(float)
TRUE = {q: np.stack([df[f"{w}-{q}({u})"].to_numpy(float) * c for w in WELLS], 1) for q, (u, c) in Q.items()}
NA = 200
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def W(M, k, q):
    j = list(Q).index(q)
    return np.asarray(M[k]["WELLS"], float)[:, 22 * j:22 * (j + 1)]


def r2(y, f):
    return 1 - np.sum((y - f) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-30)


def png(fig):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=110, bbox_inches="tight"); plt.close(fig)
    return "<img style='max-width:100%' src='data:image/png;base64," + base64.b64encode(b.getvalue()).decode() + "'>"


def hbar(panels, labels, cols, fmt=None, fig_w=15):
    """(user 2026-12-17: the vertical bars were muddled) one row per method, names on the left, best member
    (solid) and mean model (hatched) side by side, the value printed at each bar tip.
    panels: [(title, best_values, mean_values, log_x)]"""
    n = len(labels)
    fig, axs = plt.subplots(1, len(panels), figsize=(fig_w, 0.62 * n + 1.3), sharey=True)
    axs = np.atleast_1d(axs)
    y = np.arange(n)[::-1]
    h = 0.38
    for a, (ttl, vb, vm, logx) in zip(axs, panels):
        allv = [v for v in list(vb) + list(vm) if v is not None and np.isfinite(v)]
        for k, (vals, hatch) in enumerate(((vb, ""), (vm, "//"))):
            yy = y + (0.5 - k) * h
            vv = [np.nan if v is None else v for v in vals]
            a.barh(yy, vv, h, color=cols, hatch=hatch, edgecolor="k", lw=0.4)
            for yi, v in zip(yy, vv):
                if np.isfinite(v):
                    t = fmt(v) if fmt else (f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.3f}")
                    a.text(v, yi, (" " + t) if v >= 0 else (t + " "), va="center",
                           ha="left" if v >= 0 else "right", fontsize=8)
        if logx:
            a.set_xscale("log")
            if allv:
                a.set_xlim(min(allv) / 1.5, max(allv) * 8)
        elif allv:
            lo, hi = min(0.0, min(allv)), max(0.0, max(allv))
            a.set_xlim(lo - 0.28 * (hi - lo) * (lo < 0), hi + 0.28 * (hi - lo))
        a.set_title(ttl, fontsize=10)
        a.grid(axis="x", color="0.9", lw=0.6); a.set_axisbelow(True)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    axs[0].set_yticks(y, labels, fontsize=9)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor="0.75", edgecolor="k", label="best member"),
                        Patch(facecolor="0.75", edgecolor="k", hatch="//", label="mean model")],
               loc="upper center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return png(fig)


S = {}
for name, tag, col in RUNS:
    M = joblib.load(HD(tag) / "HM_MODELS.joblib")
    # c = json.load(open(HD(tag) / "COMPETITION" / "competition.json"))
    # (2026-12-17) a run without the competition stage has no competition.json (no NVRS-CUDA checks):
    # it is still shown, with "-" where the NVRS-CUDA numbers would be
    _cj = HD(tag) / "COMPETITION" / "competition.json"
    c = json.load(open(_cj)) if _cj.exists() else {}
    if not _cj.exists():
        print(f"  {name}: no competition.json (run without NVRS-CUDA checks); NVRS-CUDA columns left empty")
    rm = (c.get("rmse", {}).get("methods", {}) or {})
    rm = rm.get(name) or rm.get(name.split(" ")[0]) or (next(iter(rm.values())) if rm else {})
    nv = (c.get("overall_champion", {}) or {}).get("nvrs", {}) or {}
    s = dict(sur_best=rm.get("best"), sur_mean=rm.get("mean"), nvrs_best=nv.get("BEST", rm.get("nvrs")),
             nvrs_mean=nv.get("MEAN", (c.get("champion_mean", {}) or {}).get("nvrs")))
    for q in Q:
        y = TRUE[q]
        s[f"R2_{q}"] = float(r2(y[:NA].ravel(), W(M, "MEAN", q)[:NA].ravel()))
        lo, hi = np.minimum(W(M, "P10", q), W(M, "P90", q)), np.maximum(W(M, "P10", q), W(M, "P90", q))
        for lab, sl in (("hist", slice(0, NA)), ("fcst", slice(NA, None))):
            m = y[sl] > 0
            s[f"cov_{q}_{lab}"] = float(np.mean((y[sl][m] >= lo[sl][m]) & (y[sl][m] <= hi[sl][m]))) if m.any() else None
        s[f"width_{q}"] = float(np.mean(hi[:NA] - lo[:NA]))
    tr = HD(tag) / "COMPETITION" / f"{name.split(' ')[0]}_trace.json"
    s["trace"] = json.load(open(tr)) if tr.exists() else None
    # (user 2026-12-17) the cost: misfit Phi = 1/2 ||Cd^-1/2 (G - d)||^2 and the data RMSE, prior and posterior
    mm = ((c.get("methods", {}) or {}).get(name) or (c.get("methods", {}) or {}).get(name.split(" ")[0]) or next(iter((c.get("methods", {}) or {}).values()), {})) or {}
    s["phi_best"], s["phi_mean"] = mm.get("best"), mm.get("mean")
    s["phi_prior_best"], s["phi_prior_mean"] = (c.get("prior", {}) or {}).get("best"), (c.get("prior", {}) or {}).get("mean")
    s["rmse_prior_best"] = ((c.get("rmse", {}) or {}).get("prior", {}) or {}).get("best")
    s["rmse_prior_mean"] = ((c.get("rmse", {}) or {}).get("prior", {}) or {}).get("mean")
    S[name] = dict(stats=s, M=M, col=col)

for name in S:  # band width relative to aREKI
    for q in Q:
        if "aREKI" in S:
            S[name]["stats"][f"width_rel_{q}"] = S[name]["stats"][f"width_{q}"] / max(S["aREKI"]["stats"][f"width_{q}"], 1e-30)
json.dump({k: {a: b for a, b in v["stats"].items() if a != "trace"} for k, v in S.items()},
          open(OUT / "bayes.json", "w"), indent=1)

names = list(S)
f = lambda v, d=4: "-" if v is None else f"{v:.{d}f}"  # noqa: E731
rows = "".join(
    f"<tr><td><b>{n}</b></td><td>{f(S[n]['stats']['sur_best'])}</td><td>{f(S[n]['stats']['sur_mean'])}</td>"
    f"<td>{f(S[n]['stats']['nvrs_best'])}</td><td>{f(S[n]['stats']['nvrs_mean'])}</td>"
    + "".join(f"<td>{f(S[n]['stats'][f'R2_{q}'], 3)}</td>" for q in Q)
    + "".join(f"<td>{f(S[n]['stats'][f'cov_{q}_hist'], 2)} / {f(S[n]['stats'][f'cov_{q}_fcst'], 2)}</td>" for q in Q)
    + "</tr>" for n in names)

# bars: NVRS-CUDA data RMSE of the best member and the mean (values at the tips)
# fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
# for a, key, ttl in ((ax[0], "nvrs", "NVRS-CUDA data RMSE"), (ax[1], "sur", "Surrogate data RMSE")):
#     x = np.arange(len(names)); w = 0.38
#     for k, (lab, hatch) in enumerate((("best", ""), ("mean", "//"))):
#         v = [S[n]["stats"][f"{key}_{lab}"] or 0 for n in names]
#         b = a.bar(x + (k - 0.5) * w, v, w, color=[S[n]["col"] for n in names], hatch=hatch, edgecolor="k", lw=0.4,
#                   label=f"{lab} {'member' if lab == 'best' else 'model'}")
#         a.bar_label(b, fmt="%.3f", fontsize=7, padding=1)
#     a.set_xticks(x, names); a.set_title(ttl); a.legend(frameon=False, fontsize=7)
# fig_bars = png(fig)
fig_bars = hbar([(ttl, [S[n]["stats"][f"{key}_best"] for n in names], [S[n]["stats"][f"{key}_mean"] for n in names], False)
                 for key, ttl in (("nvrs", "NVRS-CUDA data RMSE"), ("sur", "surrogate data RMSE"))],
                names, [S[n]["col"] for n in names], fig_w=12)

# SMC trace
fig_trace = ""
if "SMC" in S and S["SMC"]["stats"]["trace"]:
    T = S["SMC"]["stats"]["trace"]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3))
    k = np.arange(len(T["temps"]))
    ax[0].semilogy(k[1:], np.maximum(T["temps"][1:], 1e-12), "o-", color="#1f5fbf"); ax[0].set_title("temperature t"); ax[0].set_xlabel("stage")
    ax[1].plot(k[1:], T["ess"], "o-", color="#1f5fbf", label="ESS before resampling")
    ax[1].set_title("effective sample size"); ax[1].set_xlabel("stage")
    a2 = ax[1].twinx(); a2.plot(k[1:], T["accept"], "s--", color="#d97a1a"); a2.set_ylabel("pCN acceptance", color="#d97a1a"); a2.set_ylim(0, 1)
    ax[2].semilogy(np.arange(len(T["mean_phi"])), T["mean_phi"], "o-", color="#1f5fbf"); ax[2].set_title(r"mean $\Phi$ of the particles"); ax[2].set_xlabel("stage")
    fig_trace = png(fig)

# WOPR fans at four producers, one row per method
SHOW = ["D-1CH", "D-3AH", "D-4H", "E-1H"]
fig, axs = plt.subplots(len(names), 4, figsize=(12, 2.3 * len(names)), sharex=True, squeeze=False)
for r, n in enumerate(names):
    M, col = S[n]["M"], S[n]["col"]
    for j, w in enumerate(SHOW):
        a = axs[r, j]; i = WELLS.index(w)
        lo, hi = W(M, "P10", "WOPR")[:, i], W(M, "P90", "WOPR")[:, i]
        a.fill_between(t, np.minimum(lo, hi), np.maximum(lo, hi), color=col, alpha=0.35, lw=0)
        a.plot(t, W(M, "PRIOR", "WOPR")[:, i], color="0.5", lw=0.7)
        a.plot(t, W(M, "P50", "WOPR")[:, i], color=col, lw=1)
        a.plot(t, TRUE["WOPR"][:, i], "-o", color="red", lw=0.3, ms=1.2)
        a.axvline(t[NA - 1], color="k", ls="--", lw=0.6)
        if r == 0:
            a.set_title(w)
    axs[r, 0].set_ylabel(f"{n}\nWOPR (sm3/day)")
fig_fan = png(fig)

# (user 2026-12-17) aREKI mean against SMC mean: permeability beside the truth, and the three rates of every
# producer with three curves each (true data, aREKI mean, SMC mean)
import gzip, pickle, sys
CMP = [n for n in ("aREKI", "SMC", "SMC + model error", "aREKI + model error", "SMC + C_m only", "aREKI + C_m only", "SMC + C_m only, to t = 1", "aREKI + 0.05 C_m", "SMC + C_m, 25 temps, 5 bigger moves") if n in S]
TAGS = dict((r[0], r[1]) for r in RUNS)


def mean_rock(n):
    for sub in ("MEAN_RESERVOIR_MODEL", "MEAN_CHAMPION_RESERVOIR_MODEL"):
        f = HD(TAGS[n]) / sub / f"{sub}.pkl.gz"
        if f.exists():
            with gzip.open(f, "rb") as h:
                return np.asarray(pickle.load(h)["PERM"], float).ravel()
    return None


fig_perm = ""
try:
    sys.path.insert(0, str(H / "viz")); import norne3d
    nx, ny, nz = 46, 112, 22
    with gzip.open(SUR / "data" / "static.pkl.gz", "rb") as h:
        act = np.asarray(pickle.load(h)["ensemble"])[:, 0] != 0
    vals = []
    kt = np.array([float(x) for x in (SUR / "simulator_data" / "permx.dat").read_text().split()
                   if x.replace(".", "", 1).replace("e", "", 1).replace("E", "", 1).replace("-", "", 1).replace("+", "", 1).isdigit()])
    if kt.size >= nx * ny * nz:
        vals.append(("PERM True", kt[:nx * ny * nz]))
    for n in CMP:
        v = mean_rock(n)
        if v is not None and v.size == nx * ny * nz:
            vals.append((f"PERM {n} mean", v))
    fields = []
    for lab, v in vals:
        v = np.array(v, float); v[~act] = np.nan
        fields.append((lab, "jet", v.reshape((nx, ny, nz), order="F")))
    if fields:
        fp = OUT / "PERM_AREKI_SMC.png"
        norne3d.rock_grid(str(fp), "PERM (mD): true, " + ", ".join(f"{n} mean" for n in CMP), fields, ncols=(2 if len(fields) == 4 else 3 if len(fields) >= 5 else len(fields)), shared=True, unit="mD")
        # norne3d relabels every later Matplotlib text ("NVRS-CUDA" -> "surrogate", for its compare panels):
        # switch that off, or the NVRS-CUDA panels below are titled "surrogate"
        import ablation_compare as _ac
        _ac._RELABEL[:] = []
        fig_perm = "<img style='max-width:100%' src='data:image/png;base64," + base64.b64encode(fp.read_bytes()).decode() + "'>"
except Exception as ex:
    fig_perm = f"<p>Permeability figure not made ({type(ex).__name__}: {ex}).</p>"

# (user 2026-12-17) R2 and SSIM of PERM and PORO against the true model, every run's mean model and best member
def read_rock(n, which):
    sub = {"MEAN": "MEAN_RESERVOIR_MODEL", "BEST": "BEST_RESERVOIR_MODEL"}[which]
    f = HD(TAGS[n]) / sub / f"{sub}.pkl.gz"
    if not f.exists():
        return None
    with gzip.open(f, "rb") as h:
        d = pickle.load(h)
    return {k: np.asarray(d[k], float).ravel() for k in ("PERM", "PORO") if k in d}


def read_dat(path):
    v = []
    for x in Path(path).read_text().split():
        try:
            v.append(float(x))
        except ValueError:
            pass
    return np.asarray(v, float)


def ssim3d(z, t, win=7):
    """3-D SSIM on the GPU, as the HM's champion rule (competition.rock_ssim): both fields scaled by the
    truth's range, box window, mean over active cells (truth nonzero)."""
    import torch
    import torch.nn.functional as F
    nx_, ny_, nz_ = 46, 112, 22
    act_ = t != 0
    lo, hi = t[act_].min(), t[act_].max()
    sh = lambda v: torch.tensor(((v - lo) / max(hi - lo, 1e-12)).reshape((nx_, ny_, nz_), order="F"),  # noqa: E731
                                dtype=torch.float32, device="cuda")[None, None]
    a, b = sh(z), sh(t)
    p = win // 2
    mu_a, mu_b = F.avg_pool3d(a, win, 1, p), F.avg_pool3d(b, win, 1, p)
    va = F.avg_pool3d(a * a, win, 1, p) - mu_a ** 2
    vb = F.avg_pool3d(b * b, win, 1, p) - mu_b ** 2
    cab = F.avg_pool3d(a * b, win, 1, p) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s_ = ((2 * mu_a * mu_b + c1) * (2 * cab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    m = torch.tensor(act_.reshape((nx_, ny_, nz_), order="F"), device="cuda")[None, None]
    return float(s_[m].mean())


ROCK = {}
rock_html, fig_rock = "", ""
try:
    TR = {"PERM": read_dat(SUR / "simulator_data" / "permx.dat"), "PORO": read_dat(SUR / "simulator_data" / "porosity.dat")}
    for n in CMP:
        ROCK[n] = {}
        for which in ("MEAN", "BEST"):
            r = read_rock(n, which) or {}
            for k in ("PERM", "PORO"):
                t_, z_ = TR[k], r.get(k)
                if z_ is None or z_.size != t_.size:
                    continue
                a_ = t_ != 0
                ROCK[n][(k, which, "R2")] = float(r2(t_[a_], z_[a_]))
                ROCK[n][(k, which, "SSIM")] = float(ssim3d(z_, t_))
    g = lambda n, k, w, m: ROCK.get(n, {}).get((k, w, m))  # noqa: E731
    rows_r = "".join(f"<tr><td>{n}</td>" + "".join(f"<td>{f(g(n, k, w, m), 3)}</td>" for k in ("PERM", "PORO")
                                                    for m in ("R2", "SSIM") for w in ("MEAN", "BEST")) + "</tr>" for n in CMP)
    rock_html = ("<table><tr><th rowspan=2>method</th><th colspan=2>PERM R<sup>2</sup></th><th colspan=2>PERM SSIM</th>"
                 "<th colspan=2>PORO R<sup>2</sup></th><th colspan=2>PORO SSIM</th></tr><tr>"
                 + "<th>mean model</th><th>best member</th>" * 4 + "</tr>" + rows_r + "</table>")
    fig_rock = hbar([(f"{k} {'R²' if m == 'R2' else 'SSIM'}", [g(n, k, "BEST", m) for n in CMP],
                      [g(n, k, "MEAN", m) for n in CMP], False)
                     for k in ("PERM", "PORO") for m in ("R2", "SSIM")], CMP, [S[n]["col"] for n in CMP], fig_w=17)
    print("rock against the truth (mean | best):")
    for n in CMP:
        print(f"  {n:26s} " + "  ".join(f"{k} {m} {f(g(n, k, 'MEAN', m), 3)} | {f(g(n, k, 'BEST', m), 3)}"
                                          for k in ("PERM", "PORO") for m in ("R2", "SSIM")))
except Exception as ex:
    rock_html = f"<p>Rock comparison not made ({type(ex).__name__}: {ex}).</p>"

# (user 2026-12-17) the winner.  Real case (no truth): NVRS-CUDA data RMSE alone.  This twin experiment (truth
# known): NVRS-CUDA data RMSE and the rock against the truth, R2 and SSIM of PERM and PORO.  Each run is scored
# on its champion, the one of best member and mean model with the lower NVRS-CUDA data RMSE (the model that
# goes to placement).  Rank of the data RMSE + rank of the rock (sum of the four rock ranks); ties to the lower
# data RMSE.  Runs without an NVRS-CUDA check are listed but not ranked.
win_html = ""
WINNER = None
try:
    cand = []
    for n in CMP:
        st = S[n]["stats"]
        nb, nm = st.get("nvrs_best"), st.get("nvrs_mean")
        if nb is None and nm is None:
            continue
        w_ = "MEAN" if (nm is not None and (nb is None or nm <= nb)) else "BEST"
        rk = {m: ROCK.get(n, {}).get(k_) for m, k_ in (("PERM R2", ("PERM", w_, "R2")), ("PERM SSIM", ("PERM", w_, "SSIM")),
                                                       ("PORO R2", ("PORO", w_, "R2")), ("PORO SSIM", ("PORO", w_, "SSIM")))}
        cand.append(dict(n=n, which=w_, rmse=(nm if w_ == "MEAN" else nb), **rk))
    if cand:
        def ranks(vals, low_best):
            o = sorted(range(len(vals)), key=lambda i: np.inf if vals[i] is None else (vals[i] if low_best else -vals[i]))
            r = [0] * len(vals)
            for pos, i in enumerate(o):
                r[i] = pos + 1
            return r
        r_d = ranks([c["rmse"] for c in cand], True)
        rock_sum = [0] * len(cand)
        for m in ("PERM R2", "PERM SSIM", "PORO R2", "PORO SSIM"):
            for i, r_ in enumerate(ranks([c[m] for c in cand], False)):
                rock_sum[i] += r_
        r_r = ranks(rock_sum, True)
        for i, c in enumerate(cand):
            c.update(r_data=r_d[i], rock_sum=rock_sum[i], r_rock=r_r[i], total=r_d[i] + r_r[i])
        # cand.sort(key=lambda c: (c["total"], c["rmse"]))
        # (user 2026-12-17) scores, not ranks: ranks hid how far apart the values were. Each measure min-max scaled
        # to 0..1 across the runs (1 = best); rock = mean of its four scores; total = (data + rock) / 2, highest wins.
        def mm(vals, low_best):
            v = np.array([np.nan if x is None else x for x in vals], float)
            lo, hi = np.nanmin(v), np.nanmax(v)
            sc = np.ones_like(v) if hi - lo < 1e-12 else ((hi - v) if low_best else (v - lo)) / (hi - lo)
            return np.nan_to_num(sc, nan=0.0)
        s_d = mm([c["rmse"] for c in cand], True)
        s_r = np.mean([mm([c[m] for c in cand], False) for m in ("PERM R2", "PERM SSIM", "PORO R2", "PORO SSIM")], 0)
        for i, c in enumerate(cand):
            c.update(s_data=float(s_d[i]), s_rock=float(s_r[i]), score=float(0.5 * s_d[i] + 0.5 * s_r[i]))
        cand.sort(key=lambda c: (-c["score"], c["rmse"]))
        WINNER = cand[0]
        real = min(cand, key=lambda c: c["rmse"])
        _HL = " style='font-weight:bold;background:#eef7ee'"
        rows_w = "".join(
            "<tr" + (_HL if c is WINNER else "") + f"><td>{c['n']}</td>"
            f"<td>{'mean model' if c['which'] == 'MEAN' else 'best member'}</td><td>{f(c['rmse'], 4)}</td>"
            + "".join(f"<td>{f(c[m], 3)}</td>" for m in ("PERM R2", "PERM SSIM", "PORO R2", "PORO SSIM"))
            # + f"<td>{c['r_data']}</td><td>{c['r_rock']}</td><td>{c['total']}</td></tr>" for c in cand)
            + f"<td>{c['s_data']:.2f}</td><td>{c['s_rock']:.2f}</td><td>{c['score']:.2f}</td></tr>" for c in cand)
        unchecked = [n for n in CMP if n not in [c["n"] for c in cand]]
        win_html = ("<table><tr><th>method</th><th>champion</th><th>NVRS-CUDA data RMSE</th><th>PERM R<sup>2</sup></th>"
                    "<th>PERM SSIM</th><th>PORO R<sup>2</sup></th><th>PORO SSIM</th><th>score, data</th><th>score, rock</th>"
                    "<th>total score</th></tr>" + rows_w + "</table>"
                    f"<p><b>Winner (twin experiment, data and rock): {WINNER['n']}</b>, its "
                    f"{'mean model' if WINNER['which'] == 'MEAN' else 'best member'}. "
                    f"On NVRS-CUDA data RMSE alone (the real-case rule, no truth): <b>{real['n']}</b> "
                    f"({f(real['rmse'], 4)}).</p>"
                    + (f"<p>Not ranked yet (no NVRS-CUDA check): {', '.join(unchecked)}.</p>" if unchecked else ""))
        print(f"winner (data + rock): {WINNER['n']} ({WINNER['which']}); on NVRS-CUDA RMSE alone: {real['n']}")
except Exception as ex:
    win_html = f"<p>Winner not ranked ({type(ex).__name__}: {ex}).</p>"

CCOL = {"aREKI": "#2ca02c", "SMC": "#1f5fbf", "SMC + model error": "#ff7f0e", "aREKI + model error": "#e377c2", "SMC + C_m only": "#9467bd", "aREKI + C_m only": "#8c564b", "SMC + C_m only, to t = 1": "#17becf", "aREKI + 0.05 C_m": "#bcbd22", "SMC + C_m, 25 temps, 5 bigger moves": "#7f7f7f"}
_CN = {"aREKI": "green", "SMC": "blue", "SMC + model error": "orange", "aREKI + model error": "pink", "SMC + C_m only": "purple", "aREKI + C_m only": "brown", "SMC + C_m only, to t = 1": "cyan", "aREKI + 0.05 C_m": "olive", "SMC + C_m, 25 temps, 5 bigger moves": "grey"}
_leg = "true data (red), " + ", ".join(f"{n} mean ({_CN[n]})" for n in CMP)
QU = {"WOPR": "sm3/day", "WWPR": "sm3/day", "WGPR": "sm3/day"}
fig_rates = {}
for q in Q:
    fig, axs = plt.subplots(4, 6, figsize=(17, 10.5), sharex=True)
    for i, w in enumerate(WELLS):
        a = axs.flat[i]
        a.plot(t, TRUE[q][:, i], "-", color="red", lw=0.4)
        a.plot(t, TRUE[q][:, i], "o", color="red", ms=1.6, label="True data")
        for n in CMP:
            a.plot(t, W(S[n]["M"], "MEAN", q)[:, i], color=CCOL[n], lw=1.3, label=f"{n} mean")
        a.axvline(t[NA - 1], color="k", ls="--", lw=0.7)
        a.set_title(w, fontsize=9, fontweight="bold")
        a.tick_params(labelsize=7)
    for a in list(axs.flat)[len(WELLS):]:
        a.axis("off")
    for a in axs[:, 0]:
        a.set_ylabel(f"{q} ({QU[q]})", fontsize=8)
    for a in axs[-1, :]:
        a.set_xlabel("days", fontsize=8)
    h_, l_ = axs.flat[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower right", bbox_to_anchor=(0.97, 0.08), fontsize=11, frameon=False)
    fig.suptitle(f"{q}: true data, " + ", ".join(f"{n} mean" for n in CMP) + " per producer (dashed line ends the history)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / f"{q}_AREKI_SMC.png", dpi=110)
    fig_rates[q] = png(fig)

# cost table: one row for the prior, then each method's best member and mean model
def g(v, d=4):
    return "-" if v is None else (f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.{d}f}")


def red(a_, b_):
    return "-" if a_ is None or b_ is None or not a_ else f"{100 * (1 - b_ / a_):.1f} %"


_p = S[names[0]]["stats"] if names else {}
crow = (f"<tr><td><b>Prior</b></td><td>{g(_p.get('phi_prior_best'))}</td><td>{g(_p.get('phi_prior_mean'))}</td>"
        f"<td>{g(_p.get('rmse_prior_best'))}</td><td>{g(_p.get('rmse_prior_mean'))}</td><td>-</td><td>-</td><td>-</td><td>-</td></tr>")
for n in names:
    st = S[n]["stats"]
    crow += (f"<tr><td><b>{n}</b></td><td>{g(st.get('phi_best'))}</td><td>{g(st.get('phi_mean'))}</td>"
             f"<td>{g(st.get('sur_best'))}</td><td>{g(st.get('sur_mean'))}</td>"
             f"<td>{g(st.get('nvrs_best'))}</td><td>{g(st.get('nvrs_mean'))}</td>"
             f"<td>{red(st.get('phi_prior_best'), st.get('phi_best'))}</td><td>{red(st.get('rmse_prior_mean'), st.get('sur_mean'))}</td></tr>")
cost_table = ("<table><tr><th rowspan=2>model</th><th colspan=2>data misfit &Phi; (surrogate)</th>"
              "<th colspan=2>data RMSE (surrogate)</th><th colspan=2>data RMSE (NVRS-CUDA)</th><th colspan=2>reduction from the prior</th></tr>"
              "<tr><th>best member</th><th>mean model</th><th>best member</th><th>mean model</th><th>best member</th><th>mean model</th>"
              "<th>&Phi; best</th><th>RMSE mean</th></tr>" + crow + "</table>"
              "<p>&Phi; = &frac12;&Vert;C<sub>d</sub><sup>&minus;1/2</sup>(G &minus; d)&Vert;&sup2; over the 200 history steps; "
              "data RMSE = &Vert;g &minus; d&Vert; / n<sub>d</sub> in the HM's scaled units. Lower is better in every column.</p>")
# the same numbers as bars, values at the tips
# fig, ax = plt.subplots(1, 3, figsize=(13, 3.3))
fig, ax = plt.subplots(1, 3, figsize=(13, 3.3)); plt.close(fig)  # (the old vertical bars, kept below as comments)
lab = ["Prior"] + names
_cost_panels = []
cols = ["0.6"] + [S[n]["col"] for n in names]
for a_, ttl, vb, vm, logy in (
        (ax[0], "misfit Φ (surrogate)", [_p.get("phi_prior_best")] + [S[n]["stats"].get("phi_best") for n in names],
         [_p.get("phi_prior_mean")] + [S[n]["stats"].get("phi_mean") for n in names], True),
        (ax[1], "data RMSE (surrogate)", [_p.get("rmse_prior_best")] + [S[n]["stats"].get("sur_best") for n in names],
         [_p.get("rmse_prior_mean")] + [S[n]["stats"].get("sur_mean") for n in names], False),
        (ax[2], "data RMSE (NVRS-CUDA)", [None] + [S[n]["stats"].get("nvrs_best") for n in names],
         [None] + [S[n]["stats"].get("nvrs_mean") for n in names], False)):
    pass  # _cost_panels made before the loop
    _cost_panels.append((ttl, vb, vm, logy))
    # x = np.arange(len(lab)); w = 0.38
    # for k_, (vals, hatch, ll) in enumerate(((vb, "", "best member"), (vm, "//", "mean model"))):
    #     b_ = a_.bar(x + (k_ - 0.5) * w, [v or 0 for v in vals], w, color=cols, hatch=hatch, edgecolor="k", lw=0.4, label=ll)
    #     a_.bar_label(b_, labels=[("" if v is None else (f"{v:,.0f}" if v >= 1000 else f"{v:.3f}")) for v in vals], fontsize=7, padding=1)
    # if logy:
    #     a_.set_yscale("log")
    # a_.set_xticks(x, lab); a_.set_title(ttl); a_.legend(frameon=False, fontsize=7)
# fig_cost = png(fig)
fig_cost = hbar(_cost_panels, lab, cols)
print("cost table:")
print(f"  {'model':8s} {'Phi best':>12s} {'Phi mean':>12s} {'RMSE best':>10s} {'RMSE mean':>10s} {'NVRS best':>10s} {'NVRS mean':>10s}")
print(f"  {'Prior':8s} {g(_p.get('phi_prior_best')):>12s} {g(_p.get('phi_prior_mean')):>12s} {g(_p.get('rmse_prior_best')):>10s} {g(_p.get('rmse_prior_mean')):>10s} {'-':>10s} {'-':>10s}")
for n in names:
    st = S[n]["stats"]
    print(f"  {n:8s} {g(st.get('phi_best')):>12s} {g(st.get('phi_mean')):>12s} {g(st.get('sur_best')):>10s} {g(st.get('sur_mean')):>10s} {g(st.get('nvrs_best')):>10s} {g(st.get('nvrs_mean')):>10s}")

# (user 2026-12-17) the model error itself: what SMC + model error assumes about the surrogate
me_html = ""
_mef = RES / "MODEL_ERROR" / "model_error.json"
if _mef.exists():
    MJ = json.load(open(_mef))
    rws = MJ.get("rows", [])
    trs = "".join(f"<tr><td>{r_['source']}</td><td>{r_['member']}</td><td>{r_['nvrs']:.4f}</td><td>{r_['surrogate']:.4f}</td>"
                  f"<td><b>{r_['gap']:.4f}</b></td></tr>" for r_ in rws)
    sv = np.asarray(MJ.get("sv", []), float)
    share = (sv ** 2 / max(np.sum(sv ** 2), 1e-300)) if sv.size else sv
    summ = [("residuals used (NVRS-CUDA vs surrogate)", f"{MJ.get('n_residuals')} ({sum(r_['source'] == 'held-out' for r_ in rws)} held-out members, "
             f"{sum(r_['source'] == 'prior' for r_ in rws)} prior members)"),
            ("data points n<sub>d</sub>", f"{MJ.get('n_d')}"),
            ("bias b, size (data RMSE units)", f"{MJ.get('bias_rmse', 0):.4f}"),
            ("model-error spread, RMS per datum", f"{MJ.get('resid_rms', 0):.4g}"),
            ("data-noise spread, RMS per datum", f"{MJ.get('noise_rms', 0):.4g}"),
            ("model-error variance / noise variance", f"{MJ.get('var_ratio', 0):.3g} x"),
            ("C<sub>m</sub>", f"{MJ.get('shrink', 0.5):.2f} diagonal + {1 - MJ.get('shrink', 0.5):.2f} rank-{max(len(sv), 1)} (Woodbury)"),
            ("prior misfit &Phi;, median, C<sub>d</sub> alone", f"{MJ.get('phi_prior_cd') or 0:,.0f}"),
            ("prior misfit &Phi;, median, C<sub>d</sub> + C<sub>m</sub>", f"{MJ.get('phi_prior_me') or 0:,.0f}")]
    stab = "".join(f"<tr><td>{a_}</td><td>{b_}</td></tr>" for a_, b_ in summ)
    # (user 2026-12-17: the 2-panel version was muddled) two full-width charts, legend above, values at the tips
    fig_me = ""
    if rws:
        lab_ = [f"{'held-out' if r_['source'] == 'held-out' else 'prior'} {r_['member']}" for r_ in rws]
        x_ = np.arange(len(rws)); w_ = 0.28
        fig, ax = plt.subplots(figsize=(max(9, 0.95 * len(rws) + 2), 4.2))
        for k_, (key_, col_, ll_) in enumerate((("nvrs", "#555555", "NVRS-CUDA vs data"),
                                                 ("surrogate", "#1f5fbf", "surrogate vs data"),
                                                 ("gap", "#ff7f0e", "NVRS-CUDA vs surrogate (the model error)"))):
            v_ = [r_[key_] for r_ in rws]
            b_ = ax.bar(x_ + (k_ - 1) * w_, v_, w_ * 0.92, color=col_, label=ll_)
            ax.bar_label(b_, fmt="%.3f", fontsize=7, padding=2, rotation=90)
        ax.set_ylim(0, 1.22 * max(max(r_[k] for k in ("nvrs", "surrogate", "gap")) for r_ in rws))
        ax.set_xticks(x_, lab_, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("data RMSE")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", lw=0.4, alpha=0.4)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=9)
        fig.tight_layout()
        fig_me += png(fig)
    if sv.size:
        fig, ax = plt.subplots(figsize=(9, 3.2))
        b_ = ax.bar(np.arange(1, sv.size + 1), 100 * share, color="#ff7f0e", width=0.7)
        ax.bar_label(b_, fmt="%.0f%%", fontsize=8, padding=2)
        ax.set_ylim(0, 1.18 * 100 * float(np.max(share)))
        ax.set_xticks(np.arange(1, sv.size + 1))
        ax.set_xlabel("direction of C_m, largest first"); ax.set_ylabel("share of model-error variance (%)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", lw=0.4, alpha=0.4)
        fig.tight_layout()
        fig_me += "<p>How many independent directions the surrogate error spreads over (a few large bars: the error is concentrated; a flat profile: it is spread out).</p>" + png(fig)
    me_html = (f"<h3>Model error: what SMC + model error assumes about the surrogate</h3>"
               f"<p>d = G<sub>surrogate</sub>(m) + e<sub>model</sub> + &epsilon;, e<sub>model</sub> ~ N(b, C<sub>m</sub>), &epsilon; ~ N(0, C<sub>d</sub>). "
               f"b and C<sub>m</sub> come from NVRS-CUDA minus surrogate on members the surrogate was not trained on; the sampler's misfit is "
               f"&Phi; = &frac12;(d &minus; G &minus; b)<sup>T</sup>(C<sub>d</sub> + C<sub>m</sub>)<sup>&minus;1</sup>(d &minus; G &minus; b).</p>"
               f"<table>{stab}</table><br><table><tr><th>source</th><th>member</th><th>NVRS-CUDA vs data</th><th>surrogate vs data</th>"
               f"<th>NVRS-CUDA vs surrogate</th></tr>{trs}</table>{fig_me}")

note = ""
if "SMC" in S and S["SMC"]["stats"]["trace"]:
    note = f"<p><b>SMC:</b> {S['SMC']['stats']['trace'].get('note', '')}; {S['SMC']['stats']['trace'].get('n_forward', '?')} surrogate forwards, {S['SMC']['stats']['trace'].get('secs', 0) / 60:.0f} min.</p>"
html = f"""<!doctype html><meta charset="utf-8"><title>Bayesian HM against aREKI</title>
<style>body{{font-family:Segoe UI,Arial;margin:18px;max-width:1250px}} table{{border-collapse:collapse;font-size:13px}}
td,th{{border:1px solid #ccc;padding:4px 8px;text-align:right}} td:first-child{{text-align:left}} th{{background:#f2f2f2}}</style>
<h2>Bayesian history matching from the prior against aREKI</h2>
<p>All methods use the same surrogate forward (Inside well models), data (WOPR, WWPR, WGPR of 22 producers, report steps 1-200),
noise C<sub>d</sub>, prior ensemble (200 members) and permeability floor. The samplers work in the prior-ensemble subspace, where the
prior is N(0, I). Posterior &pi;(&xi;) &prop; N(&xi;; 0, I) exp(&minus;&Phi;(&xi;)), &Phi; = &frac12;&Vert;C<sub>d</sub><sup>&minus;1/2</sup>(G(&xi;) &minus; d)&Vert;&sup2;.</p>
{note}
<h3>Which method wins</h3>
<p>A real field has no true rock, so there the winner is the lowest NVRS-CUDA data RMSE. In this twin experiment the true
rock is known, so each run is also scored on how close its PERM and PORO are to the truth (R<sup>2</sup> and 3-D SSIM).
Each run is judged on its champion (best member or mean model, whichever has the lower NVRS-CUDA data RMSE). Every measure is
scaled from 0 (worst run) to 1 (best run), so the size of the gaps counts, not only the order: the data score comes from the
NVRS-CUDA data RMSE, the rock score is the mean of the four rock scores, and the total is their average. The highest total
wins, ties to the lower data RMSE.</p>{win_html}
<h3>Cost: data misfit and data RMSE, prior and posterior</h3>{cost_table}{fig_cost}
{me_html}
<h3>Summary</h3>
<table><tr><th rowspan=2>method</th><th colspan=2>surrogate data RMSE</th><th colspan=2>NVRS-CUDA data RMSE</th><th colspan=3>history R<sup>2</sup>, mean model</th><th colspan=3>P10-P90 coverage, history / forecast</th></tr>
<tr><th>best</th><th>mean</th><th>best</th><th>mean</th>{''.join(f'<th>{q}</th>' for q in Q)}{''.join(f'<th>{q}</th>' for q in Q)}</tr>{rows}</table>
<p>Coverage: share of nonzero true rates inside the posterior's P10-P90 band; an honest 80 % band holds about 0.8.</p>
{fig_bars}<h3>SMC: tempering trace</h3>{fig_trace or '<p>No SMC trace.</p>'}
<h3>Oil rate, four producers: P10-P90 band, P50 (line), prior mean (grey), true data (red); dashed line ends the history</h3>{fig_fan}
<h3>Permeability: true model and the posterior means (3-D corner-point, one shared jet scale, mD)</h3>{fig_perm}
<h3>Rock against the true model: R<sup>2</sup> and 3-D SSIM of PERM and PORO, mean model and best member</h3>
<p>R<sup>2</sup> over the active cells; SSIM in 3-D with a 7-cell window, both fields scaled by the truth's range, as the HM's champion rule.
1 is a perfect match for both.</p>{rock_html}{fig_rock}
<h3>Oil rate (WOPR) of every producer: {_leg}</h3>{fig_rates.get("WOPR", "")}
<h3>Water rate (WWPR) of every producer: {_leg}</h3>{fig_rates.get("WWPR", "")}
<h3>Gas rate (WGPR) of every producer: {_leg}</h3>{fig_rates.get("WGPR", "")}
"""
(REP / "bayes.html").write_text(html, encoding="utf-8")
print("bayes.html written;", {n: {k: S[n]["stats"][k] for k in ("nvrs_best", "nvrs_mean", "R2_WOPR")} for n in S})
