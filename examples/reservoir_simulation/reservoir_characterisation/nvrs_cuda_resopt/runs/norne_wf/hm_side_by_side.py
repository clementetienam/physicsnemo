"""HM side by side (user 2026-12-15): for the best members and for the mean models of the two history
matches (AI and Inside), PERM and PORO as 2 x 2 (prior mean, true, AI, Inside; one jet scale, 3-D
corner-point) and WOPR, WWPR, WGPR of the 22 producers against the true NVRS-CUDA data.
Writes surrogate/RESULTS/HM_DUAL/side/*.png and side.json (data RMSE, R2, winner).
    python runs/norne_wf/hm_side_by_side.py          # WSL, physicsnemo venv
"""
import gzip, json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = Path(__file__).resolve().parent
SUR = H.parents[1] / "surrogate"
RES = SUR / "RESULTS"
OUT = RES / "HM_DUAL" / "side"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(H / "viz"))
import norne3d  # noqa: E402

TAGS = [t for t in ("AI", "INSIDE") if (RES / f"HM_RESULTS_{t}" / "HM_MODELS.joblib").exists()]
NAME = {"AI": "AI", "INSIDE": "Inside"}
COL = {"AI": "#1f77b4", "INSIDE": "#2ca02c"}
nx, ny, nz = 46, 112, 22
M = {t: joblib.load(RES / f"HM_RESULTS_{t}" / "HM_MODELS.joblib") for t in TAGS}
with gzip.open(SUR / "data" / "static.pkl.gz", "rb") as f:
    act = np.asarray(pickle.load(f)["ensemble"])[:, 0] != 0
rd = lambda p: np.asarray([float(x) for x in Path(p).read_text().split() if x.replace(".", "", 1).replace("e", "", 1).replace("-", "").replace("+", "").isdigit()])  # noqa: E731
true_rock = {"PERM": rd(SUR / "simulator_data" / "permx.dat")[:nx * ny * nz], "PORO": rd(SUR / "simulator_data" / "porosity.dat")[:nx * ny * nz]}

# true rates: the true model's NVRS-CUDA summary (field units) -> sm3/day, 247 report steps
df = pd.read_csv(SUR / "TRUE_MODEL_NVRS" / "RSM_FVM.csv")
df = df[df.iloc[:, 0] > 0].reset_index(drop=True)  # the day-0 row is not a report step (248 -> 247)
t = df.iloc[:, 0].to_numpy(float)
WELLS = ["B-1BH", "B-1H", "B-2H", "B-3H", "B-4BH", "B-4DH", "B-4H", "D-1CH", "D-1H", "D-2H", "D-3AH", "D-3BH",
         "D-4AH", "D-4H", "E-1H", "E-2AH", "E-2H", "E-3AH", "E-3CH", "E-3H", "E-4AH", "K-3H"]
Q = {"WOPR": ("BBL/DAY", 1 / 6.289811), "WWPR": ("BBL/DAY", 1 / 6.289811), "WGPR": ("MSCF/DAY", 1000 / 35.314667)}
TRUE = {q: np.stack([df[f"{w}-{q}({u})"].to_numpy(float) * c for w in WELLS], 1) for q, (u, c) in Q.items()}
T_ASSIM = t[199]
r2 = lambda y, p: 1 - np.sum((y - p) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12)  # noqa: E731

def rates(tag, model):
    W = np.asarray(M[tag][model]["WELLS"], float)
    return {q: W[:, i * 22:(i + 1) * 22] for i, q in enumerate(Q)}

def rock_fig(model, key, unit):
    pr = np.asarray(M[TAGS[0]]["PRIOR"][key], float).ravel()
    fields = [("Prior mean", pr), ("True", true_rock[key])] + [
        (f"{NAME[tg]} {model.lower()}", np.asarray(M[tg][model][key], float).ravel()) for tg in TAGS]
    out = []
    for lab, v in fields:
        v = np.array(v, float)
        v[~act] = np.nan
        out.append((f"{key} {lab}", "jet", v.reshape((nx, ny, nz), order="F")))
    p = OUT / f"{key}_{model}.png"
    norne3d.rock_grid(str(p), f"{key} ({unit}): prior mean, true, AI and Inside {model.lower()}", out, ncols=2, shared=True, unit=unit)
    return p

def rate_fig(model, q):
    fig, axs = plt.subplots(5, 5, figsize=(22, 17), constrained_layout=True)
    R = {tg: rates(tg, model)[q] for tg in TAGS}
    for w, a in enumerate(axs.ravel()):
        if w >= 22:
            a.axis("off")
            continue
        a.plot(t, TRUE[q][:, w], "-", color="#d62728", lw=0.6)
        a.scatter(t, TRUE[q][:, w], s=8, color="#d62728", zorder=5, label="True (NVRS-CUDA)")
        for tg in TAGS:
            a.plot(t, R[tg][:, w], color=COL[tg], lw=1.6, label=f"{NAME[tg]} {model.lower()} (R$^2$ {r2(TRUE[q][:, w], R[tg][:, w]):.2f})")
        a.axvline(T_ASSIM, color="k", ls="--", lw=1)
        a.set_title(WELLS[w], fontsize=13, fontweight="bold")
        a.legend(fontsize=7, loc="upper right")
        a.tick_params(labelsize=9)
    fig.suptitle(f"{q} (sm3/day): {model.lower()} model of each history match against the true data; "
                 f"dashed line, end of the assimilated data. Pooled R$^2$: " +
                 ", ".join(f"{NAME[tg]} {r2(TRUE[q].ravel(), R[tg].ravel()):.3f}" for tg in TAGS), fontsize=15, fontweight="bold")
    p = OUT / f"{q}_{model}.png"
    fig.savefig(p, dpi=90)
    plt.close(fig)
    return p

summ = {"tags": TAGS, "models": {}}
for model in ("BEST", "MEAN"):
    for key, unit in (("PERM", "mD"), ("PORO", "porosity")):
        rock_fig(model, key, unit)
    for q in Q:
        rate_fig(model, q)
    summ["models"][model] = {tg: {q: r2(TRUE[q].ravel(), rates(tg, model)[q].ravel()) for q in Q} for tg in TAGS}
for tg in TAGS:
    c = json.loads((RES / f"HM_RESULTS_{tg}" / "COMPETITION" / "competition.json").read_text())
    summ.setdefault("nvrs_rmse", {})[tg] = {"BEST": c["champion"]["nvrs"], "MEAN": c["champion_mean"]["nvrs"]}
cand = [(v, tg, m) for tg, d in summ["nvrs_rmse"].items() for m, v in d.items() if v is not None]
v, tg, m = min(cand)
summ["winner"] = {"hm": tg, "model": m, "nvrs_rmse": v}
(OUT / "side.json").write_text(json.dumps(summ, indent=1))
print(json.dumps(summ, indent=1))
