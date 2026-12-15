"""Pick the HM well-model combo per rate from the out-of-time tests: best mean of (R2 inside + R2 past) / 2
over the members tested, on the surrogate's states (the chain HM runs).  Two combos: the best AI models and
the best analytical models.  Writes well_models_110/well_model_choice_oot_{ai,analytic}.json (per_quantity)."""
import json, sys
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
OOT = H.parents[1] / "surrogate" / "RESULTS" / "OOT"
OUT = H / "well_models_110"
NAME = {  # out-of-time row -> well_hybrid.SPEC name
    "1-D FNO | surrogate states": "FNO-1D FNO",
    "LSTM + GP | surrogate states": "FNO-LSTM",
    "rock LSTM + GP | rock": "FNO-LSTM (rock)",
    "CCR XGBoost-XGBoost hard | surrogate states": "FNO-CCR XGB-XGB (hard)",
    "CCR XGBoost-XGBoost soft | surrogate states": "FNO-CCR XGB-XGB (soft)",
    "CCR XGBoost-sparse GP hard | surrogate states": "FNO-CCR XGB-sGP (hard)",
    "CCR XGBoost-sparse GP soft | surrogate states": "FNO-CCR XGB-sGP (soft)",
    "rock CCR XGBoost-XGBoost hard | rock": "FNO-CCR rock XGB-XGB (hard)",
    "rock CCR XGBoost-XGBoost soft | rock": "FNO-CCR rock XGB-XGB (soft)",
    "rock CCR XGBoost-sparse GP hard | rock": "FNO-CCR rock XGB-sGP (hard)",
    "rock CCR XGBoost-sparse GP soft | rock": "FNO-CCR rock XGB-sGP (soft)",
    "Analytic Peaceman | surrogate states": "FNO-Analytic Peaceman",
    "Analytic + correction | surrogate states": "FNO-Analytic + correction",
}
ANALYTIC = {"FNO-Analytic Peaceman", "FNO-Analytic + correction"}
Q = ("WOPR", "WWPR", "WGPR")

end = sys.argv[1] if len(sys.argv) > 1 else "3650"
files = sorted(OOT.glob(f"oot_d{end}_m*/oot.json"))
S = {}   # spec name -> quantity -> list of (in, past)
for f in files:
    sc = json.loads(f.read_text())["scores"]
    for row, v in sc.items():
        if row in NAME:
            for q in Q:
                S.setdefault(NAME[row], {}).setdefault(q, []).append((v[f"{q}_R2_in"], v[f"{q}_R2_oot"]))
members = [f.parent.name.split("_m")[-1] for f in files]
line = "-" * 96
print(line); print(f"  HM well-model combos from the out-of-time tests (members {', '.join(members)}), surrogate states")
print(f"  per rate: mean R2 inside / past / (inside + past)/2, %"); print(line)
print(f"  {'Model':32s}" + "".join(f" {q + ' in':>8s} {'past':>6s} {'mean':>6s}" for q in Q))
M = {}
for m, d in S.items():
    M[m] = {}
    cells = ""
    for q in Q:
        a = np.asarray(d[q], float)
        i, o = a[:, 0].mean(), a[:, 1].mean()
        M[m][q] = (i, o, (i + o) / 2, len(a))
        cells += f" {100 * i:8.1f} {100 * o:6.1f} {100 * (i + o) / 2:6.1f}"
    print(f"  {m:32s}{cells}")
print(line)
res = {}
for tag, pool in (("ai", [m for m in M if m not in ANALYTIC]), ("analytic", [m for m in M if m in ANALYTIC])):
    full = [m for m in pool if all(M[m][q][3] == len(files) for q in Q)] or pool
    pq = {q: max(full, key=lambda m: M[m][q][2]) for q in Q}
    res[tag] = pq
    js = {"per_quantity": pq, "use": "per_quantity", "source": "out-of-time tests (oot_pick.py)",
          "members": members, "end_day": int(end),
          "scores": {q: {"model": pq[q], "R2_in": M[pq[q]][q][0], "R2_past": M[pq[q]][q][1], "mean": M[pq[q]][q][2]}
                     for q in Q}}
    (OUT / f"well_model_choice_oot_{tag}.json").write_text(json.dumps(js, indent=1))
    print(f"  {tag.upper():9s} combo: " + ", ".join(f"{q} {pq[q]} ({100 * M[pq[q]][q][2]:.1f})" for q in Q))
print(line)
