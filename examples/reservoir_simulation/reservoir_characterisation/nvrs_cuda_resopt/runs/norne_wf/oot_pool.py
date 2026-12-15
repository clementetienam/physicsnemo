"""Out-of-time scores pooled over the held-out members, the way the well-model competition scores them.

Every member's out-of-time run (oot_extrapolate.py, surrogate/RESULTS/OOT/oot_d<end>_m<member>/well_preds.npz)
gives each well model's rates at the anchor steps: the 10 trained report steps (inside) and one every 60 days
past the last trained day (past).  Here the rows of all members are pooled and each model is scored per rate
with the competition's formulas (section_reports.build_ccr): relative L2, R2 and RMSE, under the competition's
names.  The inside table is checked against the competition's own predictions of the same members
(well_models_110/well_models_heldout.npz): it must reproduce them.

The HM combos are then picked per rate on the mean of R2 inside and R2 past: the best AI well model and the
best analytical one.  Writes surrogate/RESULTS/OOT/pooled_d<end>.json and
well_models_110/well_model_choice_oot_{ai,analytic}.json (per_quantity, read by NORNE_WELL_CHOICE).

    python oot_pool.py [end_day]          # default 3650
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
OOT = H.parents[1] / "surrogate" / "RESULTS" / "OOT"
WM = H / "well_models_110"
Q = ("WOPR", "WWPR", "WGPR")
HYB = "HYBRID (per quantity)"
# out-of-time row -> the competition's name (hybrid_well_select.CANDIDATES, utils/well_hybrid.SPEC)
NAME = {
    "Hybrid (as deployed)": HYB,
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


def deployed():
    """The deployed hybrid's model per rate (the competition's well_model_choice.json).  2026-12-15 (user): the HM runs
    its well models through the chain (ccr_utils, every report step interpolated from the surrogate's states), as the
    deployed hybrid is scored out of time; the stand-alone rows feed the sequence models the competition way past the
    trained range.  So for the model the hybrid deploys on a rate, the pick uses the hybrid row (what the HM gets)."""
    f = WM / "well_model_choice.json"
    try:
        return dict(json.loads(f.read_text()).get("per_quantity", {}))
    except Exception:
        return {}


def name_of(row):
    return NAME.get(str(row), str(row))


def stats(P, Y, sl):
    """The competition's three numbers on one rate block: relative L2, R2, RMSE."""
    a, t = P[..., sl], Y[..., sl]
    return (float(np.linalg.norm(a - t) / (np.linalg.norm(t) + 1e-9)),
            float(1 - ((a - t) ** 2).sum() / (((t - t.mean()) ** 2).sum() + 1e-12)),
            float(np.sqrt(((a - t) ** 2).mean())))


def member_runs(end, tag=""):
    """tag "" = the default runs (oot_d<end>_m<id>); "_oil_derived" = oil = 1 - Sw - Sg (2026-12-15)"""
    out = []
    for d in sorted(OOT.glob(f"oot_d{end}_m*")):
        # m = d.name.split("_m")[-1]
        m = d.name[len(f"oot_d{end}_m"):]
        mid = m.split("_")[0]
        if mid.isdigit() and m == mid + tag and (d / "well_preds.npz").exists() and (d / "oot.json").exists():
            out.append((int(mid), d))
    return out


def comp_key(row):
    return re.sub(r"[^A-Za-z0-9]", "_", str(row).replace("+", "p").replace(" | ", "__"))


def main(end="3650", tag="", write_picks=True):
    runs = member_runs(end, tag)
    if not runs:
        raise SystemExit(f"no out-of-time runs under {OOT} for day {end}")
    rows_in, rows_out, Yin, Yout, members = {}, {}, [], [], []
    n = None
    for m, d in runs:
        w = np.load(d / "well_preds.npz")
        j = json.loads((d / "oot.json").read_text())
        A = np.asarray(w["anchors"], int)
        da = np.asarray(w["days"], float)[A]
        inn = da <= float(j["last_trained_day"]) + 1e-6
        Y = np.asarray(w["Y"], float)[A]
        n = len(w["wells"])
        members.append(m)
        Yin.append(Y[inn]); Yout.append(Y[~inn])
        for i, row in enumerate(w["names"]):
            nm = name_of(row)
            if "NVRS states" in str(row):
                continue
            P = np.asarray(w[f"m{i}"], float)
            rows_in.setdefault(nm, []).append(P[inn]); rows_out.setdefault(nm, []).append(P[~inn])
    Yin, Yout = np.concatenate(Yin), np.concatenate(Yout)
    names = [k for k in rows_in if len(rows_in[k]) == len(members)]
    S = {}
    for nm in names:
        Pi, Po = np.concatenate(rows_in[nm]), np.concatenate(rows_out[nm])
        S[nm] = {q: {"in": stats(Pi, Yin, slice(k * n, (k + 1) * n)), "past": stats(Po, Yout, slice(k * n, (k + 1) * n))}
                 for k, q in enumerate(Q)}

    # the inside scores against the competition's own predictions of these members
    check = {}
    hz, nf = WM / "well_models_heldout.npz", WM / "well_model_hybrid_heldout.npz"
    if hz.exists() and nf.exists():
        z, zh = np.load(hz), np.load(nf)
        idx = [list(z["members"]).index(m) for m in members if m in list(z["members"])]
        if len(idx) == len(members):
            Yc = z["Y_true"][idx].reshape(-1, 3 * n)
            for row, nm in NAME.items():
                if nm not in S:
                    continue
                if nm == HYB:
                    Pc = zh["hybrid"][idx].reshape(-1, 3 * n)
                elif comp_key(row) in z.files:
                    Pc = z[comp_key(row)][idx].reshape(-1, 3 * n)
                else:
                    continue
                check[nm] = {q: [stats(Pc, Yc, slice(k * n, (k + 1) * n))[1], S[nm][q]["in"][1]] for k, q in enumerate(Q)}

    # the HM combos: per rate, the best mean of R2 inside and R2 past
    def mean_r2(nm, q):
        return 0.5 * (S[nm][q]["in"][1] + S[nm][q]["past"][1])
    dep = deployed()

    def pick_r2(nm, q):  # the chain's score for the model the hybrid deploys on q
        src = HYB if (dep.get(q) == nm and HYB in S) else nm
        return 0.5 * (S[src][q]["in"][1] + S[src][q]["past"][1])
    picks = {}
    for ptag, pool in (("ai", [x for x in names if x != HYB and x not in ANALYTIC]),
                       ("analytic", [x for x in names if x in ANALYTIC])):
        if not pool:
            continue
        # pq = {q: max(pool, key=lambda x: mean_r2(x, q)) for q in Q}
        pq = {q: max(pool, key=lambda x: pick_r2(x, q)) for q in Q}
        picks[ptag] = pq
        if not write_picks:
            continue
        (WM / f"well_model_choice_oot_{ptag}.json").write_text(json.dumps({
            "per_quantity": pq, "use": "per_quantity", "source": "oot_pool.py: mean of R2 inside and past",
            "oil_source": "derived" if tag == "_oil_derived" else "head",
            "members": members, "end_day": int(end),
            "scores": {q: {"model": pq[q], "R2_in": S[pq[q]][q]["in"][1], "R2_past": S[pq[q]][q]["past"][1],
                           "mean": mean_r2(pq[q], q), "mean_as_hm_runs_it": pick_r2(pq[q], q)} for q in Q}}, indent=1))

    res = {"end_day": int(end), "members": members, "n_rows_inside": int(len(Yin)), "n_rows_past": int(len(Yout)),
           "scores": S, "check_vs_competition": check, "picks": picks}
    res["oil_source"] = "derived" if tag == "_oil_derived" else "head"
    (OOT / f"pooled_d{end}{tag}.json").write_text(json.dumps(res, indent=1))

    line = "-" * 110
    print(line)
    print(f"  Out-of-time, pooled over members {members}: {len(Yin)} rows inside, {len(Yout)} past "
          f"(R2 %, the competition's names and formulas)")
    print(line)
    print(f"  {'Well model':32s}" + "".join(f" {q + ' in':>9s} {'past':>6s} {'mean':>6s}" for q in Q))
    for nm in sorted(names, key=lambda x: -np.mean([mean_r2(x, q) for q in Q])):
        print(f"  {nm:32s}" + "".join(f" {100 * S[nm][q]['in'][1]:9.1f} {100 * S[nm][q]['past'][1]:6.1f} "
                                       f"{100 * mean_r2(nm, q):6.1f}" for q in Q))
    print(line)
    if check:
        dmax = max(abs(a - b) for v in check.values() for a, b in v.values())
        print(f"  inside R2 against the competition on the same members: largest difference {100 * dmax:.2f} points")
        for nm, v in check.items():
            bad = [q for q, (a, b) in v.items() if abs(a - b) > 0.01]
            if bad:
                print(f"    {nm:32s} differs on {bad}: " + ", ".join(f"{q} {100 * v[q][0]:.1f} vs {100 * v[q][1]:.1f}" for q in bad))
    for ptag, pq in picks.items():
        # print(f"  {ptag.upper():9s} combo: " + ", ".join(f"{q} {pq[q]} ({100 * mean_r2(pq[q], q):.1f})" for q in Q))
        print(f"  {ptag.upper():9s} combo: " + ", ".join(f"{q} {pq[q]} ({100 * pick_r2(pq[q], q):.1f})" for q in Q)
              + "   (mean of inside and past R2; the hybrid's model on a rate scored as the chain runs it)")
    print(line)


if __name__ == "__main__":
    # main(sys.argv[1] if len(sys.argv) > 1 else "3650")
    # usage: oot_pool.py [end_day] [tag, e.g. _oil_derived] [--no-picks]
    _a = [x for x in sys.argv[1:] if x != "--no-picks"]
    main(_a[0] if _a else "3650", _a[1] if len(_a) > 1 else "", "--no-picks" not in sys.argv)
