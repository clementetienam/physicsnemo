"""Oil source for the chain (2026-12-15, user): the oil network's output ("head") against 1 - Sw - Sg
("derived").  Both run out of time on the 10 held-out members (oot_d<end>_m<id> and oot_d<end>_m<id>_oil_derived);
pooled over members x anchors x producers like the Well-models competition, for every well model, inside and
past the trained range.  The winner (deployed hybrid, mean of inside and past pooled WOPR R2) is printed and
written to surrogate/RESULTS/OOT/oil_source.json with the full table.  Usage: python oil_pick.py [end_day]"""
import json
import sys

import numpy as np

from oot_pool import ANALYTIC, OOT, Q, HYB, deployed, name_of, stats


def pooled(end, tag):
    rin, rout, Yin, Yout, mem, n = {}, {}, [], [], [], None
    for d in sorted(OOT.glob(f"oot_d{end}_m*")):
        m = d.name[len(f"oot_d{end}_m"):]
        mid = m.split("_")[0]
        if not mid.isdigit() or m != mid + tag:
            continue
        if not ((d / "well_preds.npz").exists() and (d / "oot.json").exists()):
            continue
        w = np.load(d / "well_preds.npz")
        j = json.loads((d / "oot.json").read_text())
        A = np.asarray(w["anchors"], int)
        inn = np.asarray(w["days"], float)[A] <= float(j["last_trained_day"]) + 1e-6
        Y = np.asarray(w["Y"], float)[A]
        n = len(w["wells"]); mem.append(int(mid))
        Yin.append(Y[inn]); Yout.append(Y[~inn])
        for i, row in enumerate(w["names"]):
            if "NVRS states" in str(row):
                continue
            P = np.asarray(w[f"m{i}"], float)
            rin.setdefault(name_of(row), []).append(P[inn]); rout.setdefault(name_of(row), []).append(P[~inn])
    if not mem:
        return [], {}
    Yin, Yout = np.concatenate(Yin), np.concatenate(Yout)
    S = {}
    for nm in rin:
        if len(rin[nm]) != len(mem):
            continue
        Pi, Po = np.concatenate(rin[nm]), np.concatenate(rout[nm])
        S[nm] = {q: {"R2_in": stats(Pi, Yin, slice(k * n, (k + 1) * n))[1],
                     "R2_past": stats(Po, Yout, slice(k * n, (k + 1) * n))[1]} for k, q in enumerate(Q)}
    return mem, S


def main(end="3650"):
    mh, Sh = pooled(end, "")
    md, Sd = pooled(end, "_oil_derived")
    if sorted(mh) != sorted(md):
        print(f"  note: members differ, oil network {mh}, 1 - Sw - Sg {md}")
    # sc = lambda S: 0.5 * (S[HYB]["WOPR"]["R2_in"] + S[HYB]["WOPR"]["R2_past"]) if HYB in S else None  # noqa: E731
    # h, d = sc(Sh), sc(Sd)
    # win = "derived" if (h is not None and d is not None and d > h) else "head"
    # 2026-12-15 (user): the hybrid is the best ML combo under the better oil strategy.  For each oil source the
    # best ML well model per rate (mean of pooled inside and past R2); the source whose combo scores higher
    # (mean over oil, water and gas) wins
    # mr = lambda S, nm, q: 0.5 * (S[nm][q]["R2_in"] + S[nm][q]["R2_past"])  # noqa: E731
    # the model the hybrid deploys on a rate is scored as the chain (and so the HM) runs it: the hybrid row
    dep = deployed()
    mr = lambda S, nm, q: 0.5 * (S[HYB if (dep.get(q) == nm and HYB in S) else nm][q]["R2_in"]  # noqa: E731
                                 + S[HYB if (dep.get(q) == nm and HYB in S) else nm][q]["R2_past"])
    def combo(S):
        pool = [nm for nm in S if nm != HYB and nm not in ANALYTIC]
        if not pool:
            return None, None
        pq = {q: max(pool, key=lambda nm: mr(S, nm, q)) for q in Q}
        return pq, float(np.mean([mr(S, pq[q], q) for q in Q]))
    ch, h = combo(Sh)
    cd, d = combo(Sd)
    win = "derived" if (h is not None and d is not None and d > h) else "head"
    line = "-" * 104
    print(line); print(f"  Oil source, pooled over held-out members: oil network {mh} | 1 - Sw - Sg {md}"); print(line)
    print(f"  {'well model':32s} {'rate':5s} {'oil net in':>11s} {'1-Sw-Sg in':>11s} {'oil net past':>13s} {'1-Sw-Sg past':>13s}")
    for nm in Sh:
        if nm not in Sd:
            continue
        for q in Q:
            a, b = Sh[nm][q], Sd[nm][q]
            print(f"  {nm:32s} {q:5s} {100*a['R2_in']:10.1f}% {100*b['R2_in']:10.1f}% {100*a['R2_past']:12.1f}% {100*b['R2_past']:12.1f}%")
    print(line)
    for lab, c, v in (("oil network", ch, h), ("1 - Sw - Sg", cd, d)):
        if c:
            print(f"  best ML combo, {lab:12s}: " + ", ".join(f"{q} {c[q]}" for q in Q) + f"  -> mean R2 {v:.3f}")
    print(f"  winner: {'1 - Sw - Sg' if win == 'derived' else 'oil network'} (best ML combo, mean of inside and past R2 over the three rates)")
    (OOT / "oil_source.json").write_text(json.dumps({
        "winner": win, "rule": "best ML combo per oil source (per rate, mean of pooled inside and past R2), higher mean over the three rates",
        "combo_head": ch, "score_head": h, "combo_derived": cd, "score_derived": d,
        "members_head": mh, "members_derived": md, "head": Sh, "derived": Sd}, indent=1))
    return win


if __name__ == "__main__":
    w = main(sys.argv[1] if len(sys.argv) > 1 else "3650")
    print(w, file=sys.stderr)
