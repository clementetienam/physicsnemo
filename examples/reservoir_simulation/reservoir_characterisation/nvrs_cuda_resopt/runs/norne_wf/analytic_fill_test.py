"""How the analytical well model should go from the 10 trained steps to all 247 report steps (2026-12-13).

On the 10 held-out NVRS-CUDA runs (val_runs/Realisation100-109), using only their states at the 10 trained
steps, as the surrogate would give them:
  A     completion-cell states (and the region pressure) linear in time to every step, then the equation
        at every step with that step's controls (rate target, open wells and completions)
  B     the equation at the 10 steps, then the rates linear in time
  fill  the equation at the 10 steps, then the HM forward's fill (anchor ratio x schedule target,
        utils/well_open_mask.fill_rates_between_anchors)
  A+fill  A, then the fill over it (what the HM forward did before this test)
Reference: the equation on NVRS-CUDA's states at every step (it matches NVRS-CUDA's rates at R2 99.9 %).

    python runs/norne_wf/analytic_fill_test.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "surrogate" / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(HERE))
LINE = "-" * 78


def r2(t, p):
    return 100.0 * (1.0 - ((t - p) ** 2).sum() / max(((t - t.mean()) ** 2).sum(), 1e-30))


def main():
    os.chdir(SRC)
    from omegaconf import OmegaConf
    from compare.sequential.misc_gather_utils import _parse_ech_bin, parse_unrst
    from compare_well_models import well_setup
    from utils.well_analytic import AnalyticWells
    from utils.well_open_mask import deck_days, fill_rates_between_anchors
    dev = torch.device("cuda")
    _, wells = well_setup()
    W = len(wells)
    aw = AnalyticWells(wells, dev)
    days_all = deck_days(aw.deck)                   # end day of every report step
    S = len(days_all)
    anc = [0, 19, 25, 48, 93, 109, 146, 194, 224, 246]
    I, J, K = aw.I, aw.J, aw.K
    cfg = OmegaConf.load(SRC / "conf" / "DECK_CONFIG.yaml")
    runs = sorted((HERE / "val_runs").glob("Realisation*"), key=lambda p: int(p.name[11:]))
    out = {k: [] for k in ("ref", "A", "B", "fill", "A+fill")}
    for rd in runs:
        st = parse_unrst(str(rd / "FULLNORNE.UNRST"))
        act = np.ravel(_parse_ech_bin(str(rd / "FULLNORNE.EGRID"), ("ACTNUM",))["ACTNUM"][0])
        ia = np.where(act == 1)[0]
        n_rep = len(st["PRESSURE"]) - 1
        assert n_rep >= S, (rd.name, n_rep, S)

        def full(v):
            x = np.zeros(act.size)
            x[ia] = v
            return x.reshape((46, 112, 22), order="F")
        p, sw, sg, preg = [], [], [], []
        for s in range(S):                           # report s + 1 is the end of step s
            P, Sw, Sg = (full(st[k][s + 1]) for k in ("PRESSURE", "SWAT", "SGAS"))
            p.append(P[I, J, K]); sw.append(Sw[I, J, K]); sg.append(Sg[I, J, K])
            w = (P > 0) * np.clip(1 - Sw, 0, 1)
            preg.append((w * P).sum() / max(w.sum(), 1e-12))
        p, sw, sg, preg = (np.asarray(v, float) for v in (p, sw, sg, preg))
        vals = [float(x) for x in (rd / "permx.dat").read_text().split()[1:] if x != "/"][:113344]
        perm = np.asarray(vals).reshape(22, 112, 46).transpose(2, 1, 0)
        aw_m = AnalyticWells(wells, dev, sch=rd / "NORPT_NOKH.SCH", relperm=rd / "relperm.dat")
        kx = torch.as_tensor(perm[I, J, K][None], device=dev)
        t = lambda a: torch.as_tensor(np.asarray(a)[None], dtype=torch.float64, device=dev)  # noqa: E731
        out["ref"].append(aw_m.rates_at(kx, t(p), t(sw), t(sg), t(preg), np.arange(S))[0])
        # A: anchor states linear in time to every step
        Wt = np.stack([np.interp(days_all, days_all[anc], np.eye(len(anc))[j]) for j in range(len(anc))], 1)
        pA, swA, sgA, pr = Wt @ p[anc], Wt @ sw[anc], Wt @ sg[anc], Wt @ preg[anc]
        qA = aw_m.rates_at(kx, t(pA), t(swA), t(sgA), t(pr), np.arange(S))[0]
        out["A"].append(qA)
        # the equation at the anchors alone (hysteresis from the anchors, as the surrogate gives them)
        q10 = aw_m.rates_at(kx, t(p[anc]), t(sw[anc]), t(sg[anc]), t(preg[anc]), anc)[0]
        out["B"].append(np.stack([np.interp(days_all, days_all[anc], q10[:, c]) for c in range(3 * W)], 1))
        z = np.zeros((1, S, 3 * W))
        z[0, anc] = q10
        Tm = days_all[None, :, None]
        out["fill"].append(fill_rates_between_anchors(z, Tm, np.array([1.0]), wells, cfg, anc)[0])
        out["A+fill"].append(fill_rates_between_anchors(qA[None].copy(), Tm, np.array([1.0]), wells, cfg, anc)[0])
        print(f"  {rd.name} done", flush=True)
    R = {k: np.stack(v) for k, v in out.items()}
    between = np.setdiff1d(np.arange(S), anc)
    res = {}
    print(LINE)
    print(f"  {len(runs)} held-out runs, R2 % against the equation on NVRS-CUDA's states at all {S} steps")
    print(LINE)
    print(f"  {'method':8s} {'steps':16s} {'WOPR':>8s} {'WWPR':>8s} {'WGPR':>8s}")
    for k in ("A", "B", "fill", "A+fill"):
        for lab, sl in (("all 247", slice(None)), ("between anchors", between), ("10 anchors", anc)):
            v = [r2(R["ref"][:, sl, q * W:(q + 1) * W], R[k][:, sl, q * W:(q + 1) * W]) for q in range(3)]
            res[f"{k} | {lab}"] = v
            print(f"  {k:8s} {lab:16s} " + " ".join(f"{x:8.2f}" for x in v))
    print(LINE)
    (HERE / "analytic_fill_test.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
