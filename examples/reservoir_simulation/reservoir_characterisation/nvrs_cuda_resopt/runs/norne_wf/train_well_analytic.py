"""Correction net for the analytical well model (utils/well_analytic.py), 2026-12-13.

The analytical model (NVRS-CUDA's own producer equations) is exact on NVRS-CUDA's states; on the
surrogate's states its error comes from the states.  This trains a small network, on the TRAINING
members only, that maps the analytical rates on the surrogate's completion-cell states (+ the
completion-mean Sw, Sg, p, the well index, the control and the time) to NVRS-CUDA's rates, as a
residual in log space.  One network for all wells (no well identity), so it also applies to a new well.

Reads  well_models_110/eval110_rollout_wellcells.npz (train.py NORNE_EVAL_ONLY: every member's predicted
       and NVRS states at the completion cells), data_train.pkl.gz (perm), data_train_peaceman.pkl.gz (Y)
Writes surrogate/MODELS/ANALYTIC/analytic_corrector.pt

    python runs/norne_wf/train_well_analytic.py [--epochs 3000]
"""

from __future__ import annotations

import argparse
import gzip
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "surrogate" / "src"
DATA = ROOT / "surrogate" / "data"
OUT = HERE / "well_models_110"
LINE = "-" * 78
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(HERE))


def load(p):
    with gzip.open(p, "rb") as f:
        return pickle.load(f)


def r2(t, p):
    return 100.0 * (1.0 - ((t - p) ** 2).sum() / max(((t - t.mean()) ** 2).sum(), 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--hidden", type=int, default=64)
    a = ap.parse_args()
    os.chdir(SRC)
    torch.manual_seed(0)
    dev = torch.device("cuda")
    from compare_well_models import well_setup
    from utils.well_analytic import CORR_PATH, AnalyticCorrector, AnalyticWells
    _, wells = well_setup()
    z = np.load(OUT / "eval110_rollout_wellcells.npz")
    aw = AnalyticWells(wells, dev)
    assert list(z["wells"]) == list(aw.wells) and len(z["I"]) == aw.nU, "completion list differs from the dump"
    conv = sio.loadmat(DATA / "conversions.mat")
    maxK = float(conv["maxK"].ravel()[0])
    max_out = np.asarray(conv["max_out_fcn"], np.float64).reshape(1, 1, -1)
    Y = np.asarray(load(DATA / "data_train_peaceman.pkl.gz")["Y"], np.float64) * max_out   # (N, T, 3 W)
    d = load(DATA / "data_train.pkl.gz")
    N, n_te = Y.shape[0], int(z["n_heldout"])
    steps = np.asarray(z["steps"], int)
    W = len(wells)
    perm = np.asarray(d["permeability"], np.float64)[:, 0] * maxK
    kx = torch.as_tensor(perm[:, aw.I, aw.J, aw.K], device=dev)
    g = lambda k: torch.as_tensor(np.asarray(z[k], np.float64), device=dev)  # noqa: E731
    q_raw, F, ok = aw.rates_at(kx, g("p_pred"), g("sw_pred"), g("sg_pred"), g("preg_pred"), steps, features=True)
    q_nv = aw.rates_at(kx, g("p_true"), g("sw_true"), g("sg_true"), g("preg_true"), steps)
    tr, te = np.arange(N - n_te), np.arange(N - n_te, N)
    # rows: (member, step, well) where the well produces in NVRS-CUDA or in the analytical model
    Yw = Y.reshape(N, len(steps), 3, W).transpose(0, 1, 3, 2)                       # (N, T, W, 3)
    Ft = torch.as_tensor(F, dtype=torch.float32, device=dev)
    Lt = torch.as_tensor(np.log1p(np.concatenate([Yw[..., :2], Yw[..., 2:] / 100.0], -1)), dtype=torch.float32, device=dev)
    okt = torch.as_tensor(ok, device=dev)
    m_tr = okt[tr].reshape(-1)
    Xtr, Ltr = Ft[tr].reshape(-1, F.shape[-1])[m_tr], Lt[tr].reshape(-1, 3)[m_tr]
    net = AnalyticCorrector(F.shape[-1], a.hidden).to(dev)
    net.mu.data, net.sd.data = Xtr.mean(0), Xtr.std(0) + 1e-6
    # hold back 10 % of the training members to stop early
    rng = np.random.default_rng(0)
    va_m = rng.choice(tr, max(1, len(tr) // 10), replace=False)
    fit_m = np.setdiff1d(tr, va_m)
    Xf, Lf = Ft[fit_m].reshape(-1, F.shape[-1])[okt[fit_m].reshape(-1)], Lt[fit_m].reshape(-1, 3)[okt[fit_m].reshape(-1)]
    Xv, Lv = Ft[va_m].reshape(-1, F.shape[-1])[okt[va_m].reshape(-1)], Lt[va_m].reshape(-1, 3)[okt[va_m].reshape(-1)]
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    best, best_state = 1e30, None
    for ep in range(a.epochs):
        net.train()
        opt.zero_grad()
        loss = ((net(Xf) - Lf) ** 2).mean()
        loss.backward()
        opt.step()
        sch.step()
        if ep % 25 == 0 or ep == a.epochs - 1:
            net.eval()
            with torch.no_grad():
                lv = float(((net(Xv) - Lv) ** 2).mean())
            if lv < best:
                best, best_state = lv, {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    q_cor = net.predict(F, ok)
    print(LINE)
    print(f"  analytical well model, R2 % against NVRS-CUDA ({len(tr)} training, {len(te)} held-out members)")
    print(LINE)
    print(f"  {'states':28s} {'members':9s} {'WOPR':>8s} {'WWPR':>8s} {'WGPR':>8s}")
    for lab, q in (("NVRS-CUDA", q_nv), ("surrogate", q_raw), ("surrogate + correction", q_cor)):
        for ml, mm in (("training", tr), ("held-out", te)):
            v = [r2(Y[mm][..., k * W:(k + 1) * W], q[mm][..., k * W:(k + 1) * W]) for k in range(3)]
            print(f"  {lab:28s} {ml:9s} " + " ".join(f"{x:8.2f}" for x in v))
    print(LINE)
    CORR_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"n_in": F.shape[-1], "hidden": a.hidden, "state": net.state_dict(), "val_mse": best,
                "wells": list(wells)}, CORR_PATH)
    print(f"  wrote {CORR_PATH}")


if __name__ == "__main__":
    main()
