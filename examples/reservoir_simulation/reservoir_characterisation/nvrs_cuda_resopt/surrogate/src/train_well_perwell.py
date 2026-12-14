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
"""Per-well well models: one model shared by every well, so a NEW well (well placement) can be predicted.

Data (utils/well_perwell.py): every (member, producer) pair is one sequence X (T, 14) of that well's
own features (states and rock at its completion cells, its rate target and open flag) and Y (T, 3)
its NVRS-CUDA WOPR, WWPR, WGPR.  Labels and states are NVRS-CUDA's (data_train.pkl.gz,
data_train_peaceman.pkl.gz), as for the other well models.

Candidates (all shared across wells, all on the GPU):
    PW-LSTM      LSTM over the report steps
    PW-FNO-1D    1-D FNO over the report steps (physicsnemo FNO, dimension 1)
    PW-XGB       XGBoost per quantity on (well, step) rows (device cuda)
    PW-HYBRID    per quantity, the candidate with the lowest leave-wells-out error

Two tests, both on members never trained on:
    held-out members   members 100-109, the 22 producers (as the 12-way well-model test)
    leave-wells-out    4 folds over the producers: fit on members 0-99 of the other wells, score on
                       members 100-109 of the left-out wells: the error at a well the model never saw,
                       which is what well placement needs.  The hybrid is chosen on this test.
Final models are fitted on members 0-99 of all 22 producers and saved in MODELS/PERWELL; results in
runs/norne_wf/well_models_110/perwell.json and perwell_heldout.npz.
"""
from __future__ import annotations

import gzip
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from utils.well_perwell import FEATURES, GEO_FEATURES, build, grid_context, schedule_controls  # noqa: E402

# NORNE_PERWELL_GEO=1: with the geometry features (distance to the nearest water injector, heights
# relative to the oil-water and gas-oil contacts)
USE_GEO = os.environ.get("NORNE_PERWELL_GEO", "0") == "1"  # off: no gain on unseen wells (2026-12-12)

SUR = HERE.parent
DATA, SIM = SUR / "data", SUR / "simulator_data"
OUTM = SUR / "MODELS" / "PERWELL"
WM = SUR.parent / "runs" / "norne_wf" / "well_models_110"
QN = ("WOPR", "WWPR", "WGPR")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEV.type != "cuda":
    raise SystemExit("GPU only: no CUDA device")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load():
    from train_rate_proxy import completions
    from utils.opm_utils import read_compdats2
    _, pr, _ = read_compdats2(str(SIM / "NORPT_NOKH.SCH"), str(SIM / "summaryShort.inc"))
    wells = [e[-1] for e in pr]
    comp = completions(str(SIM / "NORPT_NOKH.SCH"), wells)
    conv = sio.loadmat(DATA / "conversions.mat")
    si = np.ravel(conv["steppi_indices"]).astype(int)
    max_out = np.asarray(conv["max_out_fcn"], np.float64).ravel()
    with gzip.open(DATA / "data_train_peaceman.pkl.gz", "rb") as f:
        Y = np.asarray(pickle.load(f)["Y"], np.float64) * max_out[None, None, :]   # sm3/day
    with gzip.open(DATA / "data_train.pkl.gz", "rb") as f:
        d = pickle.load(f)
    P, Sw, Sg, So = (np.asarray(d[k], np.float32) for k in ("Pressure", "Water_saturation", "Gas_saturation",
                                                             "Oil_saturation"))
    K = np.asarray(d["permeability"], np.float32)[:, 0]
    Phi = np.asarray(d["porosity"], np.float32)[:, 0]
    t = np.asarray(d["Time"])[0, :, 0, 0, 0].astype(float)
    del d
    ctrl = schedule_controls(str(SIM / "NORPT_NOKH.SCH"), wells)[si - 1]          # (T, n_pr, 4)
    ctx = grid_context(SIM) if USE_GEO else None
    X, Yw = build(P, So, Sg, Sw, K, Phi, comp, wells, ctrl, t, Y, ctx=ctx)
    load.ctx = {"comp": comp, "ctrl": ctrl, "t": t, "geo": ctx}   # for the surrogate-state rows
    log(f"per-well rows: X {X.shape}, Y {Yw.shape}, report steps {si.tolist()}, {len(wells)} producers")
    # a NEW well (placement) has no history control: the median rate target of the open producers at
    # each report step, open flag 1 (saved in perwell_choice.json with the time axis)
    op = ctrl[:, :, 3] > 0.5
    new_ctrl = np.stack([np.array([np.median(ctrl[k, op[k], q]) if op[k].any() else 0.0 for k in range(len(si))])
                         for q in range(3)] + [np.ones(len(si))], 1)
    load.extra = {"t_days": t.tolist(), "new_well_ctrl": new_ctrl.tolist(), "n_producers_trained": len(wells)}
    return X, Yw, wells, si


# ── candidates ──────────────────────────────────────────────────────────────────────────────────
class LSTMNet(torch.nn.Module):
    def __init__(self, f, h=96):
        super().__init__()
        self.inp = torch.nn.Linear(f, h)
        self.rnn = torch.nn.LSTM(h, h, num_layers=2, batch_first=True)
        self.out = torch.nn.Sequential(torch.nn.Linear(h, h), torch.nn.GELU(), torch.nn.Linear(h, 3))

    def forward(self, x):
        z, _ = self.rnn(torch.nn.functional.gelu(self.inp(x)))
        return self.out(z)


class FNONet(torch.nn.Module):
    def __init__(self, f, T):
        super().__init__()
        from physicsnemo.models.fno import FNO
        self.net = FNO(in_channels=f, out_channels=3, decoder_layers=1, decoder_layer_size=64, dimension=1,
                       latent_channels=48, num_fno_layers=4, num_fno_modes=max(2, T // 2), padding=4)

    def forward(self, x):                      # (B, T, F) -> (B, T, 3)
        return self.net(x.transpose(1, 2)).transpose(1, 2)


def fit_torch(kind, Xtr, Ytr, Xva, Yva, epochs=400, seed=0):
    torch.manual_seed(seed)
    net = (LSTMNet(Xtr.shape[2]) if kind == "lstm" else FNONet(Xtr.shape[2], Xtr.shape[1])).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    xt, yt = torch.tensor(Xtr, device=DEV), torch.tensor(Ytr, device=DEV)
    xv, yv = torch.tensor(Xva, device=DEV), torch.tensor(Yva, device=DEV)
    best, state = np.inf, None
    for ep in range(epochs):
        net.train()
        for b in torch.randperm(len(xt), device=DEV).split(256):
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(net(xt[b]), yt[b])
            loss.backward()
            opt.step()
        sch.step()
        net.eval()
        with torch.no_grad():
            v = float(torch.nn.functional.mse_loss(net(xv), yv))
        if v < best:
            best, state = v, {k: x.detach().clone() for k, x in net.state_dict().items()}
    net.load_state_dict(state)
    net.eval()
    return net


def pred_torch(net, X):
    with torch.no_grad():
        return net(torch.tensor(X, device=DEV)).cpu().numpy()


def fit_xgb(Xtr, Ytr, seed=0):
    import xgboost as xgb
    A = Xtr.reshape(-1, Xtr.shape[2])
    ms = []
    for q in range(3):
        m = xgb.XGBRegressor(device="cuda", tree_method="hist", n_estimators=800, max_depth=7, learning_rate=0.04,
                             subsample=0.8, colsample_bytree=0.9, random_state=seed)
        m.fit(A, Ytr.reshape(-1, 3)[:, q])
        ms.append(m)
    return ms


def pred_xgb(ms, X):
    A = X.reshape(-1, X.shape[2])
    return np.stack([m.predict(A) for m in ms], -1).reshape(X.shape[0], X.shape[1], 3)


CANDS = ("PW-LSTM", "PW-FNO-1D", "PW-XGB")


def fit_predict(name, Xtr, Ytr, Xva, Yva, Xte):
    if name == "PW-XGB":
        m = fit_xgb(Xtr, Ytr)
        return m, pred_xgb(m, Xte)
    m = fit_torch("lstm" if name == "PW-LSTM" else "fno", Xtr, Ytr, Xva, Yva)
    return m, pred_torch(m, Xte)


def rel(P, Y):
    """relative L2 error per quantity over all rows and steps."""
    return [float(np.linalg.norm(P[..., q] - Y[..., q]) / (np.linalg.norm(Y[..., q]) + 1e-9)) for q in range(3)]


def r2(P, Y):
    """R2 per quantity over all rows and steps (oil, water, gas)."""
    return [float(1 - ((P[..., q] - Y[..., q]) ** 2).sum() / (((Y[..., q] - Y[..., q].mean()) ** 2).sum() + 1e-30))
            for q in range(3)]


ANA = "Analytic Peaceman"


def analytic_rows(members, wells):
    """The analytical Peaceman well model (utils/well_analytic.py, NVRS-CUDA's producer equations) on
    the NVRS states of the given members, as (member, well) rows (len(members) n_pr, T, 3) in sm3/day,
    the row order of the per-well data.  Nothing in it is fitted to a well, so a well it has never seen
    is no different from a known one: its leave-wells-out score is its held-out score."""
    from utils.well_analytic import AnalyticWells
    conv = sio.loadmat(DATA / "conversions.mat")
    maxK, maxP = float(np.ravel(conv["maxK"])[0]), float(np.ravel(conv["maxP"])[0])
    with gzip.open(DATA / "data_train.pkl.gz", "rb") as f:
        d = pickle.load(f)
    m = np.asarray(members)
    K = np.asarray(d["permeability"], np.float64)[m, 0] * maxK
    P = np.asarray(d["Pressure"], np.float64)[m] * maxP
    SW = np.asarray(d["Water_saturation"], np.float64)[m]
    SG = np.asarray(d["Gas_saturation"], np.float64)[m]
    days = np.asarray(d["Time"])[0, :, 0, 0, 0].astype(float)
    del d
    q = AnalyticWells(wells, DEV).predict(K, P, SW, SG, days)        # (n, T, 3 n_pr): oil | water | gas
    n_pr = len(wells)
    q = q.reshape(q.shape[0], q.shape[1], 3, n_pr).transpose(0, 3, 1, 2)  # (n, n_pr, T, 3)
    return np.clip(q.reshape(-1, q.shape[2], 3), 0, None)


def add_analytic(res, members, wells, Y_te):
    """Adds the analytical model to perwell.json (scores only: the per-well hybrid still picks among
    the learned per-well models; placement runs the analytical model as its own entrant)."""
    pa = analytic_rows(members, wells)
    for k, f in (("heldout", rel), ("leave_wells_out", rel), ("heldout_R2", r2), ("leave_wells_out_R2", r2)):
        res.setdefault(k, {})[ANA] = f(pa, Y_te)
    log(f"[analytical] {ANA}: R2 oil/water/gas {np.round(res['heldout_R2'][ANA], 3).tolist()} "
        "(held-out members; the same on wells never seen: nothing is fitted to a well)")
    return pa


def predict_with(name, m, X):
    """A fitted candidate's scaled prediction on rows X."""
    return pred_xgb(m, X) if name == "PW-XGB" else pred_torch(m, X.astype(np.float32))


def surrogate_rows(members, wells):
    """The per-well rows of the held-out members built from the SURROGATE's states (its closed-loop
    rollout, eval110_rollout_heldout_fields.npz), in the row order of the NVRS rows, plus the fields
    the analytical model reads.  Placement runs the well models on surrogate states, so the per-well
    hybrid is chosen on these (user, 2026-12-14).  None when the rollout file is missing."""
    f = WM / "eval110_rollout_heldout_fields.npz"
    if not f.exists():
        return None
    z = np.load(f)
    if list(np.asarray(z["members"])) != list(members):
        log(f"surrogate rollout members {list(z['members'])} differ from the held-out members: NVRS-state choice")
        return None
    conv = sio.loadmat(DATA / "conversions.mat")
    maxK, maxP = float(np.ravel(conv["maxK"])[0]), float(np.ravel(conv["maxP"])[0])
    with gzip.open(DATA / "data_train.pkl.gz", "rb") as fh:
        d = pickle.load(fh)
    m = np.asarray(members)
    K = np.asarray(d["permeability"], np.float32)[m, 0]
    Phi = np.asarray(d["porosity"], np.float32)[m, 0]
    act = np.asarray(d["Pressure"], np.float32)[m] > 0
    del d
    xyz = lambda a: np.moveaxis(np.asarray(a, np.float32), -3, -1)  # noqa: E731  (nz, nx, ny) -> (nx, ny, nz)
    pp = xyz(z["pressure_pred"])
    Ps = (pp / maxP if pp.max() > 2 else pp) * act                  # k / maxK, p / maxP as the NVRS rows
    Sw, Sg, So = (xyz(z[k]) * act for k in ("water_pred", "gas_pred", "oil_pred"))
    c = load.ctx
    Xs = build(Ps, So, Sg, Sw, K, Phi, c["comp"], wells, c["ctrl"], c["t"], ctx=c["geo"])
    q = AnalyticWellsRows(wells).rows(K * maxK, Ps * maxP, Sw, Sg, c["t"])
    return Xs.astype(np.float32), q


class AnalyticWellsRows:
    """The analytical model's prediction as per-well rows (member-major, well-minor), sm3/day."""
    def __init__(self, wells):
        from utils.well_analytic import AnalyticWells
        self.aw, self.n = AnalyticWells(wells, DEV), len(wells)

    def rows(self, K, P, SW, SG, days):
        q = self.aw.predict(np.asarray(K, np.float64), np.asarray(P, np.float64), np.asarray(SW, np.float64),
                            np.asarray(SG, np.float64), np.asarray(days, float))
        q = q.reshape(q.shape[0], q.shape[1], 3, self.n).transpose(0, 3, 1, 2)
        return np.clip(q.reshape(-1, q.shape[2], 3), 0, None)


def main():
    X, Yw, wells, si = load()
    n_pr = len(wells)
    N = X.shape[0] // n_pr
    n_val = int(round(float(os.environ.get("NORNE_VAL_FRAC", "0.0909091")) * N))
    n_tr = N - n_val                                     # members 0..n_tr-1 train, the rest held out
    mem = np.repeat(np.arange(N), n_pr)
    wel = np.tile(np.arange(n_pr), N)
    ysc = np.maximum(Yw[mem < n_tr].reshape(-1, 3).max(0), 1e-6)   # one scale per quantity
    Ys = (Yw / ysc).astype(np.float32)
    in_val = (mem >= n_tr - 10) & (mem < n_tr)           # early stopping: last 10 training members
    res = {"wells": wells, "report_steps": si.tolist(), "features": list(FEATURES) + (list(GEO_FEATURES) if USE_GEO else []),
           "y_scale": ysc.tolist(),
           "held_out_members": [int(n_tr), int(N - 1)], "heldout": {}, "leave_wells_out": {},
           "heldout_R2": {}, "leave_wells_out_R2": {}}

    # 1. held-out members, all producers
    tr, te = mem < n_tr, mem >= n_tr
    preds_ho = {}
    sur = surrogate_rows(np.arange(n_tr, N), wells)          # (Xs, analytical rows) or None
    sur_ho, sur_lwo = {}, {}
    for c in CANDS:
        t0 = time.time()
        # _, p = fit_predict(c, X[tr & ~in_val], Ys[tr & ~in_val], X[in_val], Ys[in_val], X[te])
        m_, p = fit_predict(c, X[tr & ~in_val], Ys[tr & ~in_val], X[in_val], Ys[in_val], X[te])
        if sur is not None:
            sur_ho[c] = np.clip(predict_with(c, m_, sur[0]), 0, None) * ysc
        preds_ho[c] = np.clip(p, 0, None) * ysc
        res["heldout"][c] = rel(preds_ho[c], Yw[te])
        res["heldout_R2"][c] = r2(preds_ho[c], Yw[te])
        log(f"[held-out members] {c}: rel L2 oil/water/gas {np.round(res['heldout'][c], 3).tolist()}, "
            f"R2 {np.round(res['heldout_R2'][c], 3).tolist()} ({time.time() - t0:.0f} s)")

    # 2. leave wells out: 4 folds over the producers
    rng = np.random.default_rng(0)
    folds = np.array_split(rng.permutation(n_pr), 4)
    lwo = {c: np.zeros((int(te.sum() // n_pr) * n_pr, Yw.shape[1], 3)) for c in CANDS}
    yt_lwo = np.zeros_like(lwo[CANDS[0]])
    rows_te = np.flatnonzero(te)
    for fi, fw in enumerate(folds):
        out_w = np.isin(wel, fw)
        fit_rows = tr & ~out_w
        sel = te & out_w
        pos = np.searchsorted(rows_te, np.flatnonzero(sel))
        yt_lwo[pos] = Yw[sel]
        for c in CANDS:
            # _, p = fit_predict(c, X[fit_rows & ~in_val], Ys[fit_rows & ~in_val], X[fit_rows & in_val],
            #                    Ys[fit_rows & in_val], X[sel])
            m_, p = fit_predict(c, X[fit_rows & ~in_val], Ys[fit_rows & ~in_val], X[fit_rows & in_val],
                                Ys[fit_rows & in_val], X[sel])
            lwo[c][pos] = np.clip(p, 0, None) * ysc
            if sur is not None:  # the same fold model on the surrogate's states of those wells
                sur_lwo.setdefault(c, np.zeros_like(lwo[c]))[pos] = np.clip(predict_with(c, m_, sur[0][pos]), 0, None) * ysc
        log(f"[leave wells out] fold {fi + 1}/4 done: wells {[wells[w] for w in fw]}")
    for c in CANDS:
        res["leave_wells_out"][c] = rel(lwo[c], yt_lwo)
        res["leave_wells_out_R2"][c] = r2(lwo[c], yt_lwo)
        log(f"[leave wells out] {c}: rel L2 oil/water/gas {np.round(res['leave_wells_out'][c], 3).tolist()}, "
            f"R2 {np.round(res['leave_wells_out_R2'][c], 3).tolist()}")
    res["folds"] = [[wells[w] for w in fw] for fw in folds]
    # the analytical well model on the same held-out rows (user, 2026-12-14); nothing in it is fitted
    # to a well, so its prediction on wells never seen is its held-out prediction (same row order)
    pa = add_analytic(res, np.arange(n_tr, N), wells, Yw[te])
    preds_ho[ANA] = pa
    lwo[ANA] = pa

    # 3. hybrid per quantity, chosen on the leave-wells-out test
    # pick = {QN[q]: min(CANDS, key=lambda c: res["leave_wells_out"][c][q]) for q in range(3)}
    # the analytical model competes too (user, 2026-12-14)
    # pick = {QN[q]: min(CANDS + (ANA,), key=lambda c: res["leave_wells_out"][c][q]) for q in range(3)}
    # chosen on SURROGATE states, wells never seen (user, 2026-12-14): placement runs the models on the
    # surrogate's states; NVRS states only when the surrogate rollout is missing
    key = "leave_wells_out"
    if sur is not None:
        sur_ho[ANA] = sur_lwo[ANA] = sur[1]
        for k, f in (("heldout_sur", rel), ("leave_wells_out_sur", rel), ("heldout_sur_R2", r2),
                     ("leave_wells_out_sur_R2", r2)):
            src = sur_ho if k.startswith("heldout") else sur_lwo
            res[k] = {c: f(src[c], Yw[te] if k.startswith("heldout") else yt_lwo) for c in CANDS + (ANA,)}
        key = "leave_wells_out_sur"
        log("[surrogate states] R2 held-out | wells never seen: " + "; ".join(
            f"{c} {np.round(res['heldout_sur_R2'][c], 3).tolist()} | {np.round(res['leave_wells_out_sur_R2'][c], 3).tolist()}"
            for c in CANDS + (ANA,)))
    res["pick_on"] = "surrogate states, wells never seen" if sur is not None else "NVRS states, wells never seen"
    pick = {QN[q]: min(CANDS + (ANA,), key=lambda c: res[key][c][q]) for q in range(3)}
    hyb_ho = np.stack([preds_ho[pick[QN[q]]][..., q] for q in range(3)], -1)
    hyb_lwo = np.stack([lwo[pick[QN[q]]][..., q] for q in range(3)], -1)
    res["hybrid"] = {"per_quantity": pick, "heldout": rel(hyb_ho, Yw[te]), "leave_wells_out": rel(hyb_lwo, yt_lwo),
                     "heldout_R2": r2(hyb_ho, Yw[te]), "leave_wells_out_R2": r2(hyb_lwo, yt_lwo)}
    if sur is not None:  # the hybrid's scores on the surrogate's states, which it was chosen on
        hs = np.stack([sur_ho[pick[QN[q]]][..., q] for q in range(3)], -1)
        hl = np.stack([sur_lwo[pick[QN[q]]][..., q] for q in range(3)], -1)
        res["hybrid"].update({"heldout_sur": rel(hs, Yw[te]), "leave_wells_out_sur": rel(hl, yt_lwo),
                              "heldout_sur_R2": r2(hs, Yw[te]), "leave_wells_out_sur_R2": r2(hl, yt_lwo)})
    log(f"PW-HYBRID per quantity {pick}: held-out {np.round(res['hybrid']['heldout'], 3).tolist()}, "
        f"leave-wells-out {np.round(res['hybrid']['leave_wells_out'], 3).tolist()}")

    # 4. final models on all producers, members 0..n_tr-1
    OUTM.mkdir(parents=True, exist_ok=True)
    for c in sorted(set(pick.values()) - {ANA}):
        m, _ = fit_predict(c, X[tr & ~in_val], Ys[tr & ~in_val], X[in_val], Ys[in_val], X[:1])
        if c == "PW-XGB":
            for q, mq in enumerate(m):
                mq.save_model(str(OUTM / f"pw_xgb_{QN[q]}.json"))
        else:
            torch.save({"state": m.state_dict(), "kind": "lstm" if c == "PW-LSTM" else "fno",
                        "n_features": X.shape[2], "T": X.shape[1]}, OUTM / f"{c.lower().replace('-', '_')}.pt")
    (OUTM / "perwell_choice.json").write_text(json.dumps({"per_quantity": pick, "y_scale": ysc.tolist(),
                                                          "features": list(FEATURES) + (list(GEO_FEATURES) if USE_GEO else []),
                                                          "geo": USE_GEO,
                                                          **getattr(load, "extra", {})}, indent=1))
    WM.mkdir(parents=True, exist_ok=True)
    (WM / "perwell.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(WM / "perwell_heldout.npz", Y_true=Yw[te].astype(np.float32),
                        Y_true_lwo=yt_lwo.astype(np.float32), wells=np.array(wells),
                        **{f"ho__{c}": preds_ho[c].astype(np.float32) for c in CANDS},
                        **{f"lwo__{c}": lwo[c].astype(np.float32) for c in CANDS},
                        ho__HYBRID=hyb_ho.astype(np.float32), lwo__HYBRID=hyb_lwo.astype(np.float32))
    log(f"saved {OUTM} and {WM / 'perwell.json'}")


def analytic_only():
    """--analytic-only: add the analytical row to an existing perwell.json without refitting."""
    jf = WM / "perwell.json"
    res = json.loads(jf.read_text())
    X, Yw, wells, si = load()
    n_pr = len(wells)
    N = X.shape[0] // n_pr
    a, b = res["held_out_members"]
    te = np.repeat(np.arange(N), n_pr) >= a
    pa = add_analytic(res, np.arange(a, b + 1), wells, Yw[te])
    # re-pick the per-well hybrid with the analytical model in the competition, from the saved predictions
    z = dict(np.load(WM / "perwell_heldout.npz"))
    ho = {c: z[f"ho__{c}"] for c in CANDS}
    lw = {c: z[f"lwo__{c}"] for c in CANDS}
    ho[ANA] = pa
    lw[ANA] = pa[np.argsort(np.argsort(np.arange(len(pa))))]  # same row order as Y_true_lwo (all held-out rows)
    _k = "leave_wells_out_sur" if "leave_wells_out_sur" in res else "leave_wells_out"
    pick = {QN[q]: min(CANDS + (ANA,), key=lambda c: res[_k][c][q]) for q in range(3)}
    hyb_ho = np.stack([ho[pick[QN[q]]][..., q] for q in range(3)], -1)
    hyb_lwo = np.stack([lw[pick[QN[q]]][..., q] for q in range(3)], -1)
    res["hybrid"] = {"per_quantity": pick, "heldout": rel(hyb_ho, Yw[te]), "leave_wells_out": rel(hyb_lwo, z["Y_true_lwo"]),
                     "heldout_R2": r2(hyb_ho, Yw[te]), "leave_wells_out_R2": r2(hyb_lwo, z["Y_true_lwo"])}
    cj = OUTM / "perwell_choice.json"
    c0 = json.loads(cj.read_text())
    c0["per_quantity"] = pick
    cj.write_text(json.dumps(c0, indent=1))
    log(f"PW-HYBRID per quantity {pick}")
    jf.write_text(json.dumps(res, indent=1))
    log(f"added {ANA} to {jf}")


if __name__ == "__main__":
    # main()
    analytic_only() if "--analytic-only" in sys.argv else main()
