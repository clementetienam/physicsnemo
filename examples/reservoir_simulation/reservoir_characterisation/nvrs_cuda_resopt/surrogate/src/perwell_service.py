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
"""Producer rates for ANY set of wells on the history-matched model, from the per-well hybrid (PW-HYBRID).

Well placement (resopt.optim.forward.PerWellForward) starts this once inside WSL and sends one plan per line:

    in   {"wells": [{"i": 12, "j": 40, "k1": 1, "k2": 18}, ...]}      1-based grid indices, producers only
    out  {"t_days": [...], "rates": [[[WOPR, WWPR, WGPR] per step] per well]}   sm3/day

Model: HM_RESULTS/HM_MODELS.joblib, the model with the best R2 against the true data (meta best_by_r2;
NORNE_PLACEMENT_MODEL=BEST|MEAN|P10|P50|P90|CHAMPION overrides).  Its rock and its surrogate states give
each well the features it was trained on (utils/well_perwell.py), scaled as the training data are:
k / maxK, p / maxP, raw porosity and saturations.  The rate targets of a new well are the median targets
of the open producers (perwell_choice.json new_well_ctrl).  GPU only.

Limit: the states are those of the matched model with its own 22 producers; a new well does not change
them, so injectors do not change a producer's predicted rates.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SUR = HERE.parent
QN = ("WOPR", "WWPR", "WGPR")


def _err(msg):
    print(msg, file=sys.stderr, flush=True)


def main():
    if not torch.cuda.is_available():
        raise SystemExit("GPU only: no CUDA device")
    import joblib
    import scipy.io as sio
    from utils.well_perwell import well_rows, fill_between_anchors
    from train_well_perwell import FNONet, LSTMNet

    dev = torch.device("cuda")
    pw = SUR / "MODELS" / "PERWELL"
    ch = json.loads((pw / "perwell_choice.json").read_text())
    ysc = np.asarray(ch["y_scale"], float)
    t = np.asarray(ch["t_days"], float)
    ctrl = np.asarray(ch["new_well_ctrl"], float)                       # (T, 4)
    # one constant control for a new well, the same one the NVRS-CUDA check of a plan runs (WCONPROD ORAT
    # target, BHP lower limit): the mean over the trained steps of the open producers' median targets
    _on = lambda c: ctrl[ctrl[:, c] > 0, c].mean() if (ctrl[:, c] > 0).any() else 0.0  # noqa: E731
    ctrl_c = np.array([_on(0), ctrl[:, 1].mean(), _on(2), 1.0])
    ctrl = np.tile(ctrl_c, (len(ctrl), 1))
    models = {}
    ANA = "Analytic Peaceman"   # the per-well hybrid may pick the analytical model (2026-12-14)
    for c in sorted(set(ch["per_quantity"].values())):
        if c == ANA:
            continue
        if c == "PW-XGB":
            import xgboost as xgb
            ms = []
            for q in QN:
                m = xgb.XGBRegressor(device="cuda")
                m.load_model(str(pw / f"pw_xgb_{q}.json"))
                ms.append(m)
            models[c] = ("xgb", ms)
        else:
            ck = torch.load(pw / f"{c.lower().replace('-', '_')}.pt", map_location=dev)
            net = (LSTMNet(ck["n_features"]) if ck["kind"] == "lstm" else FNONet(ck["n_features"], ck["T"])).to(dev)
            net.load_state_dict(ck["state"])
            models[c] = ("torch", net.eval())

    hm = joblib.load(SUR / "RESULTS" / "HM_RESULTS" / "HM_MODELS.joblib")
    name = os.environ.get("NORNE_PLACEMENT_MODEL") or hm["meta"].get("best_by_r2") or (
        "CHAMPION" if "CHAMPION" in hm else "BEST")
    M = hm[name]
    conv = sio.loadmat(SUR / "data" / "conversions.mat")
    maxK, maxP = float(np.ravel(conv["maxK"])[0]), float(np.ravel(conv["maxP"])[0])
    P = np.asarray(M["PRESSURE"], np.float32)
    nx, ny, nz = P.shape[1:]
    shp = lambda a: np.reshape(np.asarray(a, np.float32), (nx, ny, nz), "F")  # noqa: E731  (Norne order)
    K = shp(M["PERM"])
    if float(K.max()) > 1.0 + 1e-6:  # mD (labelling units); the per-well models were trained on k / maxK
        K = K / maxK
    Phi = shp(M["PORO"])
    S = {k: np.asarray(M[k], np.float32)[None] for k in ("SOIL", "SGAS", "SWAT")}
    Pn = (np.minimum(P, maxP) / maxP)[None]
    # the HM saves the surrogate's all-steps states (one per report day, 247), not 10: the 10-step models
    # take rows steppi_indices-1, and the 247-step forward takes the states as they are (no interpolation).
    # Before this fix the first 10 rows (days 8..~150) were read as the 10 trained days (8..3312).
    allsteps = P.shape[0] > len(t)
    if allsteps:
        si = np.ravel(conv["steppi_indices"]).astype(int)
        PnFull, SFull = Pn, S
        Pn = PnFull[:, si - 1]
        S = {k: v[:, si - 1] for k, v in SFull.items()}
    T = min(len(t), Pn.shape[1])
    # placement over every report step (user 2026-12-12: 247, not the 10 trained ones). The matched model's
    # states exist at the trained steps; they are interpolated in time to the deck's report days, as the
    # surrogate's all-steps mode fills the steps between its anchors. Per-row models (XGBoost) predict at
    # every step; sequence models (LSTM/FNO, trained on the 10-step sequence) run on the 10 steps and their
    # rates are interpolated to the report days. NORNE_PLACEMENT_STEPS=10 keeps the old 10-step forward.
    t10 = t[:T].copy()
    tA = t10
    if os.environ.get("NORNE_PLACEMENT_STEPS", "all").strip() != "10":
        import re as _re
        _sch = (SUR / "simulator_data" / "NORPT_NOKH.SCH").read_text(errors="ignore")
        _d = np.asarray([float(x) for x in _re.findall(r"^--\s*([0-9.]+) days from start", _sch, _re.M)], float)
        _d = _d[(_d >= t10[0] - 1e-9) & (_d <= t10[-1] + 1e-9)]
        if len(_d) > T:
            tA = _d
    def _tinterp(A):  # (1, T, ...) at t10 -> (1, len(tA), ...) at tA, linear in time
        if len(tA) == T:
            return A[:, :T]
        j = np.clip(np.searchsorted(t10, tA, side="right") - 1, 0, T - 2)
        w = ((tA - t10[j]) / (t10[j + 1] - t10[j])).astype(np.float32)
        w = w.reshape((1, -1) + (1,) * (A.ndim - 2))
        return (1 - w) * A[:, j] + w * A[:, j + 1]
    PnA = _tinterp(Pn[:, :T])
    SA = {k: _tinterp(v[:, :T]) for k, v in S.items()}
    if allsteps and len(tA) == PnFull.shape[1]:   # states exist at every report day: use them directly
        PnA, SA = PnFull, SFull
    ctrlA = np.stack([np.interp(tA, t10, ctrl[:T, c]) for c in range(ctrl.shape[1])], 1)
    TA = len(tA)
    pick = ", ".join(q + " " + ch["per_quantity"][q] for q in QN)
    ana = None
    if ANA in ch["per_quantity"].values():   # analytical rates at every report day, as analytic_service.py
        from analytic_service import new_well_rates
        ana = new_well_rates(M, tA, float(ctrl_c[0]), dev)
    _err(f"perwell_service: model {name} (best by R2: {hm['meta'].get('best_by_r2')}), {pick}, "
         f"{TA} report steps (states {"at every report day" if allsteps else f"at {T} trained steps, interpolated in time"}), grid {nx}x{ny}x{nz}")
    # print(json.dumps({"ready": True, "model": name, "t_days": t[:T].tolist()}), flush=True)
    print(json.dumps({"ready": True, "model": name, "t_days": tA.tolist(), "orat": float(ctrl_c[0]),
                      "wrat": float(ctrl_c[1]), "grat": float(ctrl_c[2])}), flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            wells = json.loads(line)["wells"]
            X, XA = [], []
            for w in wells:
                kk = np.arange(int(w["k1"]) - 1, int(w["k2"]))
                cells = (np.full(len(kk), int(w["i"]) - 1), np.full(len(kk), int(w["j"]) - 1), kk)
                X.append(well_rows(Pn[:, :T], S["SOIL"][:, :T], S["SGAS"][:, :T], S["SWAT"][:, :T],
                                   K[None], Phi[None], cells, ctrl[:T], t[:T], nz, t_scale=t10[-1])[0])
                if False:  # XA unused: the models run at the trained steps, then the anchor fill
                    XA.append(well_rows(PnA, SA["SOIL"], SA["SGAS"], SA["SWAT"],
                                        K[None], Phi[None], cells, ctrlA, tA, nz, t_scale=t10[-1])[0])
            X = np.asarray(X, np.float32)                               # (n_wells, T, 14)
            XA = np.asarray(XA, np.float32) if TA != T else X           # (n_wells, TA, 14)
            # out = np.zeros((len(X), TA, 3))
            # for q, qn in enumerate(QN):
            #     kind, m = models[ch["per_quantity"][qn]]
            #     if kind == "xgb":   # per row: every report step directly
            #         p = m[q].predict(XA.reshape(-1, XA.shape[2])).reshape(len(XA), TA)
            #     else:               # sequence model: its 10 trained steps, then interpolated in time
            #         with torch.no_grad():
            #             p10 = m(torch.tensor(X, device=dev)).cpu().numpy()[..., q]
            #         p = p10 if TA == T else np.stack([np.interp(tA, t10, r) for r in p10])
            #     out[..., q] = np.clip(p, 0, None) * ysc[q]
            # as the HM/compare forward: every model at the 10 trained steps only (where it was trained),
            # the other report days filled from those anchors (constant target: linear in time)
            r10 = np.zeros((len(X), T, 3))
            for q, qn in enumerate(QN):
                if ch["per_quantity"][qn] == ANA:
                    continue
                kind, m = models[ch["per_quantity"][qn]]
                if kind == "xgb":
                    p = m[q].predict(X.reshape(-1, X.shape[2])).reshape(len(X), T)
                else:
                    with torch.no_grad():
                        p = m(torch.tensor(X, device=dev)).cpu().numpy()[..., q]
                r10[..., q] = np.clip(p, 0, None) * ysc[q]
            out = r10 if TA == T else fill_between_anchors(r10, t10, tA, None)
            if ana is not None:
                qa = ana([(int(w["i"]), int(w["j"]), int(w["k1"]), int(w["k2"])) for w in wells])  # (W, TA, 3)
                for q, qn in enumerate(QN):
                    if ch["per_quantity"][qn] == ANA:
                        out[..., q] = qa[..., q]
            print(json.dumps({"t_days": tA.tolist(), "rates": out.tolist()}), flush=True)
        except Exception as ex:  # one bad plan must not end the service
            print(json.dumps({"error": f"{type(ex).__name__}: {ex}"}), flush=True)


if __name__ == "__main__":
    main()
