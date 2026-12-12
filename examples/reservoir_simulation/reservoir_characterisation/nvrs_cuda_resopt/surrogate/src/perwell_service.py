# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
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
    from utils.well_perwell import well_rows
    from train_well_perwell import FNONet, LSTMNet

    dev = torch.device("cuda")
    pw = SUR / "MODELS" / "PERWELL"
    ch = json.loads((pw / "perwell_choice.json").read_text())
    ysc = np.asarray(ch["y_scale"], float)
    t = np.asarray(ch["t_days"], float)
    ctrl = np.asarray(ch["new_well_ctrl"], float)                       # (T, 4)
    models = {}
    for c in sorted(set(ch["per_quantity"].values())):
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
    T = min(len(t), P.shape[0])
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
    ctrlA = np.stack([np.interp(tA, t10, ctrl[:T, c]) for c in range(ctrl.shape[1])], 1)
    TA = len(tA)
    pick = ", ".join(q + " " + ch["per_quantity"][q] for q in QN)
    _err(f"perwell_service: model {name} (best by R2: {hm['meta'].get('best_by_r2')}), {pick}, "
         f"{TA} report steps (states at {T} trained steps, interpolated in time), grid {nx}x{ny}x{nz}")
    # print(json.dumps({"ready": True, "model": name, "t_days": t[:T].tolist()}), flush=True)
    print(json.dumps({"ready": True, "model": name, "t_days": tA.tolist()}), flush=True)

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
                                   K[None], Phi[None], cells, ctrl[:T], t[:T], nz)[0])
                if TA != T:
                    XA.append(well_rows(PnA, SA["SOIL"], SA["SGAS"], SA["SWAT"],
                                        K[None], Phi[None], cells, ctrlA, tA, nz)[0])
            X = np.asarray(X, np.float32)                               # (n_wells, T, 14)
            XA = np.asarray(XA, np.float32) if TA != T else X           # (n_wells, TA, 14)
            out = np.zeros((len(X), TA, 3))
            for q, qn in enumerate(QN):
                kind, m = models[ch["per_quantity"][qn]]
                if kind == "xgb":   # per row: every report step directly
                    p = m[q].predict(XA.reshape(-1, XA.shape[2])).reshape(len(XA), TA)
                else:               # sequence model: its 10 trained steps, then interpolated in time
                    with torch.no_grad():
                        p10 = m(torch.tensor(X, device=dev)).cpu().numpy()[..., q]
                    p = p10 if TA == T else np.stack([np.interp(tA, t10, r) for r in p10])
                out[..., q] = np.clip(p, 0, None) * ysc[q]
            print(json.dumps({"t_days": tA.tolist(), "rates": out.tolist()}), flush=True)
        except Exception as ex:  # one bad plan must not end the service
            print(json.dumps({"error": f"{type(ex).__name__}: {ex}"}), flush=True)


if __name__ == "__main__":
    main()
