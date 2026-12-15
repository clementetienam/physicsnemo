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
"""Placement forward check (2026-12-12): the per-well hybrid that placement uses, run over all 247 report
days on the history-matched champion's own 22 producers with their history controls, against the
NVRS-CUDA run of the same rock (the HM's NVRS-CUDA check of the champion).

The champion's states exist at the 10 trained steps; between them they are interpolated in time, exactly
as perwell_service.py does for placement. Per-row models (XGBoost) predict at every step, sequence models
(LSTM/FNO) at their 10 steps and are interpolated. So this measures how the placement forward holds up
between the trained steps, before its ranking is trusted.

Writes runs/norne_wf/reports/placement_forward_check.html (figures embedded) and the figures under
RESULTS/PLACEMENT_FORWARD_CHECK/. GPU only."""
import base64
import gzip
import io
import json
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SUR = HERE.parent
SIM = SUR / "simulator_data"
sys.path.insert(0, str(HERE))
QN = ("WOPR", "WWPR", "WGPR")
UNIT = {"WOPR": "sm3/day", "WWPR": "sm3/day", "WGPR": "sm3/day"}


def log(*a):
    print(*a, flush=True)


def main():
    if not torch.cuda.is_available():
        raise SystemExit("GPU only: no CUDA device")
    import joblib
    import scipy.io as sio
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from utils.well_perwell import well_rows, schedule_controls, completion_cells, fill_between_anchors
    from train_well_perwell import FNONet, LSTMNet
    from train_rate_proxy import completions
    from utils.opm_utils import read_compdats2
    from utils.ecl_binary import EclBinaryParser
    from utils.array_utils import find_first_numeric_row

    dev = torch.device("cuda")
    pw = SUR / "MODELS" / "PERWELL"
    ch = json.loads((pw / "perwell_choice.json").read_text())
    ysc = np.asarray(ch["y_scale"], float)
    t10 = np.asarray(ch["t_days"], float)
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

    # the champion, as placement picks it
    hm = joblib.load(SUR / "RESULTS" / "HM_RESULTS" / "HM_MODELS.joblib")
    # the champion's rock (its NVRS-CUDA run exists); the forward itself is the one placement uses
#   name = "CHAMPION" if "CHAMPION" in hm else (hm["meta"].get("best_by_r2") or "BEST")
    # 2026-12-15 (user): the same model the placement services use (NORNE_PLACEMENT_MODEL, else best by R2)
    name = os.environ.get("NORNE_PLACEMENT_MODEL") or hm["meta"].get("best_by_r2") or ("CHAMPION" if "CHAMPION" in hm else "BEST")
    M = hm[name]
    conv = sio.loadmat(SUR / "data" / "conversions.mat")
    maxK, maxP = float(np.ravel(conv["maxK"])[0]), float(np.ravel(conv["maxP"])[0])
    si = np.ravel(conv["steppi_indices"]).astype(int)
    P = np.asarray(M["PRESSURE"], np.float32)
    nS, nx, ny, nz = P.shape
    T = len(t10)
    shp = lambda a: np.reshape(np.asarray(a, np.float32), (nx, ny, nz), "F")  # noqa: E731
    K = shp(M["PERM"])
    if float(K.max()) > 1.0 + 1e-6:
        K = K / maxK
    Phi = shp(M["PORO"])
    # S = {k: np.asarray(M[k], np.float32)[None, :T] for k in ("SOIL", "SGAS", "SWAT")}
    # Pn = (np.minimum(P[:T], maxP) / maxP)[None]
    # the HM saves the surrogate's all-steps states (247 report days): the 10 trained steps are rows si-1
    # (the old [:T] read days 8..~150 as the 10 trained days)
    sch = (SIM / "NORPT_NOKH.SCH").read_text(errors="ignore")
    tA = np.asarray([float(x) for x in re.findall(r"^--\s*([0-9.]+) days from start", sch, re.M)], float)
    nA = len(tA)

    def tinterp(A):
        j = np.clip(np.searchsorted(t10, tA, side="right") - 1, 0, T - 2)
        w = np.clip((tA - t10[j]) / (t10[j + 1] - t10[j]), 0.0, 1.0).astype(np.float32)
        w = w.reshape((1, -1) + (1,) * (A.ndim - 2))
        return (1 - w) * A[:, j] + w * A[:, j + 1]

    _, pr, _ = read_compdats2(str(SIM / "NORPT_NOKH.SCH"), str(SIM / "summaryShort.inc"))
    wells = [e[-1] for e in pr]
    comp = completions(str(SIM / "NORPT_NOKH.SCH"), wells)
    ctrlA = schedule_controls(str(SIM / "NORPT_NOKH.SCH"), wells)            # (247, n_pr, 4) history controls
    ctrl10 = ctrlA[si[:T] - 1]

    def forward(PnF, SF):
        """The placement forward (per-well hybrid) on states PnF (1, nS, ...) and SF; nS = 247 report days
        (states at every day, used as they are) or 10 (the trained steps, interpolated in time)."""
        nS_ = PnF.shape[1]
        rows10 = si[:T] - 1 if nS_ > T else np.arange(T)
        S = {k: v[:, rows10] for k, v in SF.items()}
        Pn = PnF[:, rows10]
        if nS_ == nA:   # states at every report day: no interpolation
            PnA, SA = PnF, SF
        else:
            PnA, SA = tinterp(Pn), {k: tinterp(v) for k, v in S.items()}
        X10, XA = [], []
        for n, w in enumerate(wells):
            cells = completion_cells(comp[w])
            X10.append(well_rows(Pn, S["SOIL"], S["SGAS"], S["SWAT"], K[None], Phi[None], cells, ctrl10[:, n], t10,
                                 nz, t_scale=t10[-1])[0])
            XA.append(well_rows(PnA, SA["SOIL"], SA["SGAS"], SA["SWAT"], K[None], Phi[None], cells, ctrlA[:nA, n],
                                tA, nz, t_scale=t10[-1])[0])
        X10, XA = np.asarray(X10, np.float32), np.asarray(XA, np.float32)
        # out = np.zeros((len(wells), nA, 3))
        # for q, qn in enumerate(QN):
        #     kind, m = models[ch["per_quantity"][qn]]
        #     if kind == "xgb":
        #         p = m[q].predict(XA.reshape(-1, XA.shape[2])).reshape(len(XA), nA)
        #     else:
        #         with torch.no_grad():
        #             p10 = m(torch.tensor(X10, device=dev)).cpu().numpy()[..., q]
        #         p = np.stack([np.interp(tA, t10, r) for r in p10])
        #     out[..., q] = np.clip(p, 0, None) * ysc[q]
        # return out
        # as the HM/compare forward: the well model at the 10 trained steps only (where it was trained),
        # every other report day filled from those anchors against the schedule targets
        r10 = np.zeros((len(wells), T, 3))
        for q, qn in enumerate(QN):
            kind, m = models[ch["per_quantity"][qn]]
            if kind == "xgb":
                p = m[q].predict(X10.reshape(-1, X10.shape[2])).reshape(len(X10), T)
            else:
                with torch.no_grad():
                    p = m(torch.tensor(X10, device=dev)).cpu().numpy()[..., q]
            r10[..., q] = np.clip(p, 0, None) * ysc[q]
        return fill_between_anchors(r10, t10, tA, ctrlA[:nA, :, :3])

    # the HM saves the surrogate's all-steps states (247 report days): the 10 trained steps are rows si-1
    # (the old [:T] read days 8..~150 as the 10 trained days)
    SF = {k: np.asarray(M[k], np.float32)[None] for k in ("SOIL", "SGAS", "SWAT")}
    PnF = (np.minimum(P, maxP) / maxP)[None]
    pred = forward(PnF, SF)

    # NVRS-CUDA of the same rock: the HM's check run of the champion
    cj = json.loads((SUR / "RESULTS" / "HM_RESULTS" / "COMPETITION" / "competition.json").read_text())
    # cm = cj["champion"]["method"]
    # 2026-12-15: the NVRS-CUDA run of the model placed (the mean champion when the mean is placed)
    cm = cj["champion_mean"]["method"] if (name == "MEAN" and "champion_mean" in cj) else cj["champion"]["method"]
    nroot = SUR / "RESULTS" / "HM_RESULTS" / "COMPETITION" / "NVRS"
#   tag = cm if (nroot / cm).is_dir() else cj["best_of_best"]["method"]
    tag = cm if (nroot / cm).is_dir() else cj["best_of_best"]["method"]
    if name == "MEAN" and (nroot / f"{tag}_mean").is_dir():  # 2026-12-15: e.g. aREKI_mean
        tag = f"{tag}_mean"
    nd = nroot / tag
    # the same well model on NVRS-CUDA's own states of this rock (teacher-forced): separates the well model's
    # error from the surrogate's state error
    pred_tf = None
    try:
        from compare.sequential.misc_gather_utils import parse_unrst
        st = parse_unrst(str(nd / "FULLNORNE.UNRST"))
        from compare.sequential.misc_gather_utils import _parse_ech_bin
        eg = _parse_ech_bin(str(nd / "FULLNORNE.EGRID"), ("GRIDHEAD", "ACTNUM"))
        actnum = np.ravel(eg["ACTNUM"][0])
        ia = np.where(actnum == 1)[0]

        def grid(v):
            g = np.zeros(nx * ny * nz, np.float32)
            g[ia] = np.ravel(v)[: len(ia)]
            return np.reshape(g, (nx, ny, nz), "F")
        Pt = np.stack([grid(v) for v in st["PRESSURE"]])[1:]       # report 0 is the initial state
        Swt = np.stack([grid(v) for v in st["SWAT"]])[1:]
        Sgt = np.stack([grid(v) for v in st["SGAS"]])[1:]
        n_ = min(len(Pt), nA)
        if n_ == nA:
            Sot = np.clip(1.0 - Swt - Sgt, 0.0, 1.0)
            pred_tf = forward((np.minimum(Pt, maxP) / maxP)[None],
                              {"SOIL": Sot[None], "SGAS": Sgt[None], "SWAT": Swt[None]})
        else:
            log(f"  NVRS-CUDA restart has {len(Pt)} reports, not {nA}: teacher-forced check skipped")
    except Exception as ex:
        log(f"  teacher-forced check skipped: {type(ex).__name__}: {ex}")

    here = os.getcwd()
    os.chdir(nd)
    try:
        vec = EclBinaryParser("FULLNORNE").read_vectors()
    finally:
        os.chdir(here)
    tru = np.zeros_like(pred)
    for q, qn in enumerate(QN):
        v = vec[qn][wells]
        r0 = find_first_numeric_row(v)
        a = v.iloc[r0:].to_numpy(float)[:nA, :]
        tru[:, :a.shape[0], q] = np.clip(a.T, 0, None)

    trained = np.isin(np.arange(1, nA + 1), si[:T])
    rows = []
    runs_ = [("surrogate states", pred)] + ([("NVRS-CUDA states", pred_tf)] if pred_tf is not None else [])
    for src, pr_ in runs_:
        for q, qn in enumerate(QN):
            for lab, msk in (("all 247 steps", np.ones(nA, bool)), ("the 10 trained steps", trained),
                             ("between them (237 steps)", ~trained)):
                y, f = tru[:, msk, q].ravel(), pr_[:, msk, q].ravel()
                r2 = 1 - np.sum((y - f) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12)
                rmse = float(np.sqrt(np.mean((y - f) ** 2)))
                rows.append((src, qn, lab, r2, rmse))
                log(f"  {src:17s} {qn:5s} {lab:26s} R2 {r2:7.4f}  RMSE {rmse:12.4g} {UNIT[qn]}")

    out = SUR / "RESULTS" / "PLACEMENT_FORWARD_CHECK"
    out.mkdir(parents=True, exist_ok=True)
    figs = []
    for q, qn in enumerate(QN):
        fig, axs = plt.subplots(5, 5, figsize=(26, 22))
        for n, w in enumerate(wells):
            ax = axs.flat[n]
            ax.plot(tA, pred[n, :, q], color="#1f77b4", lw=2.0, label="placement forward on surrogate states")
            if pred_tf is not None:
                ax.plot(tA, pred_tf[n, :, q], color="green", lw=1.5, ls="--",
                        label="same well model on NVRS-CUDA states")
            ax.plot(tA, tru[n, :, q], "o", color="red", ms=2.5, label="NVRS-CUDA")
            ax.plot(tA, tru[n, :, q], color="red", lw=0.6)
            for d in t10:
                ax.axvline(d, color="0.6", ls=":", lw=0.8)
            ax.set_title(w, fontsize=15, fontweight="bold")
            ax.tick_params(labelsize=11)
            ax.set_xlabel("Time (days)", fontsize=12)
        for ax in list(axs.flat)[len(wells):]:
            ax.axis("off")
        axs.flat[0].legend(fontsize=11, loc="upper left")
        fig.suptitle(f"{qn} ({UNIT[qn]}): placement forward over 247 report steps vs NVRS-CUDA, matched model "
                     f"{name}; dotted lines = the 10 trained steps", fontsize=20, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        p = out / f"placement_forward_{qn}.png"
        fig.savefig(p, dpi=90)
        plt.close(fig)
        figs.append(p)

    def img(p):
        return f"<img src='data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}' style='width:100%'>"
    tab = "".join(f"<tr><td>{e}</td><td>{a}</td><td>{b}</td><td><b>{c:.4f}</b></td><td>{d:.4g}</td></tr>"
                  for e, a, b, c, d in rows)
    html = (f"<html><head><meta charset='utf-8'><title>Placement forward check</title>"
            "<style>body{font-family:Arial;margin:24px}td,th{border:1px solid #bbb;padding:4px 10px}"
            "table{border-collapse:collapse}</style></head><body>"
            "<h1>Placement forward check: 247 report steps vs NVRS-CUDA</h1>"
            f"<p>The forward placement uses (per-well hybrid: {', '.join(q + ' ' + ch['per_quantity'][q] for q in QN)}) "
            f"on the matched model <b>{name}</b>'s own 22 producers with their history controls, against NVRS-CUDA "
            f"on the same rock (HM check run <b>{tag}</b>). States between the 10 trained steps are interpolated in "
            "time; XGBoost predicts every step, sequence models their 10 steps, interpolated.</p>"
            f"<table><tr><th>States fed to the well model</th><th>Rate</th><th>Steps</th><th>R2</th><th>RMSE (sm3/day)</th></tr>{tab}</table>"
            + "".join(f"<h2>{p.stem.replace('_', ' ')}</h2>{img(p)}" for p in figs) + "</body></html>")
    rep = SUR.parent / "runs" / "norne_wf" / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "placement_forward_check.html").write_text(html, encoding="utf-8")
    log(f"  wrote {rep / 'placement_forward_check.html'}")


if __name__ == "__main__":
    main()
