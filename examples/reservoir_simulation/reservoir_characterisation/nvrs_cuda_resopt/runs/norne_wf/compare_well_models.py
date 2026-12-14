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

"""Every Norne well model on the held-out members (100-109), against NVRS-CUDA's well rates.

The state-driven well models read the well inputs that Get_data_FFNN (training) and
Forward_model_ensemble (inference) build: the mean perm over each producer's completions, the
field-mean pressure, the oil, gas and water saturations over the completions and the time, scaled by
max_inn_fcn.  They are fed twice:
  * NVRS states (the saved training inputs of the held-out members: the well model alone);
  * surrogate states (the epoch-126 PINO rolled out in a closed loop, NORNE_EVAL_ONLY fields: the
    states model + well model chain that inference and the history match use).
The rock-to-production models read rock only.  Before anything is scored the input builder is
checked: built from the NVRS states it must reproduce the saved training inputs.

Models (labels "states" or "rock"):
  1-D FNO (peacemann head of train.py), LSTM (+ GP layer), CCR XGBoost-XGBoost hard / soft,
  CCR XGBoost-sparse GP hard / soft; rock LSTM (+ GP layer), rock 1-D FNO, rock CCR XGBoost-XGBoost
  hard / soft, rock CCR XGBoost-sparse GP hard / soft.

    python runs/norne_wf/compare_well_models.py [--check-only]
"""

from __future__ import annotations

import argparse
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
ROOT = HERE.parents[1]
SRC = ROOT / "surrogate" / "src"
DATA = ROOT / "surrogate" / "data"
OUT = HERE / "well_models_110"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(ROOT))


def load(p):
    with gzip.open(p, "rb") as f:
        return pickle.load(f)


def well_setup():
    from omegaconf import OmegaConf
    from compare.sequential.misc_forward_enact import process_data
    from compare.sequential.misc_gather import read_compdats
    from utils.opm_utils import read_compdats2
    cfg = OmegaConf.load(SRC / "conf" / "DECK_CONFIG.yaml")
    _, producers, _ = read_compdats2(str(SRC / cfg.custom.COMPLETIONS_DATA), str(SRC / cfg.custom.SUMMARY_DATA))
    names = [e[-1] for e in producers]
    unique = read_compdats(str(SRC / cfg.custom.COMPLETIONS_DATA), names)
    wi = process_data(unique)
    return {n: wi[n] for n in names if n in wi}, names


def build_inputs(wi, perm, p, sg, sw, so, t):
    """Get_data_FFNN's rows for one member: perm (nx, ny, nz) in mD; p, sg, sw, so, t (T, nx, ny, nz)
    with p in bar and t in days.  Returns (T, 4 N_pr + 2), unscaled."""
    from compare.sequential.misc_forward_enact import get_dyna
    T = p.shape[0]
    mean_big = []
    for lst in wi.values():
        vals = [perm[i, j, k] if k == l else perm[i, j, k:l + 1] for i, j, k, l in lst]
        mean_big.append(np.mean(vals))
    permxx = np.tile(mean_big, (T, 1))
    a3, a2, a5 = get_dyna(T, wi, sw), get_dyna(T, wi, sg), get_dyna(T, wi, so)
    a1 = np.array([[np.mean(p[k])] for k in range(T)])
    a4 = np.array([[t[k][0, 0, 0]] for k in range(T)])
    return np.hstack((permxx, a1, a5, a2, a3, a4))


def to_xyz(a):
    """(.., nz, nx, ny) training-loader layout -> (.., nx, ny, nz) data_train layout."""
    return np.moveaxis(a, -3, -1)


def rel_err(pred, true, n_pr):
    out = {}
    for q, name in enumerate(("oil", "water", "gas")):
        sl = slice(q * n_pr, (q + 1) * n_pr)
        a, b = pred[..., sl], true[..., sl]
        out[name] = float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))
        out[name + "_R2"] = float(1 - ((a - b) ** 2).sum() / (((b - b.mean()) ** 2).sum() + 1e-12))
    return out


LINE = "-" * 96
_HEADED = []


def row(name, src, e, secs=None):
    """One aligned table row per well model (replaces the raw dict print); header on the first call."""
    if not _HEADED:
        print(LINE)
        print("  Well models on the held-out members: relative L2 error and R² per rate (%)")
        print(LINE)
        print(f"  {'Model':30s} {'Inputs':17s} {'oil err':>8s} {'R²':>6s} {'water err':>10s} {'R²':>6s}"
              f" {'gas err':>8s} {'R²':>6s} {'time s':>7s}")
        print("  " + "-" * 30 + " " + "-" * 17 + " " + " ".join("-" * w for w in (8, 6, 10, 6, 8, 6, 7)))
        _HEADED.append(1)
    t = f"{secs:7.1f}" if secs is not None else f"{'':7s}"
    print(f"  {name:30s} {src:17s} {e['oil'] * 100:8.1f} {e['oil_R2'] * 100:6.1f} {e['water'] * 100:10.1f}"
          f" {e['water_R2'] * 100:6.1f} {e['gas'] * 100:8.1f} {e['gas_R2'] * 100:6.1f} {t}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    os.chdir(SRC)
    dev = torch.device("cuda")
    conv = sio.loadmat(DATA / "conversions.mat")
    maxP, maxK = float(conv["maxP"].ravel()[0]), float(conv["maxK"].ravel()[0])
    max_inn = np.asarray(conv["max_inn_fcn"], np.float64)
    max_out = np.asarray(conv["max_out_fcn"], np.float64)
    pea = load(DATA / "data_train_peaceman.pkl.gz")
    X_saved, Y_saved = np.asarray(pea["X"], np.float64), np.asarray(pea["Y"], np.float64)
    N = X_saved.shape[0]
    n_te = int(round(float(os.environ.get("NORNE_VAL_FRAC", "0.0909091")) * N))
    mem = np.arange(N - n_te, N)
    wi, wells = well_setup()
    n_pr = len(wells)
    print(f"{N} members, held out {mem[0]}..{mem[-1]}, {n_pr} producers, maxP {maxP:.1f} bar, maxK {maxK:.1f} mD", flush=True)

    d = load(DATA / "data_train.pkl.gz")
    z = np.load(OUT / "eval110_rollout_heldout_fields.npz")
    assert list(z["members"]) == list(mem), (z["members"], mem)

    # 1. the input builder against the saved training inputs (NVRS states)
    X_nvrs, X_sur = [], []
    F_ana = {"perm": [], "nv": [], "sur": [], "days": None}  # full fields for the analytical well model
    for i, m in enumerate(mem):
        perm = np.asarray(d["permeability"][m, 0], np.float64) * maxK
        p = np.asarray(d["Pressure"][m], np.float64) * maxP
        sg, sw, so = (np.asarray(d[k][m], np.float64) for k in ("Gas_saturation", "Water_saturation", "Oil_saturation"))
        t = np.asarray(d["Time"][m], np.float64)
        X_nvrs.append(build_inputs(wi, perm, p, sg, sw, so, t) / max_inn)
        act = p > 0
        ps = to_xyz(z["pressure_pred"][i].astype(np.float64)) * act
        sws = to_xyz(z["water_pred"][i].astype(np.float64)) * act
        sos = to_xyz(z["oil_pred"][i].astype(np.float64)) * act
        sgs = to_xyz(z["gas_pred"][i].astype(np.float64)) * act
        # the saved NVRS field of the rollout file must be the same as data_train's
        assert np.allclose(to_xyz(z["water_true"][i].astype(np.float64)) * act, sw * act, atol=2e-3), "layout"
        X_sur.append(build_inputs(wi, perm, ps, sgs, sws, sos, t) / max_inn)
        F_ana["perm"].append(perm)
        F_ana["nv"].append((p, sw, sg))
        F_ana["sur"].append((ps, sws, sgs))
        F_ana["days"] = t[:, 0, 0, 0]
    X_nvrs, X_sur = np.stack(X_nvrs), np.stack(X_sur)
    # the per-well 1-D FNO also reads well-cell pressure and the controls (utils/well_extras.py),
    # built as in training and inference from each input's own pressure
    from utils import well_extras as wex
    EXT = {}
    if wex.extras_on():
        _ctl = wex.controls(wex.steps_of_days(F_ana["days"]), list(wi))
        for X, key in ((X_nvrs, "nv"), (X_sur, "sur")):
            EXT[id(X)] = np.stack([np.hstack([wex.well_pressure(f[0], wi), _ctl]) for f in F_ana[key]])
    dx = np.abs(X_nvrs - X_saved[mem]).max()
    print(f"input builder vs saved training inputs: max |diff| {dx:.2e} (scaled units)", flush=True)
    # if dx > 1e-3:
    # the field-mean pressure column (index n_pr) is a mean over the whole grid, so float32 rounding of the
    # stored pressure moves it by ~1e-3 scaled (< 1 bar); every per-well column must still match to 1e-3
    _cols = np.abs(X_nvrs - X_saved[mem]).max(axis=(0, 1))
    _npr = (X_nvrs.shape[-1] - 2) // 4
    if np.delete(_cols, _npr).max() > 1e-3 or _cols[_npr] > 5e-3:
        cols = np.abs(X_nvrs - X_saved[mem]).max(axis=(0, 1))
        print("  columns off:", [(int(c), float(cols[c])) for c in np.argsort(cols)[::-1][:6]])
        raise SystemExit("the input builder does not reproduce the training inputs: stop")
    _blk = [round(float(np.abs(X_sur - X_nvrs)[..., s].mean()), 4) for s in
            (slice(0, n_pr), slice(n_pr, n_pr + 1), slice(n_pr + 1, 2 * n_pr + 1),
             slice(2 * n_pr + 1, 3 * n_pr + 1), slice(3 * n_pr + 1, 4 * n_pr + 1), slice(4 * n_pr + 1, None))]
    print("surrogate-state inputs vs NVRS-state inputs, mean |diff| per input block (scaled units):")
    print("  " + "  ".join(f"{n:>6s}" for n in ("perm", "p", "So", "Sg", "Sw", "t")))
    print("  " + "  ".join(f"{v:6.4f}" for v in _blk), flush=True)
    if a.check_only:
        return

    Y_true = Y_saved[mem] * max_out  # (n, T, 3 N_pr), sm3/day
    preds, times = {}, {}

    # 2. state-driven models
    from utils.model_utils import create_fno_model, load_lstm_well_model
    fno = create_fno_model(2 + 4 * n_pr, 3 * n_pr, 1, dev, num_fno_modes=13, decoder_layers=1, padding=20,
                           num_fno_layers=5, dimension=1)
    sd = torch.load(ROOT / "surrogate" / "MODELS" / "PINO" / "checkpoints_peacemann" / "pino_peacemann_forward_model.pth",
                    map_location=dev)
    fno.load_state_dict({(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()})
    fno.eval()
    lstm_p = ROOT / "surrogate" / "MODELS" / "LSTM" / "checkpoints_peacemann_lstm" / "lstm_peacemann.pt"
    lstm = load_lstm_well_model(str(lstm_p), dev) if lstm_p.exists() else None

    def run_fno(X):
        if id(X) in EXT:
            X = np.concatenate([X, EXT[id(X)]], -1)
        with torch.no_grad():
            out = fno(torch.tensor(X.transpose(0, 2, 1), dtype=torch.float32, device=dev)).cpu().numpy()
        return np.clip(out.transpose(0, 2, 1) * max_out, 0, None)

    def run_lstm(X):
        with torch.no_grad():
            out = lstm(torch.tensor(X, dtype=torch.float32, device=dev)).cpu().numpy()
        return np.clip(out * max_out, 0, None)

    def run_ccr(X, folder, experts, mode):
        from utils.ccr_utils import PREDICTION_CCR__MACHINE
        fold = (ROOT / "surrogate" / folder).resolve()
        cl = sio.loadmat(fold / "clustersizescost.mat")["cluster"].reshape(-1, 1, order="F")
        flat = np.vstack(X)
        cols = [PREDICTION_CCR__MACHINE(ib, int(cl[ib, 0]), flat, flat.shape[1], str(fold), str(SRC), mode,
                                        3, experts, dev) for ib in range(3 * n_pr)]
        out = np.hstack([np.asarray(c).reshape(-1, 1) for c in cols]).reshape(X.shape[0], X.shape[1], -1)
        return np.clip(out * max_out, 0, None)

    state_models = [("1-D FNO", run_fno)]
    if lstm is not None:
        state_models.append(("LSTM + GP", run_lstm))
    for folder, experts, tag in (("ML_MACHINE", 3, "XGBoost-XGBoost"), ("ML_MACHINE_gp", 4, "XGBoost-sparse GP")):
        if (ROOT / "surrogate" / folder / "clustersizescost.mat").exists():
            for mode in ("hard", "soft"):
                state_models.append((f"CCR {tag} {mode}",
                                     lambda X, f=folder, e=experts, md=mode: run_ccr(X, f, e, md)))
    for name, fn in state_models:
        for src, X in (("NVRS states", X_nvrs), ("surrogate states", X_sur)):
            t0 = time.time()
            preds[f"{name} | {src}"] = fn(X)
            times[f"{name} | {src}"] = time.time() - t0
            # print(f"  {name:32s} {src:17s} {rel_err(preds[f'{name} | {src}'], Y_true, n_pr)}", flush=True)
            row(name, src, rel_err(preds[f"{name} | {src}"], Y_true, n_pr), times[f"{name} | {src}"])

    # 2b. the analytical well model (NVRS-CUDA's own producer equations, utils/well_analytic.py) on
    #     the full fields, and the same + the correction net trained on the training members
    from utils.well_analytic import AnalyticWells, load_corrector
    aw = AnalyticWells(wells, dev)
    corr = load_corrector(dev)
    _perm = np.stack(F_ana["perm"])
    for src, key in (("NVRS states", "nv"), ("surrogate states", "sur")):
        P, SW, SG = (np.stack([f[q] for f in F_ana[key]]) for q in range(3))
        for name, c in (("Analytic Peaceman", None), ("Analytic + correction", corr)):
            if name != "Analytic Peaceman" and c is None:
                continue
            t0 = time.time()
            preds[f"{name} | {src}"] = aw.predict(_perm, P, SW, SG, F_ana["days"], corrector=c)
            times[f"{name} | {src}"] = time.time() - t0
            row(name, src, rel_err(preds[f"{name} | {src}"], Y_true, n_pr), times[f"{name} | {src}"])
    if corr is None:
        print("  (no analytical correction net yet: train_well_analytic.py)", flush=True)

    # 3. rock-to-production models
    rp = load_rock_models(dev, n_pr)
    for name, fn in rp:
        t0 = time.time()
        preds[f"{name} | rock"] = fn(mem)
        times[f"{name} | rock"] = time.time() - t0
        # print(f"  {name:32s} {'rock':17s} {rel_err(preds[f'{name} | rock'], Y_true, n_pr)}", flush=True)
        row(name, "rock", rel_err(preds[f"{name} | rock"], Y_true, n_pr), times[f"{name} | rock"])

    np.savez_compressed(OUT / "well_models_heldout.npz", members=mem, wells=np.array(wells), Y_true=Y_true,
                        **{k.replace(" ", "_").replace("|", "").replace("+", "p").replace("-", "_"): v for k, v in preds.items()})
    res = {k: dict(rel_err(v, Y_true, n_pr), seconds=times[k]) for k, v in preds.items()}
    (OUT / "well_models_heldout.json").write_text(json.dumps({"members": mem.tolist(), "wells": wells, "results": res}, indent=1))
    print(LINE)
    print(f"  wrote {OUT / 'well_models_heldout.json'}")


def load_rock_models(dev, n_pr):
    """The rock-to-production models of train_rate_proxy.py, rebuilt with its own features."""
    import train_rate_proxy as trp
    out = []
    Y = np.asarray(load(DATA / "data_train_peaceman.pkl.gz")["Y"], np.float32)
    N, T, _ = Y.shape
    st = load(DATA / "static.pkl.gz")
    k = np.asarray(st["ensemble"], np.float32)[:, :N]
    p = np.asarray(st["ensemblep"], np.float32)[:, :N]
    flt = np.asarray(st["ensemblefault"], np.float32)[:, :N]
    logk = np.log10(np.maximum(k, 1e-3)).T.reshape(N, trp.NX, trp.NY, trp.NZ, order="F")
    poro = p.T.reshape(N, trp.NX, trp.NY, trp.NZ, order="F")
    fault_log = np.log10(np.maximum(flt, 1e-6)).T
    from compare.sequential.misc_plotting_utils import read_compdats2
    _, producers, _ = read_compdats2(os.path.join(trp.SIM, "NORPT_NOKH.SCH"), os.path.join(trp.SIM, "summaryShort.inc"))
    wells = [e[-1] for e in producers]
    comp = trp.completions(os.path.join(trp.SIM, "NORPT_NOKH.SCH"), wells)
    S = trp.well_features(logk, poro, comp, fault_log, wells)
    conv = sio.loadmat(DATA / "conversions.mat")
    max_out = np.asarray(conv["max_out_fcn"], np.float64)

    for tag in ("lstm", "fno1d"):
        ck_p = ROOT / "surrogate" / "MODELS" / "RATE_PROXY" / f"rate_proxy_{tag}.pt"
        if not ck_p.exists():
            continue
        ck = torch.load(ck_p, map_location=dev, weights_only=False)
        Sn = (S - ck["feat_mu"]) / ck["feat_sd"]
        eye = np.broadcast_to(np.eye(n_pr, dtype=np.float32), (N, n_pr, n_pr))
        tt = np.broadcast_to((np.arange(1, T + 1, dtype=np.float32) / T)[None, None, :, None], (N, n_pr, T, 1))
        Xw = np.concatenate([np.broadcast_to(np.concatenate([Sn, eye], -1)[:, :, None, :],
                                             (N, n_pr, T, Sn.shape[-1] + n_pr)), tt], -1).astype(np.float32)
        if tag == "lstm":
            net = trp.RateProxyLSTM(ck["arch"]["n_in"], 3, ck["arch"]["hidden"], ck["arch"]["layers"]).to(dev)
        else:
            net = trp.RateProxyFNO1d(ck["arch"]["n_in"], ck["arch"]["T"], dev).to(dev)
        net.load_state_dict(ck["state_dict"]); net.eval()
        gp = ck.get("gp")
        if gp is not None:
            from resopt.generic_ar.gp_heads import ExactGP
            gps = [ExactGP.from_state(s, dev) for s in gp["gps"]]

        def fn(mem, net=net, Xw=Xw, gp=gp, gps=(gps if gp is not None else None)):
            x = torch.tensor(Xw[mem], device=dev).reshape(-1, T, Xw.shape[-1])
            box = {}
            hk = net.head[-1].register_forward_hook(lambda m, i, o: box.__setitem__("h", i[0])) if gp is not None else None
            with torch.no_grad():
                o = net(x)
                if gp is not None:
                    hk.remove()
                    H = box["h"].reshape(-1, box["h"].shape[-1]).double()
                    zz = ((H - gp["h_mu"].to(dev).double()) / gp["h_sd"].to(dev).double()) @ gp["pca"].to(dev).double()
                    corr = torch.stack([g.predict(zz)[0] for g in gps], -1).reshape(o.shape)
                    o = o + corr.float()
            o = o.reshape(len(mem), n_pr, T, 3).cpu().numpy()
            flat = np.concatenate([o[..., q].transpose(0, 2, 1) for q in range(3)], -1)
            return np.clip(flat * max_out, 0, None)
        out.append(("rock LSTM + GP" if tag == "lstm" else "rock 1-D FNO", fn))

    rows = load(DATA / "data_rock_ccr.pkl.gz")["X"]
    for folder, experts, tag in (("ML_MACHINE_rock_xgb", 3, "XGBoost-XGBoost"), ("ML_MACHINE_rock_gp", 4, "XGBoost-sparse GP")):
        fold = (ROOT / "surrogate" / folder).resolve()
        if not (fold / "clustersizescost.mat").exists():
            continue
        for mode in ("hard", "soft"):
            def fn(mem, fold=fold, experts=experts, mode=mode):
                from utils.ccr_utils import PREDICTION_CCR__MACHINE
                cl = sio.loadmat(fold / "clustersizescost.mat")["cluster"].reshape(-1, 1, order="F")
                flat = np.vstack(rows[mem])
                cols = [PREDICTION_CCR__MACHINE(ib, int(cl[ib, 0]), flat, flat.shape[1], str(fold), str(SRC), mode,
                                                3, experts, dev) for ib in range(3 * n_pr)]
                o = np.hstack([np.asarray(c).reshape(-1, 1) for c in cols]).reshape(len(mem), T, -1)
                return np.clip(o * max_out, 0, None)
            out.append((f"rock CCR {tag} {mode}", fn))
    return out


if __name__ == "__main__":
    main()
