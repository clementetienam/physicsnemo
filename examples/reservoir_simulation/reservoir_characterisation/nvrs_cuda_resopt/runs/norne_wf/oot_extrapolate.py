#!/usr/bin/env python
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
"""Out-of-time inference: how well the surrogate and every well model extrapolate past the trained time range.

    python oot_extrapolate.py --end-day 4500                  # member 105 (held out), report steps every 30 days
    python oot_extrapolate.py --end-day 3650 --dt 60 --member 9
    python oot_extrapolate.py --end-day 4500 --score-only     # rescore a finished run (no GPU run again)

1. Deck: surrogate/simulator_data is copied to surrogate/simulator_data_oot_gui (the original FULLNORNE.DATA and
   NORPT_NOKH.SCH are never touched) and the schedule gets report steps every --dt days from its last day to
   --end-day, the last well controls held.
2. One run of inference.py over every report step of that deck (NORNE_ALL_STEPS): the surrogate states and the
   hybrid well model (exactly the inference chain) and one NVRS-CUDA run of the same member.  The 3-D field maps
   are drawn at 10 report steps (4 inside the trained time range, 6 past it); NORNE_DUMP_STATES keeps the
   states of every step.
3. Every well model is run on those states at every report step (the state models on the surrogate's states,
   the inference chain, and on NVRS-CUDA's, the well model alone; the rock models on the rock with time pushed
   past the trained range) and scored against NVRS-CUDA's rates, inside and past the trained time range.  The
   models are ranked on R2 past the trained range (mean of oil, water and gas).
Results: surrogate/RESULTS/OOT/oot_d<end>_m<member>/ (oot.json, the figures, the 10 maps); the GUI's
Out-of-time tab shows the newest.  GPU for the run and the models; plots on the CPU.
"""
from __future__ import annotations

import argparse
import datetime as dt_
import gzip
import json
import math
import os
import pickle
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
R = H.parents[1]
SUR = R / "surrogate"
SRC = SUR / "src"
DATA = SUR / "data"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(R))
sys.path.insert(0, str(H))
QN = ("WOPR", "WWPR", "WGPR")
QL = {"WOPR": "oil", "WWPR": "water", "WGPR": "gas"}
FIELDS = (("pressure", "Pressure"), ("water", "Water saturation"), ("oil", "Oil saturation"), ("gas", "Gas saturation"))
LINE = "-" * 96
MON = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
OV = ["custom.fno_type=PINO", "custom.ntrain=110", "custom.interest=No", "custom.enter=No", "custom.file_response=no",
      "custom.reset_models=No", "custom.model_Distributed=2"]


def say(s=""):
    print(s, flush=True)


def report_days(deck):
    from resopt.ml.dt_predictor import schedule_steps
    return np.array([s.t1 for s in schedule_steps(Path(deck))], float)


def start_date(deck):
    txt = Path(deck).read_text(errors="replace")
    m = re.search(r"^START\s*\n\s*(\d+)\s+'?([A-Za-z]{3})'?\s+(\d{4})", txt, re.M)
    if not m:
        raise SystemExit(f"no START date in {deck}")
    return dt_.date(int(m[3]), MON.index(m[2].upper()) + 1, int(m[1]))


def make_deck(end_day, dstep):
    """surrogate/simulator_data_oot_gui: the deck with report steps every dstep days from the last report day
    to end_day, the last controls held.  Returns (deck, last trained day, all report days)."""
    src, oot = SUR / "simulator_data", SUR / "simulator_data_oot_gui"
    if oot.exists():
        shutil.rmtree(oot)
    oot.mkdir(parents=True)
    for f in src.iterdir():
        if f.name.startswith("Flow_before_") or f.suffix.upper() in (".RSM", ".UNRST", ".SMSPEC", ".UNSMRY"):
            continue
        (shutil.copytree if f.is_dir() else shutil.copy2)(f, oot / f.name)
    deck = oot / "FULLNORNE.DATA"
    last = float(report_days(src / "FULLNORNE.DATA")[-1])
    if end_day <= last + 1:
        raise SystemExit(f"--end-day {end_day:g} is inside the trained time range (last report day {last:g})")
    t0 = start_date(deck)
    n = int(math.ceil((end_day - last) / dstep))
    days = [min(last + dstep * (k + 1), end_day) for k in range(n)]
    sch = oot / "NORPT_NOKH.SCH"
    s = sch.read_text(errors="replace")
    nl = "\r\n" if "\r\n" in s else "\n"
    i = s.rstrip().rfind("END")
    if i <= 0 or s[i:].strip() != "END":
        raise SystemExit("the schedule does not end with END")
    add = [f"-- out-of-time test: {n} report steps past day {last:g}, every {dstep:g} days, last controls held", ""]
    for d in days:
        c = t0 + dt_.timedelta(days=round(d))
        add.append(f"DATES{nl} {c.day} '{MON[c.month - 1]}' {c.year} /{nl}/{nl}")
    sch.write_text(s[:i] + nl.join(add) + nl + "END" + nl, newline="")
    full = report_days(deck)
    say(f"  deck: {n} report steps added past day {last:g} to day {full[-1]:g} ({len(full)} report steps in all)")
    return deck, last, full


def plot_steps(n_hist, n_all):
    """10 report steps (1-based) to draw: 4 inside the trained range (ending at its last step), 6 past it."""
    n_oot = n_all - n_hist
    k_out = min(6, n_oot)
    k_in = 10 - k_out
    inn = np.unique(np.round(np.linspace(1, n_hist, k_in + 1)[1:]).astype(int))
    out = np.unique(np.round(np.linspace(n_hist + 1, n_all, k_out)).astype(int)) if k_out else np.array([], int)
    return sorted(set(inn.tolist()) | set(out.tolist()))


def run(deck, n_all, member, dump, steps10, gpu):
    env = dict(os.environ, OOT_VLINE_DAY=f"{float(report_days(SUR / 'simulator_data' / 'FULLNORNE.DATA')[-1]):g}", NORNE_INFER_MEMBER=str(member), NORNE_ALL_STEPS="1", NORNE_ALL_STEPS_N=str(n_all),
               NORNE_DUMP_STATES=str(dump), NORNE_COMPARE_PLOT_STEPS=",".join(map(str, steps10)),
               NVRS_EXTRA=f"TEND      {report_days(deck)[-1]:g}", MPLBACKEND="Agg", CUDA_DEVICE_ORDER="PCI_BUS_ID",
               CUDA_VISIBLE_DEVICES=str(gpu), NVRS_GPU=str(gpu), PYTHONUNBUFFERED="1", MLFLOW_ALLOW_FILE_STORE="true",
               NORNE_VAL_FRAC=os.environ.get("NORNE_VAL_FRAC", "0.0909091"),
               RESOPT_NVRS_HOME=os.environ.get("RESOPT_NVRS_HOME", "/root/nvrs_build"),
               # NORNE_WELL_HEAD_LAYOUT=os.environ.get("NORNE_WELL_HEAD_LAYOUT", "fixed"))
               # the well head's layout comes from DECK_CONFIG (perwell), as in the chain; never forced here
               )
    log = H / "inference_oot.log"
    say(f"  running the surrogate and NVRS-CUDA on member {member} over {n_all} report steps (log: {log.name})")
    t = time.time()
    with open(log, "w") as f:
        rc = subprocess.run([sys.executable, "inference.py", *OV, "custom.file_location=../simulator_data_oot_gui",
                             "custom.DECK=../simulator_data_oot_gui/FULLNORNE.DATA"], cwd=SRC, env=env,
                            stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0 or not Path(dump).exists():
        raise SystemExit(f"inference.py failed (exit {rc}); see {log}")
    say(f"  done in {(time.time() - t) / 60:.1f} min")


def _rates(xlsx):
    import pandas as pd
    raw = pd.read_excel(xlsx, header=None)
    names = [str(x) for x in raw.iloc[1, 1:23]]
    a = raw.iloc[2:, 1:67].to_numpy(float)
    return names, a[~np.isnan(a).all(1)]


def _xyz(a, nx, ny, nz):
    a = np.asarray(a, np.float64)
    return np.moveaxis(a, 1, -1) if a.shape[1:] == (nz, nx, ny) else a


def r2(y, p):
    y, p = np.asarray(y, float).ravel(), np.asarray(p, float).ravel()
    ss = ((y - y.mean()) ** 2).sum()
    return float("nan") if ss <= 0 else float(1.0 - ((y - p) ** 2).sum() / ss)


def rel(y, p):
    return float(np.linalg.norm(np.asarray(p) - np.asarray(y)) / (np.linalg.norm(y) + 1e-12))


def score_models(out, member, last):
    """Every well model at every report step; returns (preds {name: (T, 3n)}, Y (T, 3n), names, days)."""
    import scipy.io as sio
    import torch
    import compare_well_models as cwm
    z = np.load(out / "states.npz")
    nx, ny, nz = int(z["nx"]), int(z["ny"]), int(z["nz"])
    days = np.asarray(z["days"], float)
    T = len(days)
    perm = np.reshape(np.asarray(z["perm"], np.float64), (nx, ny, nz), "F")
    st = {w: {k: _xyz(z[f"{k}_{w}"], nx, ny, nz) for k, _ in FIELDS} for w in ("true", "pred")}
    act = st["true"]["pressure"] > 0
    # the surrogate fields the chain's well models read: unmasked (inference NORNE_DUMP_STATES *_pred_raw); the
    # ACTNUM-masked ones zero 3471 cells NVRS-CUDA computes (15 producer completions).  Same on ACTNUM.
    if all(f"{k}_pred_raw" in z.files for k, _ in FIELDS):
        st["pred"] = {k: _xyz(z[f"{k}_pred_raw"], nx, ny, nz) for k, _ in FIELDS}
        say("  surrogate states: the unmasked fields the chain's well models read")
    else:
        say("  surrogate states: ACTNUM-masked dump (older run): 15 producer completions read 0, rerun for the raw fields")
    # NVRS-CUDA's oil saturation as training built it: 1 - Sw - Sg on its active cells (inference's Soil_true
    # uses the forward's cell mask, in another cell order); checked against the saved training inputs below
    st["true"]["oil"] = np.clip(act * (1.0 - st["true"]["water"] - st["true"]["gas"]), 0.0, 1.0)
    for k, _ in FIELDS:
        st["pred"][k] = st["pred"][k] * act
    # the field scores on Norne's ACTNUM (simulator_data/actnum.out), the cells the Compare page scores
    _an = SUR / "simulator_data" / "actnum.out"
    actnum = (np.reshape(np.genfromtxt(_an, dtype=float), (nx, ny, nz), "F") > 0) if _an.exists() else act[0]
    hyb = next(out.joinpath("allsteps").rglob("PEACEMANN_HYBRID/NVRS-CUDA.xlsx"))
    wells, Y = _rates(hyb)
    _, Yh = _rates(hyb.with_name("PhysicsNeMo.xlsx"))
    T = min(T, len(Y), len(Yh))
    Y, Yh, days = Y[:T], Yh[:T], days[:T]
    for w in st:
        for k in st[w]:
            st[w][k] = st[w][k][:T]
    n_pr = len(wells)
    # the anchor steps, as inference runs the well models (NORNE_AR_ANCHORS): the trained report steps, then
    # past the last one a step at least NORNE_OOT_DT_MIN (60) days after the previous anchor, and the last step.
    # The well models were trained on the trained steps only, and the sequence models read the anchor series.
    _pea0 = __import__("compare_well_models").load(DATA / "data_train_peaceman.pkl.gz")
    _mi = np.asarray(__import__("scipy.io", fromlist=["loadmat"]).loadmat(DATA / "conversions.mat")["max_inn_fcn"], float)
    _tr = np.asarray(_pea0["X"], float)[0][:, -1] * _mi[0, -1]
    A = sorted({int(np.argmin(np.abs(days - v))) for v in _tr})
    gap, lastd = float(os.environ.get("NORNE_OOT_DT_MIN", "60")), days[A[-1]]
    for k in range(A[-1] + 1, T):
        if days[k] - lastd >= gap or k == T - 1:
            A.append(k)
            lastd = days[k]
    A = np.asarray(A, int)
    say(f"  anchor steps (as inference): {[int(i) + 1 for i in A]}")
    days_all, Y_all = days, Y
    HYB_ALL["Y"] = np.clip(np.asarray(Yh, float), 0, None)  # the deployed hybrid at every report step (inference)
    days, Yh = days[A], Yh[A]
    for w in st:
        for k in st[w]:
            st[w][k] = st[w][k][A]
    act = act[A]
    T = len(A)
    os.chdir(SRC)
    dev = torch.device("cuda")
    conv = sio.loadmat(DATA / "conversions.mat")
    max_inn = np.asarray(conv["max_inn_fcn"], np.float64)
    max_out = np.asarray(conv["max_out_fcn"], np.float64)
    wi, wnames = cwm.well_setup()
    assert list(wnames) == list(wells), "well order of the run and of the well models differ"
    tt = days[:, None, None, None]
    X = {src: cwm.build_inputs(wi, perm, st[w]["pressure"], st[w]["gas"], st[w]["water"], st[w]["oil"], tt) / max_inn
         for src, w in (("surrogate states", "pred"), ("NVRS states", "true"))}
    # the input builder against the saved training inputs of this member on its trained steps (HOW YOU TRAIN
    # IS HOW YOU INFER): every column must match, or nothing is scored
    _pea = cwm.load(DATA / "data_train_peaceman.pkl.gz")
    _Xs = np.asarray(_pea["X"], np.float64)
    if member < _Xs.shape[0]:
        _S = _Xs[member]
        _ix = [int(np.argmin(np.abs(days - v))) for v in _S[:, -1] * max_inn[0, -1]]  # rows of the anchors
        _cols = np.abs(X["NVRS states"][_ix] - _S).max(axis=0)
        say(f"  input builder vs the saved training inputs of member {member} (trained steps {[int(A[i]) + 1 for i in _ix]}): "
            f"max |diff| {_cols.max():.1e}")
        if _cols.max() > 5e-3:
            raise SystemExit(f"the well-model inputs do not reproduce training (columns {np.argsort(_cols)[::-1][:6].tolist()}): stop")
    # (2026-12-15) the well-model competition's protocol (compare_well_models.py, the Compare and Well models
    # pages): the row models (CCR) read each anchor's row with its true day; the sequence models (1-D FNO,
    # LSTM) read the 10 trained steps as one sequence, as trained.  Past the trained range a sequence model
    # reads, for each later anchor, the last 9 trained steps and that anchor (its true day): the one new
    # thing it sees is the later time.  (An interpolated chain-style series did not reproduce the deployed
    # hybrid, R2 48 %; that try is in git history.)
    ntr = int((days <= last + 1e-6).sum())                       # anchors 0..ntr-1 are the trained steps
    # OOT_TIME_HOLD=1: past the trained range the time input stays at the last trained day, as the deployed
    # chain does (ccr_utils, NORNE_OOT_RESTART_DAY); default 0: the real day (the model extrapolates in time)
    TIME_HOLD = os.environ.get("OOT_TIME_HOLD", "0") == "1"
    if TIME_HOLD:
        for _src in X:
            X[_src][:, -1] = np.minimum(X[_src][:, -1], last / max_inn[0, -1])
        say(f"  time input held at day {last:g} past the trained range (OOT_TIME_HOLD=1)")
    def _seqs(Xa):
        out = [np.arange(ntr)]
        for j in range(ntr, T):
            out.append(np.r_[np.arange(1, ntr), j])
        return out
    from utils import well_extras as wex
    EXT = {}
    if wex.extras_on():
        try:
            ctl = wex.controls(wex.steps_of_days(np.minimum(days, last)), list(wi))  # controls held past the history
            for src, w in (("surrogate states", "pred"), ("NVRS states", "true")):
                EXT[src] = np.hstack([wex.well_pressure(st[w]["pressure"], wi), ctl])
        except Exception as e:
            say(f"  (1-D FNO well extras not built: {e})")
    preds = {"Hybrid (as deployed)": np.clip(Yh, 0, None)}
    from utils.model_utils import create_fno_model, load_lstm_well_model
    fno = create_fno_model(2 + 4 * n_pr, 3 * n_pr, 1, dev, num_fno_modes=13, decoder_layers=1, padding=20,
                           num_fno_layers=5, dimension=1)
    sd = torch.load(SUR / "MODELS" / "PINO" / "checkpoints_peacemann" / "pino_peacemann_forward_model.pth", map_location=dev)
    fno.load_state_dict({(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()})
    fno.eval()
    lstm_p = SUR / "MODELS" / "LSTM" / "checkpoints_peacemann_lstm" / "lstm_peacemann.pt"
    lstm = load_lstm_well_model(str(lstm_p), dev) if lstm_p.exists() else None

    def _by_seq(x, src, f):
        """inside: the 10 trained steps as one sequence; past: last 9 trained steps + the anchor (its last row)."""
        if src in EXT:
            x = np.concatenate([x, EXT[src]], -1)
        out = np.zeros((T, 3 * n_pr))
        for k, ix in enumerate(_seqs(x)):
            o = f(x[ix])
            if k == 0:
                out[:ntr] = o
            else:
                out[ntr + k - 1] = o[-1]
        return out

    def run_fno(x, src):
        def f(xs):
            with torch.no_grad():
                o = fno(torch.tensor(xs[None].transpose(0, 2, 1), dtype=torch.float32, device=dev)).cpu().numpy()
            return np.clip(o.transpose(0, 2, 1)[0] * max_out, 0, None)
        return _by_seq(x, src, f)

    def run_lstm(x, src):
        def f(xs):
            with torch.no_grad():
                o = lstm(torch.tensor(xs[None, :, :X[src].shape[1]], dtype=torch.float32, device=dev)).cpu().numpy()
            return np.clip(o[0] * max_out, 0, None)
        return _by_seq(x, src, f)

    def run_ccr(x, folder, experts, mode):
        from utils.ccr_utils import PREDICTION_CCR__MACHINE
        fold = (SUR / folder).resolve()
        cl = sio.loadmat(fold / "clustersizescost.mat")["cluster"].reshape(-1, 1, order="F")
        cols = [PREDICTION_CCR__MACHINE(ib, int(cl[ib, 0]), x, x.shape[1], str(fold), str(SRC), mode, 3, experts, dev)
                for ib in range(3 * n_pr)]
        return np.clip(np.hstack([np.asarray(c).reshape(-1, 1) for c in cols]) * max_out, 0, None)

    # sm = [("1-D FNO", run_fno)]
    # if lstm is not None:
    #     sm.append(("LSTM + GP", run_lstm))
    # (2026-12-15) the sequence models are not ranked here: fed outside the chain they do not reproduce the
    # deployed hybrid (whose oil and gas are the 1-D FNO: R2 48 % between the two), so their scores would not be
    # theirs.  The hybrid row is the chain's 1-D FNO for oil and gas.  OOT_SEQ=1 runs them anyway, unranked use only.
    # sm = []
    # if os.environ.get("OOT_SEQ", "0") == "1":
    #     sm = [("1-D FNO", run_fno)] + ([("LSTM + GP", run_lstm)] if lstm is not None else [])
    sm = [("1-D FNO", run_fno)] + ([("LSTM + GP", run_lstm)] if lstm is not None else [])
    for folder, experts, tag in (("ML_MACHINE", 3, "XGBoost-XGBoost"), ("ML_MACHINE_gp", 4, "XGBoost-sparse GP")):
        if (SUR / folder / "clustersizescost.mat").exists():
            for mode in ("hard", "soft"):
                sm.append((f"CCR {tag} {mode}", lambda x, s, f=folder, e=experts, md=mode: run_ccr(x, f, e, md)))
    # (2026-12-15, user) out of time is scored on the surrogate's states only, as the deployed chain runs;
    # NVRS-CUDA's states feed only the input-builder check above.  OOT_NVRS_STATES=1 adds them back.
    SRCS = ("surrogate states",) + (("NVRS states",) if os.environ.get("OOT_NVRS_STATES", "0") == "1" else ())
    for name, fn in sm:
        # for src in ("surrogate states", "NVRS states"):
        for src in SRCS:
            try:
                preds[f"{name} | {src}"] = fn(X[src], src)
            except Exception as e:
                say(f"  {name} on {src}: not run ({str(e)[:120]})")
    try:
        from utils.well_analytic import AnalyticWells, load_corrector
        aw, corr = AnalyticWells(wells, dev), load_corrector(dev)
        # for src, w in (("surrogate states", "pred"), ("NVRS states", "true")):
        for src, w in [(x, {"surrogate states": "pred", "NVRS states": "true"}[x]) for x in SRCS]:
            for name, c in (("Analytic Peaceman", None), ("Analytic + correction", corr)):
                if name != "Analytic Peaceman" and c is None:
                    continue
                try:
                    preds[f"{name} | {src}"] = aw.predict(perm[None], st[w]["pressure"][None], st[w]["water"][None],
                                                          st[w]["gas"][None], days, corrector=c)[0]
                except Exception as e:
                    say(f"  {name} on {src}: not run ({str(e)[:120]})")
    except Exception as e:
        say(f"  analytical well model not available: {e}")
    try:
        _h, _f = preds["Hybrid (as deployed)"], preds["1-D FNO | surrogate states"]
        say(f"  1-D FNO on the surrogate's states vs the deployed hybrid (oil and gas from the chain's FNO): R2 oil "
            f"{100 * r2(_h[:, :n_pr], _f[:, :n_pr]):.1f} %, gas {100 * r2(_h[:, 2 * n_pr:], _f[:, 2 * n_pr:]):.1f} %")
    except Exception:
        pass
    preds.update(rock_models(member, days, last, n_pr, dev, max_out))
    # the deck's open/shut flag of each producer and phase, as the deployed chain applies it (ccr_utils
    # apply_open_mask): a shut or not yet drilled well has no rate.  The deployed hybrid has it already.
    try:
        if os.environ.get("OOT_OPEN_MASK", "0") != "1":  # (2026-12-15) the competition scores without it
            raise RuntimeError("off, as the competition (OOT_OPEN_MASK=1 turns it on)")
        from utils.well_open_mask import phase_mask, steps_from_days
        _deck = str(SUR / "simulator_data_oot_gui" / "FULLNORNE.DATA")
        M = phase_mask(_deck, list(wells), steps_from_days(_deck, days))  # at the anchors
        if M is not None and M.shape[0] == T:
            for k in preds:
                if k != "Hybrid (as deployed)":
                    preds[k] = np.array(preds[k], copy=True)
                    preds[k][:, :M.shape[1]] *= M
            say(f"  open/shut flag of the deck applied to every model ({int((M == 0).sum())} shut well-steps)")
        else:
            say("  open/shut flag not applied (no mask for this deck)")
    except Exception as e:
        say(f"  open/shut flag not applied: {e}")
    return preds, Y_all, wells, days_all, A, st, actnum


def rock_models(member, days, last, n_pr, dev, max_out):
    """The rock-to-production models at the run's report days: their time feature (report step / 247) pushed past
    the trained range on the trained step spacing near its end."""
    import scipy.io as sio
    import torch
    import train_rate_proxy as trp
    import compare_well_models as cwm
    out = {}
    # hist = report_days(SUR / "simulator_data" / "FULLNORNE.DATA")
    # Tt = len(hist)
    # dlast = float(np.mean(np.diff(hist[-10:])))
    # k_eff = np.where(days <= hist[-1], np.interp(days, hist, np.arange(1, Tt + 1)), Tt + (days - hist[-1]) / dlast)
    # tt = (k_eff / Tt).astype(np.float32)
    # (2026-12-15) as train_rate_proxy.py and the competition: time = trained-step index / 10 (0.1 .. 1.0); past the
    # trained range the index goes on at the last trained spacing in days
    tr = days[days <= last + 1e-6]
    ntr = len(tr)
    dlast = float(tr[-1] - tr[-2])
    k_eff = np.where(days <= last + 1e-6, np.arange(1, len(days) + 1), ntr + (days - tr[-1]) / dlast)
    tt = (k_eff / ntr).astype(np.float32)
    if os.environ.get("OOT_TIME_HOLD", "0") == "1":
        tt = np.minimum(tt, 1.0).astype(np.float32)  # the rock models' time held at the last trained step
    T = len(days)
    # the sequences each model reads: the 10 trained steps; past them, the last 9 and that anchor
    SEQ = [np.arange(ntr)] + [np.r_[np.arange(1, ntr), j] for j in range(ntr, T)]

    def by_seq(f):
        o = np.zeros((T, 3 * n_pr))
        for kk, ix in enumerate(SEQ):
            r = f(ix)
            if kk == 0:
                o[:ntr] = r
            else:
                o[ntr + kk - 1] = r[-1]
        return o
    try:
        st = cwm.load(DATA / "static.pkl.gz")
        Y0 = np.asarray(cwm.load(DATA / "data_train_peaceman.pkl.gz")["Y"], np.float32)
        N = Y0.shape[0]
        k = np.asarray(st["ensemble"], np.float32)[:, :N]
        p = np.asarray(st["ensemblep"], np.float32)[:, :N]
        flt = np.asarray(st["ensemblefault"], np.float32)[:, :N]
        logk = np.log10(np.maximum(k, 1e-3)).T.reshape(N, trp.NX, trp.NY, trp.NZ, order="F")
        poro = p.T.reshape(N, trp.NX, trp.NY, trp.NZ, order="F")
        fault_log = np.log10(np.maximum(flt, 1e-6)).T
        from compare.sequential.misc_plotting_utils import read_compdats2
        _, producers, _ = read_compdats2(os.path.join(trp.SIM, "NORPT_NOKH.SCH"), os.path.join(trp.SIM, "summaryShort.inc"))
        wl = [e[-1] for e in producers]
        comp = trp.completions(os.path.join(trp.SIM, "NORPT_NOKH.SCH"), wl)
        S = trp.well_features(logk, poro, comp, fault_log, wl)
    except Exception as e:
        say(f"  rock models not available: {e}")
        return out
    for tag in ("lstm", "fno1d"):
        ck_p = SUR / "MODELS" / "RATE_PROXY" / f"rate_proxy_{tag}.pt"
        name = "rock LSTM + GP" if tag == "lstm" else "rock 1-D FNO"
        if not ck_p.exists():
            continue
        try:
            ck = torch.load(ck_p, map_location=dev, weights_only=False)
            Sn = (S[member:member + 1] - ck["feat_mu"]) / ck["feat_sd"]
            eye = np.eye(n_pr, dtype=np.float32)[None]
            base = np.concatenate([Sn, eye], -1)[:, :, None, :]
            Xw_all = np.concatenate([np.broadcast_to(base, (1, n_pr, T, base.shape[-1])),
                                     np.broadcast_to(tt[None, None, :, None], (1, n_pr, T, 1))], -1).astype(np.float32)
            if tag == "lstm":
                net = trp.RateProxyLSTM(ck["arch"]["n_in"], 3, ck["arch"]["hidden"], ck["arch"]["layers"]).to(dev)
            else:
                net = trp.RateProxyFNO1d(ck["arch"]["n_in"], ck["arch"]["T"], dev).to(dev)
            net.load_state_dict(ck["state_dict"])
            net.eval()
            # gp = ck.get("gp")
            # x = torch.tensor(Xw, device=dev).reshape(-1, T, Xw.shape[-1])
            # box = {}
            # hk = net.head[-1].register_forward_hook(lambda m, i, o: box.__setitem__("h", i[0])) if gp is not None else None
            # with torch.no_grad():
            # o = net(x)
            # if gp is not None:
            # from resopt.generic_ar.gp_heads import ExactGP
            # hk.remove()
            # gps = [ExactGP.from_state(s, dev) for s in gp["gps"]]
            # Hh = box["h"].reshape(-1, box["h"].shape[-1]).double()
            # zz = ((Hh - gp["h_mu"].to(dev).double()) / gp["h_sd"].to(dev).double()) @ gp["pca"].to(dev).double()
            # o = o + torch.stack([g.predict(zz)[0] for g in gps], -1).reshape(o.shape).float()
            # o = o.reshape(1, n_pr, T, 3).cpu().numpy()
            gp = ck.get("gp")
            gps = None
            if gp is not None:
                from resopt.generic_ar.gp_heads import ExactGP
                gps = [ExactGP.from_state(s_, dev) for s_ in gp["gps"]]

            def _one(ix, net=net, gp=gp, gps=gps):
                Xw = np.ascontiguousarray(Xw_all[:, :, ix])
                Tn = len(ix)
                x = torch.tensor(Xw, device=dev).reshape(-1, Tn, Xw.shape[-1])
                box = {}
                hk = net.head[-1].register_forward_hook(lambda m, i, o: box.__setitem__("h", i[0])) if gp is not None else None
                with torch.no_grad():
                    o = net(x)
                    if gp is not None:
                        hk.remove()
                        Hh = box["h"].reshape(-1, box["h"].shape[-1]).double()
                        zz = ((Hh - gp["h_mu"].to(dev).double()) / gp["h_sd"].to(dev).double()) @ gp["pca"].to(dev).double()
                        o = o + torch.stack([g.predict(zz)[0] for g in gps], -1).reshape(o.shape).float()
                o = o.reshape(1, n_pr, Tn, 3).cpu().numpy()
                return np.concatenate([o[0, :, :, q].T for q in range(3)], -1)
            # out[f"{name} | rock"] = np.clip(np.concatenate([o[0, :, :, q].T for q in range(3)], -1) * max_out, 0, None)
            out[f"{name} | rock"] = np.clip(by_seq(_one) * max_out, 0, None)
        except Exception as e:
            say(f"  {name}: cannot run past the trained range ({str(e)[:120]})")
    try:
        rows = cwm.load(DATA / "data_rock_ccr.pkl.gz")["X"]
        # xr = np.concatenate([np.broadcast_to(rows[member, :1, :-1], (T, rows.shape[-1] - 1)), tt[:, None]], -1)
        xr = np.concatenate([np.broadcast_to(rows[member, :1, :-1], (T, rows.shape[-1] - 1)), tt[:, None]], -1)
        xr[:ntr] = rows[member]  # the trained rows exactly as saved (their time column is 0.1 .. 1.0)
    except Exception as e:
        say(f"  rock CCR rows not available: {e}")
        return out
    for folder, experts, tag in (("ML_MACHINE_rock_xgb", 3, "XGBoost-XGBoost"), ("ML_MACHINE_rock_gp", 4, "XGBoost-sparse GP")):
        fold = (SUR / folder).resolve()
        if not (fold / "clustersizescost.mat").exists():
            continue
        from utils.ccr_utils import PREDICTION_CCR__MACHINE
        cl = sio.loadmat(fold / "clustersizescost.mat")["cluster"].reshape(-1, 1, order="F")
        for mode in ("hard", "soft"):
            try:
                cols = [PREDICTION_CCR__MACHINE(ib, int(cl[ib, 0]), xr, xr.shape[1], str(fold), str(SRC), mode, 3,
                                                experts, dev) for ib in range(3 * n_pr)]
                out[f"rock CCR {tag} {mode} | rock"] = np.clip(
                    np.hstack([np.asarray(c).reshape(-1, 1) for c in cols]) * max_out, 0, None)
            except Exception as e:
                say(f"  rock CCR {tag} {mode}: not run ({str(e)[:120]})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--end-day", type=float, default=float(os.environ.get("OOT_END_DAY", 3650)))
    ap.add_argument("--dt", type=float, default=float(os.environ.get("OOT_DT", 30)))
    ap.add_argument("--member", type=int, default=int(os.environ.get("OOT_MEMBER", 105)))
    ap.add_argument("--gpu", default=os.environ.get("GPU", "1"))
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    # out = SUR / "RESULTS" / "OOT" / f"oot_d{int(a.end_day)}_m{a.member}"
    # OOT_TAG (2026-12-15): a side run in its own folder, e.g. oot_d3650_m105_oil_derived (not pooled)
    out = SUR / "RESULTS" / "OOT" / (f"oot_d{int(a.end_day)}_m{a.member}" + (f"_{os.environ['OOT_TAG']}" if os.environ.get("OOT_TAG") else ""))
    say(LINE + f"\n  Out-of-time inference to day {a.end_day:g}, member {a.member}, report steps every {a.dt:g} days"
        f"   ({time.strftime('%c')})\n" + LINE)
    last = float(report_days(SUR / "simulator_data" / "FULLNORNE.DATA")[-1])
    if not a.score_only:
        deck, last, full = make_deck(a.end_day, a.dt)
        n_hist = int((full <= last + 1e-6).sum())
        steps10 = plot_steps(n_hist, len(full))
        say(f"  maps at report steps {steps10} (past the trained range from step {n_hist + 1})")
        if out.exists():
            shutil.move(str(out), str(out.parent / f"{out.name}_before_{time.strftime('%Y%m%d_%H%M%S')}"))
        out.mkdir(parents=True)
        run(deck, len(full), a.member, out / "states.npz", steps10, a.gpu)
        cmp = SUR / "RESULTS" / "FORWARD_RESULTS" / "RESULTS" / "COMPARE_RESULTS" / "PINO"
        src = sorted(cmp.glob(f"ALL_STEPS_{len(full)}"), key=lambda p: p.stat().st_mtime)
        if not src:
            raise SystemExit(f"no ALL_STEPS_{len(full)} result after the run")
        shutil.move(str(src[-1]), str(out / "allsteps"))  # off the all-steps page: it is this test's run
        (out / "settings.json").write_text(json.dumps({"end_day": a.end_day, "dt": a.dt, "member": a.member,
                                                       "last_trained_day": last, "n_steps": len(full),
                                                       "n_trained_range": n_hist, "map_steps": steps10}, indent=1))
    cfg = json.loads((out / "settings.json").read_text())
    preds, Y, wells, days, A, st, act = score_models(out, a.member, last)  # act: Norne's ACTNUM (nx, ny, nz)
    n = len(wells)
    dA, YA = days[A], Y[A]
    inn, oot = dA <= last + 1e-6, dA > last + 1e-6

    # ── scores ────────────────────────────────────────────────────────────────────────────────────────
    res = {}
    for name, P in preds.items():
        r = {}
        for q, qn in enumerate(QN):
            sl = slice(q * n, (q + 1) * n)
            for tag, m in (("in", inn), ("oot", oot)):
                r[f"{qn}_R2_{tag}"] = r2(YA[m][:, sl], P[m][:, sl])
                r[f"{qn}_err_{tag}"] = rel(YA[m][:, sl], P[m][:, sl])
        r["score_oot"] = float(np.nanmean([r[f"{q}_R2_oot"] for q in QN]))
        r["score_in"] = float(np.nanmean([r[f"{q}_R2_in"] for q in QN]))
        res[name] = r
    rank = sorted(res, key=lambda k: -np.nan_to_num(res[k]["score_oot"], nan=-1e9))
    # fr = {lab: {"days": days.tolist(), "R2": [r2(st["true"][k][i][act[i]], st["pred"][k][i][act[i]]) ...
    # (NVRS-CUDA's pressure > 0 as the mask took 3471 cells outside ACTNUM, where the surrogate is 0: R2 -2000 %)
    fr = {lab: {"days": dA.tolist(), "R2": [r2(st["true"][k][i][act], st["pred"][k][i][act]) for i in range(len(dA))]}
          for k, lab in FIELDS}  # the states at the anchor steps (where the surrogate's state networks run)
    for lab in fr:
        v = np.asarray(fr[lab]["R2"])
        fr[lab]["mean_in"], fr[lab]["mean_oot"] = float(np.nanmean(v[inn])), float(np.nanmean(v[oot]))

    say(LINE + "\n  Well models ranked on R2 past the trained time range (%), against NVRS-CUDA\n" + LINE)
    say(f"  {'#':>2s} {'Model':44s} {'oil in':>7s} {'out':>6s} {'water in':>9s} {'out':>6s} {'gas in':>7s} {'out':>6s} {'score':>6s}")
    say("  " + "-" * 2 + " " + "-" * 44 + " " + " ".join("-" * w for w in (7, 6, 9, 6, 7, 6, 6)))
    for i, k in enumerate(rank, 1):
        r = res[k]
        say(f"  {i:2d} {k:44s} {100 * r['WOPR_R2_in']:7.1f} {100 * r['WOPR_R2_oot']:6.1f} {100 * r['WWPR_R2_in']:9.1f}"
            f" {100 * r['WWPR_R2_oot']:6.1f} {100 * r['WGPR_R2_in']:7.1f} {100 * r['WGPR_R2_oot']:6.1f} {100 * r['score_oot']:6.1f}")
    say(LINE + "\n  Surrogate states, R2 over the active cells (%)\n" + LINE)
    say(f"  {'Field':20s} {'inside':>8s} {'past':>8s}")
    for lab, v in fr.items():
        say(f"  {lab:20s} {100 * v['mean_in']:8.1f} {100 * v['mean_oot']:8.1f}")
    say(LINE)
    np.savez_compressed(out / "well_preds.npz", days=days, Y=Y, wells=np.array(wells), anchors=A,
                        **{f"m{i}": preds[k] for i, k in enumerate(rank)}, names=np.array(rank))
    (out / "oot.json").write_text(json.dumps({**cfg, "member": a.member, "wells": wells, "ranking": rank,
                                              "anchor_steps": [int(i) + 1 for i in A],
                                              "scores": res, "fields": fr, "n_models": len(preds)}, indent=1, default=float))
    plots(out, cfg, res, rank, preds, Y, wells, days, last, fr, A)
    try:
        wellcell_plot(out, wells, last)
    except Exception as e:
        say(f"  field vs producer-cell R2 plot not drawn: {e}")
    say(f"  wrote {out}")


HYB_ALL = {}


def wellcell_plot(out, wells, last):
    """Why good field R2 and poor well rates go together: R2 of each surrogate state at every report step over the
    whole field (Norne ACTNUM, as the Compare tab) and over the producer completion cells only (the cells the well
    models read).  Dashed black line: end of the trained range.  Writes fields_vs_wellcells.png and a json."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from utils.well_analytic import AnalyticWells
    z = np.load(out / "states.npz")
    nx, ny, nz = int(z["nx"]), int(z["ny"]), int(z["nz"])
    days = np.asarray(z["days"], float)
    raw = all(f"{k}_pred_raw" in z.files for k in ("pressure", "water", "oil", "gas"))
    f = lambda k, w: _xyz(z[f"{k}_{w}_raw" if (w == "pred" and raw) else f"{k}_{w}"], nx, ny, nz)  # noqa: E731
    T = {k: f(k, "true") for k in ("pressure", "water", "gas")}
    act = T["pressure"] > 0
    T["oil"] = np.clip(act * (1 - T["water"] - T["gas"]), 0, 1)
    Pp = {k: f(k, "pred") * act for k in ("pressure", "water", "oil", "gas")}  # on NVRS-CUDA's active cells
    an = SUR / "simulator_data" / "actnum.out"
    actnum = np.reshape(np.genfromtxt(an, dtype=float), (nx, ny, nz), "F") > 0
    aw = AnalyticWells(list(wells), torch.device("cuda"))
    I, J, K = (np.asarray(v.cpu() if hasattr(v, "cpu") else v, int) for v in (aw.I, aw.J, aw.K))
    r2 = lambda y, p: float(1 - ((y - p) ** 2).sum() / (((y - y.mean()) ** 2).sum() + 1e-12))  # noqa: E731
    res = {"days": days.tolist(), "n_cells_field": int(actnum.sum()), "n_cells_wells": int(len(I))}
    fig, axs = plt.subplots(1, 4, figsize=(20, 4.8), constrained_layout=True)
    for ax, (k, lab, clr) in zip(axs, (("pressure", "Pressure", "#C0392B"), ("water", "Water saturation", "#2471A3"),
                                        ("oil", "Oil saturation", "#1E8449"), ("gas", "Gas saturation", "#D68910"))):
        rf = [r2(T[k][i][actnum], Pp[k][i][actnum]) for i in range(len(days))]
        rw = [r2(T[k][i][I, J, K], Pp[k][i][I, J, K]) for i in range(len(days))]
        res[k] = {"field": rf, "wells": rw}
        ax.plot(days, rf, "-", color=clr, lw=2.2, label=f"whole field ({int(actnum.sum())} cells)")
        ax.plot(days, rw, "-o", color="0.2", lw=1.0, ms=2.5, label=f"producer cells ({len(I)})")
        ax.axvline(last, color="black", ls="--", lw=1.6)
        ax.set_title(lab, fontsize=13, fontweight="bold")
        ax.set_xlabel("Time (days)", fontsize=11, fontweight="bold")
        # ax.set_ylim(max(-1.0, min(min(rw), min(rf)) - 0.05), 1.02)   # clipped the worst steps (user, 2026-12-15)
        ax.set_ylim(min(min(rw), min(rf)) - 0.05, 1.02)
        _im = int(np.argmin(rw))
        _e = np.abs(T[k][_im][I, J, K] - Pp[k][_im][I, J, K])
        ax.annotate(f"min {rw[_im]:.2f} at day {days[_im]:.0f}\nmean |error| {_e.mean():.3g}, true spread {T[k][_im][I, J, K].std():.3g}",
                    xy=(days[_im], rw[_im]), xytext=(0.35, 0.08), textcoords="axes fraction", fontsize=9,
                    arrowprops=dict(arrowstyle="->", lw=0.8))
        ax.grid(True, ls="--", lw=0.6, alpha=0.45)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("R\u00b2", fontsize=12, fontweight="bold")
    # axs[0].legend(loc="lower left", fontsize=10)
    axs[1].legend(loc="lower left", fontsize=10)   # empty corner; the pressure panel carries its minimum label
    fig.suptitle(f"R\u00b2 of the surrogate states: whole field against the producer completion cells "
                 f"(dashed: day {last:g}, inside | extrapolation)", fontsize=14, fontweight="bold", color="#1A5276")
    fig.savefig(out / "fields_vs_wellcells.png", dpi=110)
    plt.close(fig)
    (out / "fields_vs_wellcells.json").write_text(json.dumps(res))
    inn = days <= last + 1e-6
    for k in ("pressure", "water", "oil", "gas"):
        rf, rw = np.asarray(res[k]["field"]), np.asarray(res[k]["wells"])
        say(f"  {k:9s} R2 whole field inside {100 * rf[inn].mean():6.1f} past {100 * rf[~inn].mean():6.1f} | "
            f"producer cells inside {100 * rw[inn].mean():6.1f} past {100 * rw[~inn].mean():6.1f}")


def plots(out, cfg, res, rank, preds, Y, wells, days, last, fr, A):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(wells)
    qc = {"WOPR": "#2ca02c", "WWPR": "#1f77b4", "WGPR": "#d62728"}
    # 1. ranking: R2 past the trained range per rate (bars), inside it (black ticks)
    fig, ax = plt.subplots(figsize=(13, 0.62 * len(rank) + 2.2))
    yy = np.arange(len(rank))[::-1]
    for q, qn in enumerate(QN):
        v = np.array([res[k][f"{qn}_R2_oot"] for k in rank]) * 100
        vi = np.array([res[k][f"{qn}_R2_in"] for k in rank]) * 100
        y = yy + (q - 1) * 0.27
        ax.barh(y, np.clip(v, -100, 100), height=0.25, color=qc[qn], label=f"{QL[qn]}, past the trained range")
        ax.plot(np.clip(vi, -100, 100), y, "|", color="k", ms=11, mew=2, label="inside the trained range" if q == 0 else None)
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{i + 1}. {k}   ({100 * res[k]['score_oot']:.0f} %)" for i, k in enumerate(rank)], fontsize=11)
    ax.axvline(0, color="0.4", lw=0.8)
    ax.set_xlim(-100, 100)
    ax.set_xlabel("R$^2$ against NVRS-CUDA (%), clipped to ±100", fontsize=12)
    ax.set_title(f"Extrapolation in time: well models ranked on R$^2$ past day {last:g} (to day {days[-1]:g}), "
                 f"member {cfg['member']}", fontsize=14)
    ax.legend(loc="lower left", fontsize=11, frameon=True)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "ranking.png", dpi=110)
    plt.close(fig)
    # 2. field R2 against time
    fig, ax = plt.subplots(figsize=(12, 4.6))
    for (lab, v), c in zip(fr.items(), ("#000000", "#1f77b4", "#2ca02c", "#d62728")):
        ax.plot(v["days"], np.asarray(v["R2"]) * 100, "-o", color=c, lw=2, ms=4, label=lab)
    ax.axvspan(last, days[-1], color="0.9", zorder=0)
    ax.axvline(last, color="k", ls="--", lw=1.2)
    ax.text(last, ax.get_ylim()[0], "  past the trained range", fontsize=11, va="bottom")
    ax.set_xlabel("Time (days)", fontsize=12)
    ax.set_ylabel("R$^2$ over active cells (%)", fontsize=12)
    ax.set_title("Surrogate states against NVRS-CUDA at the anchor steps", fontsize=14)
    ax.legend(fontsize=11, ncol=4, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fields_r2.png", dpi=110)
    plt.close(fig)
    # # 3. production: NVRS-CUDA dots at every report step, the deployed hybrid and the best extrapolator as lines
    # best = next((k for k in rank if k != "Hybrid (as deployed)"), None)
    # for q, qn in enumerate(QN):
    #     cols = 4
    #     rows = int(math.ceil(n / cols))
    #     fig, axs = plt.subplots(rows, cols, figsize=(4.8 * cols, 3.3 * rows + 1.0), squeeze=False)
    #     for j, w in enumerate(wells):
    #         ax = axs[j // cols][j % cols]
    #         c = q * n + j
    #         ax.plot(days, Y[:, c], "o", color="#d62728", ms=3.2, label="NVRS-CUDA")
    #         ax.plot(days[A], preds["Hybrid (as deployed)"][:, c], "-s", color="#000000", lw=1.8, ms=4,
    #                 label="Hybrid (as deployed), anchor steps")
    #         if best:
    #             ax.plot(days[A], preds[best][:, c], "--^", color="#1f77b4", lw=1.8, ms=4,
    #                     label=f"Best extrapolator: {best}")
    #         ax.axvline(last, color="0.3", ls="--", lw=1)
    #         ax.set_title(w, fontsize=13, fontweight="bold")
    #         ax.tick_params(labelsize=10)
    #         if j % cols == 0:
    #             ax.set_ylabel(f"{qn} (sm$^3$/day)", fontsize=11)
    #         if j // cols == rows - 1 or j + cols >= n:
    #             ax.set_xlabel("Time (days)", fontsize=11)
    #     for j in range(n, rows * cols):
    #         axs[j // cols][j % cols].axis("off")
    #     h, l = axs[0][0].get_legend_handles_labels()
    #     fig.legend(h, l, loc="lower center", ncol=3, fontsize=13, markerscale=2)
    #     fig.suptitle(f"{qn}: every report step to day {days[-1]:g}; dashed line: end of the trained range (day {last:g})",
    #                  fontsize=17)
    #     fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    #     fig.savefig(out / f"production_{qn}.png", dpi=90)
    #     plt.close(fig)
    # 3. production, the layout of the all-steps stress test (compare/sequential/misc_operations.py
    #    plot_rsm_percentile): NVRS-CUDA red dots joined by a thin red line, the deployed hybrid at every report
    #    step (blue dashed), R2 per well, dashed line at the end of the trained range (user, 2026-12-15)
    from matplotlib import gridspec
    from matplotlib.ticker import MaxNLocator
    sys.path.insert(0, str(SRC))
    from compare.sequential.misc_operations import _well_label
    CLR_TRUE, CLR_PRED, CLR_FILL = "#C0392B", "#2471A3", "#AED6F1"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.weight": "bold", "axes.labelweight": "bold",
                         "axes.titleweight": "bold", "axes.linewidth": 1.4, "xtick.major.width": 1.2,
                         "ytick.major.width": 1.2, "xtick.direction": "in", "ytick.direction": "in",
                         "legend.framealpha": 0.85, "legend.edgecolor": "#CCCCCC"})
    VC = {"WOPR": (r"$Q_{oil}\ (sm^3/day)$", r"Oil Production Rate: $Q_{oil}$"),
          "WWPR": (r"$Q_{water}\ (sm^3/day)$", r"Water Production Rate: $Q_{water}$"),
          "WGPR": (r"$Q_{gas}\ (sm^3/day)$", r"Gas Production Rate: $Q_{gas}$")}
    Yh = HYB_ALL.get("Y")
    if Yh is None or len(Yh) != len(days):
        Yh = np.stack([np.interp(days, days[A], preds["Hybrid (as deployed)"][:, c]) for c in range(Y.shape[1])], 1)
    r2 = lambda y, p: float(1 - ((y - p) ** 2).sum() / (((y - y.mean()) ** 2).sum() + 1e-12))  # noqa: E731
    inn = days <= last + 1e-6
    for q, qn in enumerate(QN):
        sl = slice(q * n, (q + 1) * n)
        # the stress test's look in the compact 4-column layout of the earlier page (user, 2026-12-15)
        ncols = min(n, 4)
        nrows = int(math.ceil(n / ncols))
        fig = plt.figure(figsize=(4.8 * ncols, 3.4 * nrows + 1.2), constrained_layout=True)
        gs = gridspec.GridSpec(nrows, ncols, figure=fig)
        for k, w in enumerate(wells):
            row, col = divmod(k, ncols)
            ax = fig.add_subplot(gs[row, col])
            yt, yp = Y[:, q * n + k], Yh[:, q * n + k]
            ax.fill_between(days, yt, yp, alpha=0.18, color=CLR_FILL, label="_nolegend_")
            ax.plot(days, yt, "-o", color=CLR_TRUE, lw=0.7, ms=2.4, label="NVRS-CUDA (truth)", zorder=4)
            ax.plot(days, yp, color=CLR_PRED, lw=1.6, ls="--", label="PhysicsNeMo (surrogate)", zorder=5)
            ax.axvline(last, color="0.25", ls="--", lw=1.0, zorder=3)
            # ax.annotate(_well_label(yt, yp, 100 * r2(yt, yp), float(np.nanmax(np.abs(Y[:, sl])))),
            ax.annotate(_well_label(yt, yp, 100 * r2(yt, yp), float(np.nanmax(np.abs(Y[:, sl]))),
                                    frac=float(os.environ.get("OOT_NEAR_SHUT_FRAC", 0.15))),
                        xy=(0.97, 0.05), xycoords="axes fraction", ha="right", va="bottom", fontsize=9,
                        fontweight="heavy", color="#0B2E4F", zorder=10,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#1A5276", linewidth=1.2,
                                  alpha=0.95))
            if row == nrows - 1 or k + ncols >= n:
                ax.set_xlabel("Time (days)", fontsize=10, fontweight="bold")
            if col == 0:
                ax.set_ylabel(VC[qn][0], fontsize=10, fontweight="bold")
            ax.set_title(w, fontsize=13, fontweight="heavy", pad=4, color="#0B2E4F")
            ax.set_xlim(left=0)
            ax.set_ylim(bottom=0)
            ax.xaxis.set_major_locator(MaxNLocator(6))
            ax.yaxis.set_major_locator(MaxNLocator(6))
            ax.tick_params(which="both", length=3, labelsize=9)
            ax.grid(True, linestyle="--", linewidth=0.55, alpha=0.45, color="#AAAAAA")
            ax.spines[["top", "right"]].set_visible(False)
            if k == 0:
                leg = ax.legend(loc="upper left", frameon=True, fontsize=9, handlelength=2.0, borderpad=0.4)
                for t in leg.get_texts():
                    t.set_fontweight("bold")
        fig.suptitle(f"{VC[qn][1]}\nOverall R\u00b2 inside {100 * r2(Y[inn][:, sl], Yh[inn][:, sl]):.1f} %, "
                     f"past day {last:g} {100 * r2(Y[~inn][:, sl], Yh[~inn][:, sl]):.1f} %  (dashed line: day {last:g})",
                     fontsize=15, fontweight="heavy", color="#0B2E4F")
        fig.savefig(out / f"production_{qn}.png", dpi=90)
        plt.close(fig)


if __name__ == "__main__":
    main()
