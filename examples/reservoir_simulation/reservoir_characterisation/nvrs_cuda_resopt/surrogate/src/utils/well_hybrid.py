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

"""The per-quantity hybrid well model of Norne (Train_Moe = "HYBRID").

runs/norne_wf/hybrid_well_select.py picks, from the 11 candidate well models scored on the held-out
members against NVRS-CUDA, the best one for each quantity (WOPR, WWPR, WGPR) and writes the choice
to runs/norne_wf/well_models_110/well_model_choice.json ("per_quantity").  This module predicts
with exactly those models and puts each quantity's block together:

  states models  read the well inputs Forward_model_ensemble builds from the surrogate's states
                 (N, T, 4 N_pr + 2), each column divided by max_inn_fcn, as in training:
                 FNO-1D FNO, FNO-LSTM, FNO-CCR XGB-XGB / XGB-sGP hard / soft
  rock models    read the rock only (permeability in mD, porosity, the 53 fault multipliers), with
                 the features of train_rate_proxy.py: FNO-LSTM (rock),
                 FNO-CCR rock XGB-XGB / XGB-sGP hard / soft

The rates come out in sm3/day, (N, T, 3 N_pr), oil | water | gas blocks, clipped at zero, as
compare_well_models.py scores them.  NORNE_WELL_CHOICE points at another choice file.
"""

from __future__ import annotations

import gzip
import json
import os
import pickle
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch

SRC = Path(__file__).resolve().parents[1]
SUR = SRC.parent
DATA = SUR / "data"
CHOICE = SUR.parent / "runs" / "norne_wf" / "well_models_110" / "well_model_choice.json"
QUANT = ("WOPR", "WWPR", "WGPR")

# candidate -> (kind, detail)
SPEC = {
    "FNO-1D FNO": ("fno", None),
    "FNO-LSTM": ("lstm", None),
    "FNO-LSTM (rock)": ("rock_lstm", None),
    "FNO-CCR XGB-XGB (hard)": ("ccr", ("ML_MACHINE", 3, "hard")),
    "FNO-CCR XGB-XGB (soft)": ("ccr", ("ML_MACHINE", 3, "soft")),
    "FNO-CCR XGB-sGP (hard)": ("ccr", ("ML_MACHINE_gp", 4, "hard")),
    "FNO-CCR XGB-sGP (soft)": ("ccr", ("ML_MACHINE_gp", 4, "soft")),
    "FNO-CCR rock XGB-XGB (hard)": ("rock_ccr", ("ML_MACHINE_rock_xgb", 3, "hard")),
    "FNO-CCR rock XGB-XGB (soft)": ("rock_ccr", ("ML_MACHINE_rock_xgb", 3, "soft")),
    "FNO-CCR rock XGB-sGP (hard)": ("rock_ccr", ("ML_MACHINE_rock_gp", 4, "hard")),
    "FNO-CCR rock XGB-sGP (soft)": ("rock_ccr", ("ML_MACHINE_rock_gp", 4, "soft")),
    # 2026-12-13: NVRS-CUDA's producer equations on the surrogate's fields (utils/well_analytic.py)
    "FNO-Analytic Peaceman": ("analytic", None),
    "FNO-Analytic + correction": ("analytic", "corrected"),
}


def _load(p):
    with gzip.open(p, "rb") as f:
        return pickle.load(f)


class WellHybrid:
    """One per process (get_hybrid); models and rock statistics load once."""

    def __init__(self, device, choice_path=None):
        path = Path(choice_path or os.environ.get("NORNE_WELL_CHOICE", CHOICE))
        self.choice = json.loads(path.read_text())["per_quantity"]
        unknown = [m for m in self.choice.values() if m not in SPEC]
        if unknown:
            raise ValueError(f"well_model_choice.json names unknown models {unknown}")
        self.device = torch.device(device)
        conv = sio.loadmat(DATA / "conversions.mat")
        self.max_out = np.asarray(conv["max_out_fcn"], np.float64)
        self._lstm = self._rock = self._rock_lstm = None

    def describe(self):
        return ", ".join(f"{q}: {m}" for q, m in self.choice.items())

    # ── rock features (train_rate_proxy.py), statistics from its training members ──────────
    def _rock_setup(self):
        if self._rock is not None:
            return self._rock
        import sys
        sys.path.insert(0, str(SRC))
        import train_rate_proxy as trp
        from compare.sequential.misc_plotting_utils import read_compdats2
        Y = np.asarray(_load(DATA / "data_train_peaceman.pkl.gz")["Y"], np.float32)
        N = Y.shape[0]
        st = _load(DATA / "static.pkl.gz")
        _, producers, _ = read_compdats2(os.path.join(trp.SIM, "NORPT_NOKH.SCH"), os.path.join(trp.SIM, "summaryShort.inc"))
        wells = [e[-1] for e in producers]
        comp = trp.completions(os.path.join(trp.SIM, "NORPT_NOKH.SCH"), wells)
        S, flog = self._raw_features(trp, comp, wells, np.asarray(st["ensemble"], np.float32)[:, :N],
                                     np.asarray(st["ensemblep"], np.float32)[:, :N],
                                     np.asarray(st["ensemblefault"], np.float32)[:, :N])
        mu, sd = S.reshape(-1, S.shape[-1]).mean(0), S.reshape(-1, S.shape[-1]).std(0) + 1e-6
        Sn = (S - mu) / sd
        R = np.concatenate([Sn[:, :, :-flog.shape[1]].reshape(N, -1), flog], 1)
        rows = _load(DATA / "data_rock_ccr.pkl.gz")
        self._rock = dict(trp=trp, comp=comp, wells=wells, mu=mu, sd=sd, R_mu=R.mean(0), R_sd=R.std(0) + 1e-6,
                          V=np.asarray(rows["pca"], np.float64), X_train=np.asarray(rows["X"]))
        return self._rock

    @staticmethod
    def _raw_features(trp, comp, wells, k, p, f):
        """k, p (cells, n) in mD and fraction; f (53, n).  Features (n, N_pr, F), log fault mults (n, 53)."""
        n = k.shape[1]
        logk = np.log10(np.maximum(k, 1e-3)).T.reshape(n, trp.NX, trp.NY, trp.NZ, order="F")
        poro = p.T.reshape(n, trp.NX, trp.NY, trp.NZ, order="F")
        flog = np.log10(np.maximum(f, 1e-6)).T
        return trp.well_features(logk, poro, comp, flog, wells), flog

    def rock_rows(self, k, p, f, T):
        """CCR rock rows (n, T, n_pca + 1), as train_rate_proxy.py --dump-ccr wrote them."""
        r = self._rock_setup()
        S, flog = self._raw_features(r["trp"], r["comp"], r["wells"], k, p, f)
        Sn = (S - r["mu"]) / r["sd"]
        R = np.concatenate([Sn[:, :, :-flog.shape[1]].reshape(S.shape[0], -1), flog], 1)
        Z = ((R - r["R_mu"]) / r["R_sd"]) @ r["V"].T
        tt = np.broadcast_to((np.arange(1, T + 1, dtype=np.float32) / T)[None, :, None], (S.shape[0], T, 1))
        return np.concatenate([np.broadcast_to(Z[:, None, :], (S.shape[0], T, Z.shape[1])), tt], -1).astype(np.float32)

    # ── the candidates ──────────────────────────────────────────────────────────────────
    def _ccr(self, X, folder, experts, mode):
        from concurrent.futures import ThreadPoolExecutor
        from utils.ccr_utils import PREDICTION_CCR__MACHINE
        fold = (SUR / folder).resolve()
        cl = sio.loadmat(fold / "clustersizescost.mat")["cluster"].reshape(-1, 1, order="F")
        flat = np.ascontiguousarray(np.vstack(X), dtype=np.float32)
        n_out = self.max_out.size
        one = lambda ib: np.asarray(PREDICTION_CCR__MACHINE(ib, int(cl[ib, 0]), flat, flat.shape[1], str(fold),
                                                            str(SRC), mode, 3, experts, self.device)).reshape(-1, 1)
        from utils.ccr_utils import _warm_linalg
        _warm_linalg(self.device)
        with ThreadPoolExecutor(8) as pool:
            cols = list(pool.map(one, range(n_out)))
        return np.hstack(cols).reshape(X.shape[0], X.shape[1], -1)

    def _lstm_pred(self, X):
        if self._lstm is None:
            from utils.model_utils import load_lstm_well_model
            self._lstm = load_lstm_well_model(str(SUR / "MODELS" / "LSTM" / "checkpoints_peacemann_lstm" / "lstm_peacemann.pt"),
                                              self.device)
        with torch.no_grad():
            return self._lstm(torch.tensor(X, dtype=torch.float32, device=self.device)).cpu().numpy()

    def _rock_lstm_pred(self, k, p, f, T):
        r = self._rock_setup()
        trp = r["trp"]
        if self._rock_lstm is None:
            ck = torch.load(SUR / "MODELS" / "RATE_PROXY" / "rate_proxy_lstm.pt", map_location=self.device, weights_only=False)
            net = trp.RateProxyLSTM(ck["arch"]["n_in"], 3, ck["arch"]["hidden"], ck["arch"]["layers"]).to(self.device)
            net.load_state_dict(ck["state_dict"]); net.eval()
            gps = None
            if ck.get("gp") is not None:
                import sys
                sys.path.insert(0, str(SUR.parent))
                from resopt.generic_ar.gp_heads import ExactGP
                gps = [ExactGP.from_state(s, self.device) for s in ck["gp"]["gps"]]
            self._rock_lstm = (ck, net, gps)
        ck, net, gps = self._rock_lstm
        S, _ = self._raw_features(trp, r["comp"], r["wells"], k, p, f)
        n, n_pr = S.shape[0], S.shape[1]
        Sn = (S - ck["feat_mu"]) / ck["feat_sd"]
        eye = np.broadcast_to(np.eye(n_pr, dtype=np.float32), (n, n_pr, n_pr))
        tt = np.broadcast_to((np.arange(1, T + 1, dtype=np.float32) / T)[None, None, :, None], (n, n_pr, T, 1))
        Xw = np.concatenate([np.broadcast_to(np.concatenate([Sn, eye], -1)[:, :, None, :], (n, n_pr, T, Sn.shape[-1] + n_pr)),
                             tt], -1).astype(np.float32)
        x = torch.tensor(Xw, device=self.device).reshape(-1, T, Xw.shape[-1])
        box = {}
        hk = net.head[-1].register_forward_hook(lambda m, i, o: box.__setitem__("h", i[0])) if gps else None
        with torch.no_grad():
            o = net(x)
            if gps:
                hk.remove()
                gp = ck["gp"]
                H = box["h"].reshape(-1, box["h"].shape[-1]).double()
                zz = ((H - gp["h_mu"].to(self.device).double()) / gp["h_sd"].to(self.device).double()) @ gp["pca"].to(self.device).double()
                o = o + torch.stack([g.predict(zz)[0] for g in gps], -1).reshape(o.shape).float()
        o = o.reshape(n, n_pr, T, 3).cpu().numpy()
        return np.concatenate([o[..., q].transpose(0, 2, 1) for q in range(3)], -1)

    def needs_fields(self):
        return any(SPEC[m][0] == "analytic" for m in self.choice.values())

    def _analytic(self, det, fields):
        """fields: dict perm (N, nx, ny, nz) mD, P bar / SW / SG (N, A, nx, ny, nz), days (A,) and
        days_out (all report times) or None.  Scaled like the other candidates."""
        from utils.well_analytic import AnalyticWells, load_corrector
        if fields is None:
            raise ValueError("the analytical well model reads the fields: the forward passes them (ccr_utils)")
        # the run's deck folder: simulator_data (history) or simulator_data_oot (forecast past the history)
        sim = str(fields.get("sim_dir") or (SUR / "simulator_data"))
        if getattr(self, "_aw", None) is None or getattr(self, "_aw_sim", None) != sim:
            from compare.sequential.misc_plotting_utils import read_compdats2
            _, producers, _ = read_compdats2(str(SUR / "simulator_data" / "NORPT_NOKH.SCH"),
                                             str(SUR / "simulator_data" / "summaryShort.inc"))
            self._aw = AnalyticWells([e[-1] for e in producers], self.device, sim=sim)
            self._aw_sim = sim
            self._corr = load_corrector(self.device)
        corr = None
        if det == "corrected":
            if self._corr is None:
                raise ValueError("FNO-Analytic + correction chosen but MODELS/ANALYTIC/analytic_corrector.pt is missing")
            corr = self._corr
        q = self._aw.predict(fields["perm"], fields["P"], fields["SW"], fields["SG"], fields["days"],
                             fields.get("days_out"), corrector=corr)
        mo = self.max_out.reshape(1, 1, -1)
        return np.divide(q, mo, out=np.zeros_like(q), where=mo > 0)

    def predict_model(self, name, X_states, fno_model, rock, fields=None):
        """Scaled prediction (N, T, 66) of one candidate."""
        kind, det = SPEC[name]
        # X_states may carry the per-well head's extra columns (utils/well_extras.py): only the
        # 1-D FNO reads them, every other candidate the 4 n + 2 it was trained on
        if kind != "fno":
            from utils.well_extras import base
            X_states = base(X_states, self.max_out.size // 3)
        if kind == "analytic":
            return self._analytic(det, fields)
        if kind == "fno":
            # with torch.no_grad():
            #     out = fno_model(torch.tensor(X_states.transpose(0, 2, 1), dtype=torch.float32, device=self.device))
            # return out.cpu().numpy().transpose(0, 2, 1)
            return self._fno_seq(X_states, fno_model)
        if kind == "lstm":
            return self._lstm_pred(X_states)
        if kind == "ccr":
            return self._ccr(X_states, *det)
        if rock is None:
            raise ValueError(f"{name} reads the rock: the forward needs _rock_k / _rock_p / _rock_f")
        k, p, f = rock
        T = X_states.shape[1]
        run = (lambda n: self._rock_lstm_pred(k, p, f, n)) if kind == "rock_lstm" else \
              (lambda n: self._ccr(self.rock_rows(k, p, f, n), *det))
        anc = self._anchors(T)
        if not anc:
            return run(T)
        # the time input of the rock models is the place in the trained sequence (1/A, 2/A, ... 1), not the
        # report step: run that sequence, then its rates at the trained steps, linear in between
        # (fill_rates_between_anchors replaces those by the schedule's changes)
        out = np.asarray(run(len(anc)))
        W = np.stack([np.interp(np.arange(T), anc, row) for row in np.eye(len(anc))], 1)
        return np.einsum("ta,nac->ntc", W, out).astype(out.dtype)

    @staticmethod
    def _anchors(T):
        """The trained report steps (0-based) inside a run of T steps; [] when the run is that sequence itself."""
        anc = (os.environ.get("NORNE_WELL_ANCHORS", "") or os.environ.get("NORNE_AR_ANCHORS", "")).strip()
        anc = sorted({int(v) for v in anc.split(",") if v.strip()}) if anc else []
        anc = [a for a in anc if 0 <= a < T]
        return [] if len(anc) >= T else anc

    def _fno_run(self, X, fno_model, chunk=64):
        outs = []
        with torch.no_grad():
            for i in range(0, X.shape[0], chunk):
                xb = torch.tensor(X[i:i + chunk].transpose(0, 2, 1), dtype=torch.float32, device=self.device)
                outs.append(fno_model(xb).cpu().numpy().transpose(0, 2, 1))
        return np.concatenate(outs, 0)

    def _fno_seq(self, X_states, fno_model):
        """The 1-D FNO well head is an operator along the time axis, trained on the sequence of the
        trained report steps.  NORNE_AR_ANCHORS (the all-steps run) names those steps: the head then
        always sees that sequence; a step between two anchors takes the place of the next anchor in it
        (its states, controls and time) and its rates are read at that position."""
        T = X_states.shape[1]
        # anc = os.environ.get("NORNE_AR_ANCHORS", "").strip()
        # NORNE_WELL_ANCHORS: the trained steps only. The out-of-time restart adds state anchors past the
        # last trained step (NORNE_AR_ANCHORS); the head must still see its 10-step trained sequence (a
        # 15-step one wrecked oil and gas over the whole history, 2026-12-13), and a step past the last
        # anchor takes the last anchor's slot like any step between anchors
        anc = self._anchors(T)
        if not anc:
            return self._fno_run(X_states, fno_model)
        N, A = X_states.shape[0], len(anc)
        base = X_states[:, anc]                                     # (N, A, C): the trained sequence
        out_a = self._fno_run(base, fno_model)                      # (N, A, 66)
        rest = [t for t in range(T) if t not in set(anc)]
        pos = [min(int(np.searchsorted(anc, t)), A - 1) for t in rest]  # the anchor slot each step takes
        Xs = np.repeat(base[None], len(rest), 0)                    # (K, N, A, C)
        for i, (t, j) in enumerate(zip(rest, pos)):
            Xs[i, :, j] = X_states[:, t]
        o = self._fno_run(Xs.reshape(len(rest) * N, A, -1), fno_model).reshape(len(rest), N, A, -1)
        out = np.zeros((N, T, out_a.shape[-1]), dtype=out_a.dtype)
        out[:, anc] = out_a
        for i, (t, j) in enumerate(zip(rest, pos)):
            out[:, t] = o[i, :, j]
        return out

    def predict(self, X_states, fno_model, rock=None, fields=None):
        """X_states (N, T, 4 N_pr + 2) scaled well inputs; rock (k, p, f) or None.
        Returns the hybrid rates (N, T, 66) in sm3/day, clipped at zero."""
        n_pr = self.max_out.size // 3
        cache, blocks = {}, []
        for q, name in enumerate(self.choice[k] for k in QUANT):
            if name not in cache:
                cache[name] = self.predict_model(name, X_states, fno_model, rock, fields)
            blocks.append(cache[name][..., q * n_pr:(q + 1) * n_pr])
        out = np.concatenate(blocks, -1) * self.max_out.reshape(1, 1, -1)
        return np.clip(out, 0, None)


_HYBRID = None


def get_hybrid(device):
    global _HYBRID
    if _HYBRID is None:
        _HYBRID = WellHybrid(device)
        # if int(os.environ.get("RANK", "0")) == 0:  # once, not per torchrun rank
        #     print(f"  HYBRID well model per quantity: {_HYBRID.describe()}", flush=True)
        # (now a row of the "Surrogate forward" table, ccr_utils)
    return _HYBRID
