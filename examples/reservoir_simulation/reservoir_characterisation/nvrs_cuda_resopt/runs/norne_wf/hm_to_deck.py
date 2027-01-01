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
"""Write the history-matched Norne model as an NVRS-CUDA deck for resopt's `optimise` stage.

It builds the deck exactly as labelling builds a member (extract_data.py): copy_files of
surrogate/simulator_data, then save_files with the member's PERMX, PORO and the 53 fault
multipliers, then the NVRS wrapper deck from decks/NORNE.DATA with FIELDDECK pointing at it
(as surrogate/scripts/run_nvrs.sh does).  Nothing is simulated here.

    python hm_to_deck.py                       # champion of the HM competition (RESULTS/HM_RESULTS)
    python hm_to_deck.py --which BEST          # best member of the aREKI run
    python hm_to_deck.py --which MEAN          # the ensemble-mean model instead
    python hm_to_deck.py --member 100 --out X  # a labelled member from static.pkl.gz (self-test)

Output (default runs/norne_wf/placement/matched): FULLNORNE.DATA and its includes,
NVRS_FULLNORNE.DATA (pass this as optimisation.base_deck) and matched_perm.npy (nx, ny, nz) mD
for the CRM proxy.
"""
import argparse
import gzip
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

INFO = []  # (label, value) rows of the summary box (2026-12-15)


def _rel(x):
    """a path relative to nvrs_cuda_resopt, for the log"""
    x = str(x).replace("\\", "/")
    k = x.find("nvrs_cuda_resopt/")
    return x[k + len("nvrs_cuda_resopt/"):] if k >= 0 else x

R = Path(__file__).resolve().parents[2]          # nvrs_cuda_resopt
SUR = R / "surrogate"
sys.path.insert(0, str(SUR / "src"))
from compare.sequential.misc_gather_utils import copy_files, save_files  # noqa: E402

NX, NY, NZ = 46, 112, 22
N = NX * NY * NZ


_FOR_PLACEMENT = [False]


def load_model(which, member):
    # (2026-12-16, user) placement on the best of the aREKI and adjoint models: NORNE_PLACE_NPZ names an
    # adjoint_hm_best.npz (full-grid PERM in mD, PORO, FAULT), chosen by select_place_model.py
    # (env does not cross the WSL / PowerShell hops of placement.ps1, so the choice is a file)
    _cf = Path(__file__).resolve().parent / "placement" / "adjoint_model.txt"
    npz = os.environ.get("NORNE_PLACE_NPZ", "") or (_cf.read_text().strip() if _cf.exists() else "")
    if npz.startswith("G:"):
        npz = "/mnt/g" + npz[2:].replace("\\", "/") if os.name != "nt" else npz
    if npz and member is None and _FOR_PLACEMENT[0]:  # only the deck writer below, never other callers
        b = np.load(npz)
        INFO.append(("matched model", f"adjoint ({npz})"))
        return b["PERM"], b["PORO"], b["FAULT"], npz
    if member is not None:  # a labelled member, in the units labelling wrote (mD)
        d = pickle.load(gzip.open(SUR / "data" / "static.pkl.gz"))
        return d["ensemble"][:, member], d["ensemblep"][:, member], d["ensemblefault"][:, member], f"member {member}"
    hmj = SUR / "RESULTS" / "HM_RESULTS" / "HM_MODELS.joblib"
    if which in ("AUTO", "P10", "P50", "P90") or (which != "CHAMPION" and not (
            SUR / "RESULTS" / "HM_RESULTS" / f"{which}_RESERVOIR_MODEL").exists()):
        # every matched model in one file (inverse/utils/hm_models_joblib.py); AUTO = best R2 to the true data
        import joblib
        J = joblib.load(hmj)
        name = J["meta"].get("best_by_r2", "BEST") if which == "AUTO" else which
        # print(f"matched model: {name} from {hmj}" + (" (best R2 against the true data)" if which == "AUTO" else ""))
        INFO.append(("matched model", f"{name}" + (" (best R2 against the true data)" if which == "AUTO" else "")))
        INFO.append(("from", _rel(hmj)))
        d = J[name]
        return d["PERM"], d["PORO"], d["FAULT"], f"{hmj}:{name}"
    f = SUR / "RESULTS" / "HM_RESULTS" / f"{which}_RESERVOIR_MODEL" / f"{which}_RESERVOIR_MODEL.pkl.gz"
    d = pickle.load(gzip.open(f))
    return d["PERM"], d["PORO"], d["FAULT"], str(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="CHAMPION", choices=["AUTO", "CHAMPION", "BEST", "MEAN", "P10", "P50", "P90"])
    ap.add_argument("--member", type=int, default=None)
    ap.add_argument("--out", default=str(R / "runs" / "norne_wf" / "placement" / "matched"))
    a = ap.parse_args()
    _FOR_PLACEMENT[0] = True
    k, p, f, src = load_model(a.which, a.member)
    member = a.member
    k, p, f = (np.asarray(x, float).reshape(-1, order="F") for x in (k, p, f))
    assert k.size == N and p.size == N, (k.size, p.size)
    if k.max() <= 1.0 + 1e-6:  # the HM works on k / maxK (as the surrogate's input): back to mD
        maxK = float(np.ravel(sio.loadmat(SUR / "data" / "conversions.mat")["maxK"])[0])
        # print(f"perm given as k/maxK: x maxK = {maxK:g} mD")
        INFO.append(("permeability scale", f"k/maxK, times maxK = {maxK:g} mD"))
        k = k * maxK
    # a fault multiplier outside the range of the starting rocks (a negative one above all) never reaches the simulator
    st = SUR / "data" / "static.pkl.gz"
    lo, hi = 0.0, np.inf
    if st.exists():
        with gzip.open(st) as fh:
            e = np.asarray(pickle.load(fh)["ensemblefault"], float)
        lo, hi = max(0.0, float(e.min())), float(e.max())
    bad = np.where((f < lo * (1 - 1e-4)) | (f > hi * (1 + 1e-4)))[0]
    if bad.size:
        INFO.append(("WARNING", f"{bad.size} fault multipliers outside {lo:.3g} to {hi:.3g} (lowest {f.min():.3g}, highest {f.max():.3g}): set to the limit"))
    f = np.clip(f, lo, hi)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    copy_files(str(SUR / "simulator_data"), str(out))
    here = os.getcwd()
    # float32, as labelling writes them (clip_and_convert_to_float32)
    save_files(k.astype(np.float32), p.astype(np.float32), f.astype(np.float32), str(out), here,
               "multflt.dat", "permx.dat", "porosity.dat")
    os.chdir(here)
    wsl = lambda q: "/mnt/" + str(q)[0].lower() + str(q)[2:].replace("\\", "/") if os.name == "nt" else str(q)  # noqa: E731
    txt = (R / "decks" / "NORNE.DATA").read_text().replace("\r", "")
    lines = []
    for ln in txt.split("\n"):
        if ln.startswith("FIELDDECK "):
            ln = f"FIELDDECK  {wsl(out / 'FULLNORNE.DATA')}"
        elif ln.startswith("OUTDIR "):
            ln = f"OUTDIR   {wsl(out / 'OUTPUT')}"
        elif ln.startswith("CASENAME "):
            ln = "CASENAME FULLNORNE"
        lines.append(ln)
    (out / "NVRS_FULLNORNE.DATA").write_text("\n".join(lines) + "\n\n", newline="\n")  # trailer as run_nvrs.sh
    np.save(out / "matched_perm.npy", k.reshape(NZ, NY, NX).transpose(2, 1, 0))
    # The aREKI posterior ensemble as EnOpt's realisations (resopt/pipeline.py reads
    # runs/hm/posterior_*.npz, key "perm", one row per member, mD): robust rates over the
    # history-matched models instead of random perturbations of one model.
    post = SUR / "RESULTS" / "HM_RESULTS" / "POSTERIOR_ENSEMBLE" / "posterior_ensemble.npz"
    if member is None and post.exists():
        P = np.asarray(np.load(post)["PERM"], float)            # (N, members), as the HM keeps it
        P = P.T if P.shape[0] == N else P                       # one row per member
        if P.max() <= 1.0 + 1e-6:
            P = P * float(np.ravel(sio.loadmat(SUR / "data" / "conversions.mat")["maxK"])[0])
        hm = R / "runs" / "hm"
        hm.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(hm / "posterior_norne110.npz", perm=P.astype(np.float32))
        # print(f"  posterior ensemble: {P.shape[0]} members -> {hm / 'posterior_norne110.npz'} (EnOpt realisations)")
        INFO.append(("posterior ensemble", f"{P.shape[0]} members -> {_rel(hm / 'posterior_norne110.npz')}"))
    # print(f"{src}\n  -> {out / 'NVRS_FULLNORNE.DATA'}\n  perm {k.min():.4g}..{k.max():.4g} mD, "
    #       f"poro {p[p > 0].min():.3g}..{p.max():.3g}, faults {f.min():.3g}..{f.max():.3g} ({f.size})")
    # 2026-12-15 (user: not elegant on the GUI): one aligned box, paths relative to nvrs_cuda_resopt
    INFO.extend([("deck", _rel(out / "NVRS_FULLNORNE.DATA")), ("permeability", f"{k.min():.4g} to {k.max():.4g} mD"),
             ("porosity", f"{p[p > 0].min():.3g} to {p.max():.3g}"),
             ("fault multipliers", f"{f.min():.3g} to {f.max():.3g} ({f.size} faults)")])
    sys.path.insert(0, str(R))
    from resopt.optim import log
    log.section("MATCHED MODEL FOR WELL PLACEMENT")
    log.table(["Item", "Value"], [(a[:1].upper() + a[1:], str(b)) for a, b in INFO])


if __name__ == "__main__":
    main()
