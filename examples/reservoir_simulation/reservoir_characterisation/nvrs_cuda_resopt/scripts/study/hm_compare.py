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
#
# Side by side (the user, 2026-12-05): history matching with the joint perm + porosity VCAE against
# direct assimilation of the ln k and porosity fields themselves (no parameterisation), same
# forward (CMP_FWD, below), 1000 members, the whole history, no localisation, no inflation.
# Every MAP is run once in NVRS.  Writes runs/study/compare_direct/{table.json, fields_<method>.png,
# summary.png}; the per-iteration loss per member is in the log.
# Forward CMP_FWD (default states_lstm: Norne's way, the states surrogate and a learned well model on
# the states; ccr_ar collapses to zero after its first step, 2026-12-05); the member run in NVRS is
# each run's best-fitting member (best_idx), not the MAP.
import os
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parents[2])  # config/, decks/, runs/study/ are relative to the resopt root
import time
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from resopt.hm import observations as obs  # noqa: E402
from resopt.study import Study, load_cfg  # noqa: E402

CFG = "config/small3p_mps.yaml"
FWD = os.environ.get("CMP_FWD", "states_lstm")
NMEM = int(os.environ.get("CMP_N", "500"))  # the user, 2026-12-05: 500 members
PARAMS = os.environ.get("CMP_PARAMS", "vcae,direct").split(",")
c = load_cfg(CFG)
h = c["history_matching"]
h.update(verify_with_nvrs=False, hm_members=NMEM, well_model=FWD, loc_length=0,
         inflation=["none", 0.0], localisation="none")
h["tune"] = dict(h.get("tune") or {}, enabled="No")
h["refine"] = dict(h.get("refine") or {}, enabled="No")
st = Study(c)
OUT = Path("runs/study/compare_direct")
OUT.mkdir(parents=True, exist_ok=True)
METHODS = sys.argv[1:] or ["ESMDA", "aREKI", "EnRML", "IES2", "EKI", "EnKF"]
lay = st.layout()
d = np.array(st.state["d_obs"], float)
Cd = obs.noise_variance(d, lay, {k: tuple(v) for k, v in (h.get("noise") or {}).items()}, h.get("data_scaling"))
nx, ny, nz = st.dims
truth = np.log(np.load(st.case.field.parent / "truth_perm.npy")).ravel()
M0, P0 = st.prior_rock(NMEM, int(c["priors"].get("seed", 1)))


# the matched rows (history_matching.data: no WGOR, the user 2026-12-06) of the full layout
WANT = [str(q).upper() for q in (h.get("data") or [])]
KEEP = (np.concatenate([np.full(len(lay.times), q in WANT) for q, _ in lay.rows]) if WANT
        else np.ones(len(d), bool))


def nrmse(G, rows=None):
    r_ = (np.atleast_2d(G) - d) / np.sqrt(Cd)
    r_ = r_ if rows is None else r_[:, rows]
    return np.sqrt(np.mean(r_ ** 2, 1))


def nvrs_best(tag):
    """NVRS on five members of the final ensemble, never the whole ensemble (the user, 2026-12-06):
    the MAP, the best member, and the members at the 10th, 50th and 90th percentile of the final
    ensemble's misfit on the surrogate (matched data).  Scored against the observed data on the
    matched rows and on every row (WGOR included)."""
    z = np.load(st.out / tag / "posterior.npz")
    L = np.asarray(z["logk"], float)
    n = len(L)
    pf = st.out / tag / "porosity.npy"
    Ph = np.load(pf).reshape(n, -1).astype(float) if pf.exists() else np.array([st.poro_of(m) for m in L])
    Gs = np.asarray(z["G"], float)
    if Gs.shape[1] != int(KEEP.sum()):
        raise RuntimeError(f"{tag}: {Gs.shape[1]} surrogate data per member, {int(KEEP.sum())} matched rows")
    r_s = (Gs - d[KEEP]) / np.sqrt(Cd[KEEP])
    mis = np.sqrt(np.mean(r_s ** 2, 1))  # each member's misfit on the surrogate
    order = np.argsort(mis)
    pick = {"MAP": int(z["map_idx"]), "best": int(z["best_idx"])}
    for p in (10, 50, 90):
        pick[f"P{p}"] = int(order[int(round(p / 100 * (n - 1)))])
    uniq = list(dict.fromkeys(pick.values()))
    outs = st.run(f"{tag}/nvrs_members", [(np.exp(L[i]), Ph[i]) for i in uniq], st.hist_schedule(), tend=st.t_hist)
    roles = {}
    for role, i in pick.items():
        o = outs[uniq.index(i)] if outs else None
        G = None
        if o:
            try:
                G = obs.data(Path(o), lay)
            except FileNotFoundError:
                G = None
        roles[role] = {"member": i, "surrogate_nrmse": float(mis[i]),
                       "nvrs_nrmse": float(nrmse(G, KEEP)[0]) if G is not None else None,
                       "nvrs_nrmse_all_rows": float(nrmse(G)[0]) if G is not None else None,
                       "logk_rmse": float(np.sqrt(np.mean((L[i] - truth) ** 2)))}
        st.log(f"compare: {tag} {role:4s} member {i:4d}: surrogate {mis[i]:.2f}, NVRS "
               + (f"{roles[role]['nvrs_nrmse']:.2f} (all rows {roles[role]['nvrs_nrmse_all_rows']:.2f})"
                  if G is not None else "FAILED"))
    res = json.load(open(st.out / tag / "result.json"))
    b = roles["best"]
    i = b["member"]
    return {"member": i, "nvrs_best_nrmse": b["nvrs_nrmse_all_rows"], "nvrs_best_nrmse_no_wgor": b["nvrs_nrmse"],
            "surrogate_best_nrmse": res["best"]["assim_nrmse"],
            "surrogate_ensemble_nrmse": res["assim_nrmse"]["posterior"],
            "nvrs_members": roles,
            "logk_rmse_best": b["logk_rmse"],
            "logk_rmse_mean": float(np.sqrt(np.mean((L.mean(0) - truth) ** 2))),
            "poro_spread": float(Ph.std(0).mean()) if pf.exists() else None,
            "logk_spread": float(L.std(0).mean())}, L[i], Ph[i], L.mean(0)


tf = OUT / __import__("os").environ.get("CMP_TABLE", "table.json")
table = json.load(open(tf)) if tf.exists() else {}
# every history match first, the NVRS checks of the best members after (the user, 2026-12-06)
# Two GPUs at once (the user, 2026-12-06): a helper process (CMP_HM_ONLY=Yes, RESOPT_STATE_WRITE=No)
# only history-matches its methods; the main process skips the methods in CMP_HELPER_METHODS, waits
# for their result.json, records them in the case's state and runs every NVRS check.  Only the main
# process writes the shared files (state.json, the table).
HM_ONLY = os.environ.get("CMP_HM_ONLY", "No").lower() in ("yes", "true", "1")
HELPER = [x for x in os.environ.get("CMP_HELPER_METHODS", "").replace(",", " ").split() if x]
hm_failed = set()
for m in (METHODS if __name__ == "__main__" else []):
    for param in PARAMS:
        tag = f"hm_surrogate_{m}_{param}_N{NMEM}_{FWD}"
        if (st.out / tag / "result.json").exists() or m in HELPER:
            continue
        t0 = time.time()
        st.log(f"compare: {tag} start")
        try:
            st.stage_hm(method=m, forward="surrogate", param=param, tag=tag)
        except Exception as e:  # noqa: BLE001
            st.log(f"compare: {tag} FAILED: {e}")
            traceback.print_exc()
            hm_failed.add(tag)
            continue
        st.log(f"compare: {tag} finished in {time.time() - t0:.0f}s")
if __name__ == "__main__":
    st.log("compare: history matching done" + ("" if HM_ONLY else "; the NVRS checks of the best members follow"))
for m in (METHODS + [x for x in HELPER if x not in METHODS] if __name__ == "__main__" and not HM_ONLY else []):
    fields = {}
    if m in HELPER:  # history-matched by the helper process: wait for it, then record it here
        for param in PARAMS:
            tag = f"hm_surrogate_{m}_{param}_N{NMEM}_{FWD}"
            rj = st.out / tag / "result.json"
            if not rj.exists():
                st.log(f"compare: waiting for {tag} (the helper process)")
            while not rj.exists():
                time.sleep(60)
            time.sleep(5)  # its posterior.npz is written before result.json; let the write settle
            st.state.setdefault("hm", {})[tag] = json.load(open(rj))
            st._save_state()
    for param in PARAMS:
        tag = f"hm_surrogate_{m}_{param}_N{NMEM}_{FWD}"
        key = f"{m} {param}"
        if tag in hm_failed:
            continue
        if not (st.out / tag / "result.json").exists():
            t0 = time.time()
            st.log(f"compare: {tag} start")
            try:
                st.stage_hm(method=m, forward="surrogate", param=param, tag=tag)
            except Exception as e:  # noqa: BLE001
                st.log(f"compare: {tag} FAILED: {e}")
                traceback.print_exc()
                continue
            st.log(f"compare: {tag} finished in {time.time() - t0:.0f}s")
        try:
            r, lk, ph, mean = nvrs_best(tag)
        except Exception as e:  # noqa: BLE001
            st.log(f"compare: NVRS best member of {tag} FAILED: {e}")
            traceback.print_exc()
            continue
        table[key] = r
        fields[param] = (lk, ph, mean)
        st.log(f"compare: {key}: best member {r['member']} in NVRS NRMSE {r['nvrs_best_nrmse_no_wgor']} (matched data; all rows {r['nvrs_best_nrmse']}), surrogate {r['surrogate_best_nrmse']:.2f}, "
               f"ensemble {r['surrogate_ensemble_nrmse']:.2f}; ln k RMSE vs truth best {r['logk_rmse_best']:.3f}, "
               f"mean {r['logk_rmse_mean']:.3f}; ln k spread {r['logk_spread']:.3f}")
        json.dump(table, open(tf, "w"), indent=1)
    if len(fields) < 2:
        continue
    # the fields side by side: layer 1 and the vertical mean; ln k (truth, prior mean, VCAE MAP,
    # direct MAP, VCAE posterior mean, direct posterior mean) and porosity (prior mean, MAPs)
    L = lambda x: np.asarray(x).reshape(nz, ny, nx)  # noqa: E731
    cols = [("truth ln k", L(truth)), ("prior mean ln k", L(M0.mean(0))),
            ("VCAE best ln k", L(fields["vcae"][0])), ("direct best ln k", L(fields["direct"][0])),
            ("VCAE post. mean ln k", L(fields["vcae"][2])), ("direct post. mean ln k", L(fields["direct"][2]))]
    pcols = [("prior mean porosity", L(P0.mean(0))), ("VCAE best porosity", L(fields["vcae"][1])),
             ("direct best porosity", L(fields["direct"][1]))]
    fig, ax = plt.subplots(3, 6, figsize=(21, 10.5))
    vk = (np.percentile(truth, 1), np.percentile(truth, 99))
    for j, (t, X) in enumerate(cols):
        for i, (lab, img) in enumerate((("layer 1", X[0]), ("vertical mean", X.mean(0)))):
            a = ax[i, j]
            im = a.imshow(img, origin="lower", cmap="jet", vmin=vk[0], vmax=vk[1])
            a.set_title(f"{t}\n{lab}", fontsize=9)
            a.set_xticks([]); a.set_yticks([])
    fig.colorbar(im, ax=ax[:2].ravel().tolist(), shrink=0.6, label="ln k")
    for j, (t, X) in enumerate(pcols):
        a = ax[2, j]
        im2 = a.imshow(X[0], origin="lower", cmap="viridis", vmin=0.02, vmax=0.35)
        a.set_title(f"{t}\nlayer 1", fontsize=9)
        a.set_xticks([]); a.set_yticks([])
    fig.colorbar(im2, ax=ax[2, :3].tolist(), shrink=0.8, label="porosity")
    a = ax[2, 3]
    names = ["NVRS best\nNRMSE", "ln k RMSE\nbest", "ln k RMSE\npost. mean"]
    rv, rd = table[f"{m} vcae"], table[f"{m} direct"]
    x = np.arange(3)
    vv = [rv["nvrs_best_nrmse"], rv["logk_rmse_best"], rv["logk_rmse_mean"]]
    vd = [rd["nvrs_best_nrmse"], rd["logk_rmse_best"], rd["logk_rmse_mean"]]
    a.axis("off")
    a.table(cellText=[[f"{v:.3g}" for v in vv], [f"{v:.3g}" for v in vd]], rowLabels=["VCAE", "direct"],
            colLabels=names, loc="center", fontsize=10).scale(1.2, 2.2)
    for j in (4, 5):
        ax[2, j].axis("off")
    fig.suptitle(f"{m} on the {FWD} forward, {NMEM} members: joint perm + porosity VCAE vs direct ln k + porosity", fontsize=13)
    fig.savefig(OUT / f"fields_{m}_{FWD}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    st.log(f"compare: figure {OUT / f'fields_{m}_{FWD}.png'}")
st.log("compare: done")
