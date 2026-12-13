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

"""Per-quantity hybrid of the Norne well models.

Reads well_models_110/well_models_heldout.npz (compare_well_models.py: every well model on the
held-out members 100-109 against NVRS-CUDA) and, for each quantity (WOPR, WWPR, WGPR), picks the
candidate with the least relative L2 error over all producers: three well models at most, one per
quantity (two or one when a model wins several).  The state-driven models are
scored on the surrogate states (the PINO rolled out, as the history match and placement use them).

Candidates (13, with the per-quantity hybrid 14 compared):
  FNO-CCR XGBoost-XGBoost hard / soft, FNO-CCR XGBoost-sparse GP hard / soft, FNO-1D FNO,
  FNO-LSTM, FNO-LSTM (rock), FNO-CCR rock XGBoost-XGBoost hard / soft,
  FNO-CCR rock XGBoost-sparse GP hard / soft, FNO-Analytic Peaceman (NVRS-CUDA's producer equations
  on the surrogate's fields), FNO-Analytic + correction (the same + a net trained on the training members).

The hybrid is also scored honestly: chosen on members 100-104, scored on 105-109, and the other
way round.  The per-output (66) choice is reported for reference only; the per-quantity one is
carried forward.  Writes well_models_110/well_model_choice.json, which the history match, placement and
inference read.

    python runs/norne_wf/hybrid_well_select.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "well_models_110"

# label shown -> key in well_models_heldout.npz
CANDIDATES = {
    "FNO-CCR XGB-XGB (hard)": "CCR_XGBoost_XGBoost_hard__surrogate_states",
    "FNO-CCR XGB-XGB (soft)": "CCR_XGBoost_XGBoost_soft__surrogate_states",
    "FNO-CCR XGB-sGP (hard)": "CCR_XGBoost_sparse_GP_hard__surrogate_states",
    "FNO-CCR XGB-sGP (soft)": "CCR_XGBoost_sparse_GP_soft__surrogate_states",
    "FNO-1D FNO": "1_D_FNO__surrogate_states",
    "FNO-LSTM": "LSTM_p_GP__surrogate_states",
    "FNO-LSTM (rock)": "rock_LSTM_p_GP__rock",
    "FNO-CCR rock XGB-XGB (hard)": "rock_CCR_XGBoost_XGBoost_hard__rock",
    "FNO-CCR rock XGB-XGB (soft)": "rock_CCR_XGBoost_XGBoost_soft__rock",
    "FNO-CCR rock XGB-sGP (hard)": "rock_CCR_XGBoost_sparse_GP_hard__rock",
    "FNO-CCR rock XGB-sGP (soft)": "rock_CCR_XGBoost_sparse_GP_soft__rock",
    # NVRS-CUDA's own producer equations on the surrogate's fields, and the same + a correction net
    "FNO-Analytic Peaceman": "Analytic_Peaceman__surrogate_states",
    "FNO-Analytic + correction": "Analytic_p_correction__surrogate_states",
}
PHASES = ("oil", "water", "gas")


def col_err(pred, true):
    """Relative L2 error per output column over members and steps: (n_out,)."""
    return np.linalg.norm(pred - true, axis=(0, 1)) / (np.linalg.norm(true, axis=(0, 1)) + 1e-9)


def phase_err(pred, true, n_pr):
    return {ph: float(np.linalg.norm(pred[..., q * n_pr:(q + 1) * n_pr] - true[..., q * n_pr:(q + 1) * n_pr])
                      / (np.linalg.norm(true[..., q * n_pr:(q + 1) * n_pr]) + 1e-9)) for q, ph in enumerate(PHASES)}


def main():
    z = np.load(OUT / "well_models_heldout.npz")
    Y = z["Y_true"]                      # (members, T, 3 N_pr)
    wells = [str(w) for w in z["wells"]]
    n_pr = len(wells)
    names = [n for n, k in CANDIDATES.items() if k in z.files]
    missing = [n for n, k in CANDIDATES.items() if k not in z.files]
    P = np.stack([z[CANDIDATES[n]] for n in names])          # (C, members, T, 66)
    E = np.stack([col_err(p, Y) for p in P])                 # (C, 66)
    pick = E.argmin(0)
    hybrid = np.take_along_axis(P, pick[None, None, None, :].repeat(P.shape[1], 1).repeat(P.shape[2], 2), 0)[0]

    def pick_q(sl):  # best candidate per quantity on members sl
        return [int(np.argmin([phase_err(p[sl], Y[sl], n_pr)[ph] for p in P])) for ph in PHASES]

    def assemble(pq, sl):
        return np.concatenate([P[pq[q], sl, :, q * n_pr:(q + 1) * n_pr] for q in range(3)], -1)

    qpick = pick_q(slice(None))
    hybq = assemble(qpick, slice(None))
    # honest score: choose on one half of the held-out members, score on the other
    n = Y.shape[0]; h = n // 2
    cv = []
    for a, b in ((slice(0, h), slice(h, n)), (slice(h, n), slice(0, h))):
        cv.append(phase_err(assemble(pick_q(a), b), Y[b], n_pr))
    cv = {ph: float(np.mean([c[ph] for c in cv])) for ph in PHASES}

    per_model = {nm: phase_err(P[c], Y, n_pr) for c, nm in enumerate(names)}
    for v in per_model.values():
        v["mean"] = float(np.mean([v[ph] for ph in PHASES]))
    best_single = min(per_model, key=lambda k: per_model[k]["mean"])
    hy = phase_err(hybq, Y, n_pr); hy["mean"] = float(np.mean([hy[ph] for ph in PHASES]))
    h66 = phase_err(hybrid, Y, n_pr); h66["mean"] = float(np.mean([h66[ph] for ph in PHASES]))
    cv["mean"] = float(np.mean([cv[ph] for ph in PHASES]))
    per_quantity = {f"W{ph[0].upper()}PR": names[qpick[q]] for q, ph in enumerate(PHASES)}
    choice_66 = [{"output": j, "well": wells[j % n_pr], "phase": PHASES[j // n_pr], "model": names[pick[j]],
               "rel_err": float(E[pick[j], j])} for j in range(E.shape[1])]
    res = {"members": z["members"].tolist(), "candidates": names, "missing": missing,
           "per_model": per_model, "best_single": best_single,
           "per_quantity": per_quantity, "hybrid": hy, "hybrid_crossval": cv,
           "reference_per_output_66": {"errors": h66, "choice": choice_66},
           "col_err": {nm: E[c].tolist() for c, nm in enumerate(names)},
           "use": "per_quantity"}
    (OUT / "well_model_choice.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(OUT / "well_model_hybrid_heldout.npz", hybrid=hybq, Y_true=Y, qpick=np.array(qpick), names=np.array(names))
    # (the earlier plain prints, kept as comments)
    # print(f"{len(names)} candidates" + (f", missing {missing}" if missing else ""))
    # for nm in sorted(per_model, key=lambda k: per_model[k]["mean"]):
    #     v = per_model[nm]
    #     print(f"  {nm:30s} oil {v['oil']:.3f} water {v['water']:.3f} gas {v['gas']:.3f} mean {v['mean']:.3f}")
    # print(f"  {'HYBRID per quantity':30s} oil {hy['oil']:.3f} water {hy['water']:.3f} gas {hy['gas']:.3f} mean {hy['mean']:.3f}")
    # print(f"  {'HYBRID cross-validated':30s} oil {cv['oil']:.3f} water {cv['water']:.3f} gas {cv['gas']:.3f} mean {cv['mean']:.3f}")
    # print(f"  (reference, per output 66: mean {h66['mean']:.3f})")
    # print("  carried forward, per quantity:", per_quantity)
    # 
    line = "-" * 78
    print(line)
    print(f"  Well-model selection: {len(names)} candidates + per-rate hybrid, relative L2 error (%)"
          + (f"; missing {missing}" if missing else ""))
    print(line)
    print(f"  {'Model':30s} {'oil':>7s} {'water':>7s} {'gas':>7s} {'mean':>7s}")
    print("  " + "-" * 30 + " " + " ".join("-" * 7 for _ in range(4)))
    for nm in sorted(per_model, key=lambda k: per_model[k]["mean"]):
        v = per_model[nm]
        print(f"  {nm:30s} {v['oil'] * 100:7.1f} {v['water'] * 100:7.1f} {v['gas'] * 100:7.1f} {v['mean'] * 100:7.1f}")
    print("  " + "-" * 30 + " " + " ".join("-" * 7 for _ in range(4)))
    for lab, v in (("HYBRID per rate", hy), ("HYBRID cross-validated", cv), ("reference: per output (66)", h66)):
        print(f"  {lab:30s} {v['oil'] * 100:7.1f} {v['water'] * 100:7.1f} {v['gas'] * 100:7.1f} {v['mean'] * 100:7.1f}")
    print(line)
    print("  Carried to compare, HM and placement (HYBRID):")
    for q, m in per_quantity.items():
        print(f"    {q}  {m}")
    print(line)

if __name__ == "__main__":
    main()
