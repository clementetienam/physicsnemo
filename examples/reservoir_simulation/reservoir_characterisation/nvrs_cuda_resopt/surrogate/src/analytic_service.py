"""Producer rates for ANY set of new wells on the history-matched model, from the analytical well model
(utils/well_analytic.py: NVRS-CUDA's own producer equations), method A (2026-12-13).

Well placement (resopt.optim.forward.AnalyticForward) starts this once inside WSL and sends one plan per line,
the same protocol as perwell_service.py:

    in   {"wells": [{"i": 12, "j": 40, "k1": 1, "k2": 18}, ...]}      1-based grid indices, producers only
    out  {"t_days": [...], "rates": [[[WOPR, WWPR, WGPR] per step] per well]}   sm3/day

Model: HM_RESULTS/HM_MODELS.joblib, the same member perwell_service.py uses (best R2; NORNE_PLACEMENT_MODEL
overrides).  Its pressure and saturations (the surrogate's, at the trained steps or at every report day) are
taken at the new well's cells, linear in time to every report day, and the equation runs at every step:
vertical producer in every active layer k1..k2, diameter 0.2159 m, on the oil-rate target perwell_service.py
gives a new well, 150 bar lower BHP limit, as the NVRS-CUDA check runs the plan (resopt/optim/wells.py).
No training data: nothing to extrapolate for a new location.  GPU only.

Limit (as perwell_service.py): the states are the matched model's with its own 22 producers; a new well does
not change them.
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
BHP_MIN = float(os.environ.get("NORNE_PLACEMENT_BHP", "150"))


def _err(msg):
    print(msg, file=sys.stderr, flush=True)


def new_well_rates(M, tA, orat, dev):
    """For perwell_service.py when its hybrid picks the analytical model for a quantity: returns
    f(wells [(i, j, k1, k2)]) -> (W, len(tA), 3) sm3/day from the matched model M's states, the same
    equations, BHP limit and time interpolation as main() below."""
    import scipy.io as sio
    from compare.sequential.misc_plotting_utils import read_compdats2
    from utils.well_analytic import AnalyticWells
    from utils.well_open_mask import deck_days
    sim = SUR / "simulator_data"
    _, producers, _ = read_compdats2(str(sim / "NORPT_NOKH.SCH"), str(sim / "summaryShort.inc"))
    aw = AnalyticWells([e[-1] for e in producers], dev)
    conv = sio.loadmat(SUR / "data" / "conversions.mat")
    maxK = float(np.ravel(conv["maxK"])[0])
    P = np.asarray(M["PRESSURE"], np.float32)
    nx, ny, nz = P.shape[1:]
    K = np.reshape(np.asarray(M["PERM"], np.float64), (nx, ny, nz), "F")
    if float(K.max()) <= 1.0 + 1e-6:
        K = K * maxK
    SW, SG = (np.asarray(M[k], np.float32) for k in ("SWAT", "SGAS"))
    days = deck_days(aw.deck)
    si = np.ravel(conv["steppi_indices"]).astype(int) - 1
    d_states = days[:P.shape[0]] if P.shape[0] == len(days) else days[si[:P.shape[0]]]
    tA = np.asarray(tA, float)
    A = len(d_states)
    Wt = torch.as_tensor(np.stack([np.interp(tA, d_states, np.eye(A)[j]) for j in range(A)], 1), device=dev)
    Pg, SWg, SGg = (torch.as_tensor(v, device=dev) for v in (P, SW, SG))
    w = torch.as_tensor(aw.act, device=dev).float() * torch.clamp(1 - SWg, 0, 1)
    preg = Wt @ ((w * Pg).sum((1, 2, 3)) / w.sum((1, 2, 3)).clamp_min(1e-12)).double()

    def f(wells):
        nw = aw.for_new_wells(wells, orat, bhp_min=BHP_MIN)
        I, J, Kk = (torch.as_tensor(v, device=dev) for v in (nw.I, nw.J, nw.K))
        p, sw, sg = ((Wt @ g[:, I, J, Kk].double())[None] for g in (Pg, SWg, SGg))
        kx = torch.as_tensor(K[nw.I, nw.J, nw.K][None], device=dev)
        q = nw.rates_at(kx, p, sw, sg, preg[None], np.zeros(len(tA), int))[0]
        q = q.cpu().numpy() if torch.is_tensor(q) else np.asarray(q)
        return q.reshape(len(tA), 3, len(wells)).transpose(2, 0, 1)
    return f


def main():
    if not torch.cuda.is_available():
        raise SystemExit("GPU only: no CUDA device")
    import joblib
    import scipy.io as sio
    from compare.sequential.misc_plotting_utils import read_compdats2
    from utils.well_analytic import AnalyticWells
    from utils.well_open_mask import deck_days

    dev = torch.device("cuda")
    sim = SUR / "simulator_data"
    _, producers, _ = read_compdats2(str(sim / "NORPT_NOKH.SCH"), str(sim / "summaryShort.inc"))
    aw = AnalyticWells([e[-1] for e in producers], dev)
    hm = joblib.load(SUR / "RESULTS" / "HM_RESULTS" / "HM_MODELS.joblib")
    name = os.environ.get("NORNE_PLACEMENT_MODEL") or hm["meta"].get("best_by_r2") or (
        "CHAMPION" if "CHAMPION" in hm else "BEST")
    M = hm[name]
    conv = sio.loadmat(SUR / "data" / "conversions.mat")
    maxK = float(np.ravel(conv["maxK"])[0])
    P = np.asarray(M["PRESSURE"], np.float32)                       # (T, nx, ny, nz) bar
    nx, ny, nz = P.shape[1:]
    K = np.reshape(np.asarray(M["PERM"], np.float64), (nx, ny, nz), "F")
    if float(K.max()) <= 1.0 + 1e-6:                                 # k / maxK -> mD
        K = K * maxK
    SW, SG = (np.asarray(M[k], np.float32) for k in ("SWAT", "SGAS"))
    days = deck_days(aw.deck)                                        # every history report day
    si = np.ravel(conv["steppi_indices"]).astype(int) - 1
    d_states = days[:P.shape[0]] if P.shape[0] == len(days) else days[si[:P.shape[0]]]
    # tA: every report day from the first trained one to the last (as perwell_service.py)
    tA = days[(days >= d_states[0] - 1e-9) & (days <= d_states[-1] + 1e-9)]
    A = len(d_states)
    Wt = torch.as_tensor(np.stack([np.interp(tA, d_states, np.eye(A)[j]) for j in range(A)], 1), device=dev)
    Pg, SWg, SGg = (torch.as_tensor(v, device=dev) for v in (P, SW, SG))
    w = torch.as_tensor(aw.act, device=dev).float() * torch.clamp(1 - SWg, 0, 1)
    preg = Wt @ ((w * Pg).sum((1, 2, 3)) / w.sum((1, 2, 3)).clamp_min(1e-12)).double()   # (TA,)
    # the new well's oil-rate target: perwell_service.py's (perwell_choice.json), else the median history ORAT
    orat = None
    pc = SUR / "MODELS" / "PERWELL" / "perwell_choice.json"
    if pc.exists():
        ctrl = np.asarray(json.loads(pc.read_text())["new_well_ctrl"], float)
        if (ctrl[:, 0] > 0).any():
            orat = float(ctrl[ctrl[:, 0] > 0, 0].mean())
    if orat is None:
        c = aw.ctrl[..., 0].cpu().numpy()
        orat = float(np.median(c[c > 0]))
    _err(f"analytic_service: model {name}, {len(tA)} report steps (states at {A} days, linear in time), "
         f"new producers ORAT {orat:.0f} sm3/day, BHP >= {BHP_MIN:g} bar, grid {nx}x{ny}x{nz}")
    print(json.dumps({"ready": True, "model": name, "t_days": tA.tolist(), "orat": orat, "wrat": 0.0,
                      "grat": 0.0}), flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            wells = [(int(x["i"]), int(x["j"]), int(x["k1"]), int(x["k2"])) for x in json.loads(line)["wells"]]
            nw = aw.for_new_wells(wells, orat, bhp_min=BHP_MIN)
            I, J, Kk = (torch.as_tensor(v, device=dev) for v in (nw.I, nw.J, nw.K))
            p, sw, sg = ((Wt @ f[:, I, J, Kk].double())[None] for f in (Pg, SWg, SGg))     # (1, TA, U)
            kx = torch.as_tensor(K[nw.I, nw.J, nw.K][None], device=dev)
            q = nw.rates_at(kx, p, sw, sg, preg[None], np.zeros(len(tA), int))[0]        # (TA, 3 W)
            Wn = len(wells)
            out = q.reshape(len(tA), 3, Wn).transpose(2, 0, 1)                              # (W, TA, 3)
            print(json.dumps({"t_days": tA.tolist(), "rates": out.tolist()}), flush=True)
        except Exception as ex:  # one bad plan must not end the service
            print(json.dumps({"error": f"{type(ex).__name__}: {ex}"}), flush=True)


if __name__ == "__main__":
    main()
